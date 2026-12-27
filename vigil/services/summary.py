"""Deterministic event descriptions, summaries, and cited fact checks."""

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from vigil.domain.mentions import mentions
from vigil.domain.models import Event, EventType


def timestamp(seconds: float) -> str:
    hours, seconds = divmod(max(0, round(seconds)), 3600)
    minutes, seconds = divmod(seconds, 60)
    if hours:
        return f"{hours:02}:{minutes:02}:{seconds:02}"
    return f"{minutes:02}:{seconds:02}"


def describe(event: Event) -> str:
    start, end = timestamp(event.t_start), timestamp(event.t_end)
    interval = f"from {start} to {end}"
    label = event.label or "object"
    article = "An" if label[0].lower() in "aeiou" else "A"
    track = f" (track {event.track_ids[0]})" if event.track_ids else ""
    if event.type is EventType.APPEARANCE:
        return f"{article} {label}{track} is visible {interval}."
    if event.type is EventType.ZONE:
        return f"{article} {label}{track} is in zone {event.zone!r} {interval}."
    if event.type is EventType.CROWD:
        peak = int(event.details.get("peak", len(event.track_ids)))
        where = f"in zone {event.zone!r}" if event.zone is not None else "in view"
        return f"A crowd of up to {peak} people {where} {interval}."
    if event.verified is True:
        return f"A model-confirmed fall at {start} for {label}{track}."
    return f"A possible fall at {start} for {label}{track}."


@dataclass(frozen=True)
class Fact:
    id: str
    text: str
    labels: frozenset[str]
    zones: frozenset[str]
    types: frozenset[EventType]
    times: frozenset[str]
    counts: frozenset[int]
    durations: frozenset[float]
    confirmed_fall: bool = False


def _counts(events: list[Event], person_count: int | None = None) -> Counter[str]:
    tracks: dict[str, set[int]] = defaultdict(set)
    counts: Counter[str] = Counter()
    for event in events:
        if event.type is EventType.APPEARANCE and event.label:
            tracks[event.label].update(event.track_ids)
            if not event.track_ids:
                counts[event.label] += 1
    counts.update({label: len(ids) for label, ids in tracks.items()})
    if person_count is not None:
        counts["person"] = person_count
    return +counts


def _objects_text(counts: Counter[str]) -> str:
    return ", ".join(f"{n} {label}" for label, n in sorted(counts.items())) or "none"


def facts(duration: float, events: list[Event], person_count: int | None = None) -> list[Fact]:
    counts = _counts(events, person_count)
    types = Counter(event.type for event in events)
    zones = frozenset(event.zone for event in events if event.zone is not None)
    stat_text = f"The video is {timestamp(duration)} long. Objects seen: {_objects_text(counts)}."
    if types:
        stat_text += (
            " Events: " + ", ".join(f"{n} {kind}" for kind, n in sorted(types.items())) + "."
        )
    found = [
        Fact(
            "S0",
            stat_text,
            frozenset(counts),
            zones,
            frozenset(types),
            frozenset({timestamp(duration)}),
            frozenset((*counts.values(), *types.values())),
            frozenset({duration}),
            any(e.type is EventType.FALL and e.verified is True for e in events),
        )
    ]
    reserved = {event.id for event in events if event.id is not None}
    fallback = 1
    for event in events:
        event_id = event.id
        if event_id is None:
            while fallback in reserved:
                fallback += 1
            event_id = fallback
            fallback += 1
        event_counts = {len(set(event.track_ids)) or 1}
        if event.type is EventType.CROWD:
            event_counts.add(int(event.details.get("peak", 0)))
        found.append(
            Fact(
                f"E{event_id}",
                describe(event),
                frozenset({event.label}) if event.label else frozenset(),
                frozenset({event.zone}) if event.zone else frozenset(),
                frozenset({event.type}),
                frozenset({timestamp(event.t_start), timestamp(event.t_end)}),
                frozenset(event_counts),
                frozenset({event.t_end - event.t_start}),
                event.type is EventType.FALL and event.verified is True,
            )
        )
    return found


def template(known: list[Fact], events: list[Event], duration: float) -> str:
    stats = next((fact.text for fact in known if fact.id == "S0"), None)
    if stats is None:
        counts = _objects_text(_counts(events))
        stats = f"The video is {timestamp(duration)} long. Objects seen: {counts}."
    lines = [stats.split(" Events:", 1)[0]]
    visits = Counter(event.zone for event in events if event.type is EventType.ZONE and event.zone)
    if visits:
        lines.append(
            "Zone visits: "
            + ", ".join(f"{n} in {zone!r}" for zone, n in sorted(visits.items()))
            + "."
        )
    for event in events:
        if event.type is EventType.CROWD:
            lines.append(describe(event))
    falls = [event for event in events if event.type is EventType.FALL]
    for verified, label in ((False, "Possible"), (True, "Model-confirmed")):
        times = [
            timestamp(event.t_start) for event in falls if (event.verified is True) is verified
        ]
        if times:
            lines.append(f"{label} falls at {', '.join(times)}.")
    return " ".join(lines)


def parse(answer: str) -> list[dict]:
    """Recover complete cited sentences even if a response was truncated."""
    start = re.search(r'"sentences"\s*:\s*\[', answer)
    if start is None:
        return []
    found = []
    offset = start.end()
    decoder = json.JSONDecoder()
    while offset < len(answer):
        while offset < len(answer) and answer[offset].isspace():
            offset += 1
        try:
            item, offset = decoder.raw_decode(answer, offset)
        except json.JSONDecodeError:
            break
        if (
            isinstance(item, dict)
            and isinstance(item.get("text"), str)
            and isinstance(item.get("facts"), list)
            and all(isinstance(value, str) for value in item["facts"])
        ):
            found.append({"text": item["text"], "facts": item["facts"]})
        while offset < len(answer) and answer[offset].isspace():
            offset += 1
        if offset == len(answer) or answer[offset] != ",":
            break
        offset += 1
    return found


_TIME = re.compile(r"(?<!\d)(?:\d{1,2}:)?\d{1,2}:\d{2}(?!\d)")
_NUMBER_WORDS = {
    word: n
    for n, word in enumerate(
        (
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
        )
    )
}
_NUMBER = r"(?:\d+(?:\.\d+)?|" + "|".join(_NUMBER_WORDS) + ")"
_COUNT = re.compile(r"\b" + _NUMBER + r"\b")
_DURATION = re.compile(r"\b(" + _NUMBER + r")\s+(seconds?|minutes?|hours?)\b")
_QUOTES = re.compile(r"['\"]([^'\"]+)['\"]")
_KINDS = {
    EventType.FALL: r"\b(?:fall(?:s|ing|en)?|fell)\b",
    EventType.CROWD: r"\bcrowds?\b",
}


def _number(text: str) -> float:
    return _NUMBER_WORDS[text] if text in _NUMBER_WORDS else float(text)


def _clock_seconds(clock: str) -> int:
    result = 0
    for component in clock.split(":"):
        result = result * 60 + int(component)
    return result


def _kind_claims(text: str, kind: EventType) -> tuple[bool, bool]:
    asserted = negated = False
    pattern = _KINDS[kind]
    for clause in re.split(r"\b(?:and|but|however|whereas)\b|[.!?;]", text):
        if not re.search(pattern, clause):
            continue
        if re.search(r"\b(?:no|never|not|without|zero|neither)\b", clause):
            negated = True
        else:
            asserted = True
    return asserted, negated


def check(text: str, citations: list[str], known: dict[str, Fact]) -> list[str]:
    if not citations:
        return ["cites no facts"]
    unknown = sorted(set(citations) - known.keys())
    if unknown:
        return [f"cites unknown facts {unknown}"]
    cited = [known[key] for key in dict.fromkeys(citations)]
    errors = []

    times = {_clock_seconds(value) for fact in cited for value in fact.times}
    for clock in dict.fromkeys(_TIME.findall(text)):
        if _clock_seconds(clock) not in times:
            errors.append(f"time {clock} is not in the cited facts")
    ordinary = _TIME.sub(" ", text.lower())
    durations = [duration for fact in cited for duration in fact.durations]
    for value, unit in _DURATION.findall(ordinary):
        factor = {"second": 1, "minute": 60, "hour": 3600}[unit.rstrip("s")]
        seconds = _number(value) * factor
        if not any(abs(seconds - actual) < 0.05 for actual in durations):
            errors.append(f"duration {value} {unit} is not in the cited facts")
    ordinary = _DURATION.sub(" ", ordinary)
    counts = {count for fact in cited for count in fact.counts}
    if "S0" not in citations:
        unique_appearances = {fact.id for fact in cited if EventType.APPEARANCE in fact.types}
        if unique_appearances:
            counts.add(len(unique_appearances))
    for value in dict.fromkeys(_COUNT.findall(ordinary)):
        n = _number(value)
        if n not in counts:
            errors.append(f"number {n:g} is not in the cited facts")

    for kind in _KINDS:
        positive, negative = _kind_claims(text.lower(), kind)
        if positive and not any(kind in fact.types for fact in cited):
            errors.append(f"mentions a {kind} without citing one")
        if negative and any(kind in fact.types for fact in known.values()):
            errors.append(f"says there was no {kind}, but a {kind} was detected")
        if kind is EventType.FALL and positive:
            confirms = re.search(r"(?<![-\w])confirmed\b", text.lower())
            if confirms and not any(fact.confirmed_fall for fact in cited):
                errors.append("calls an unconfirmed fall confirmed")

    labels = {label for fact in cited for label in fact.labels}
    zones = {zone for fact in cited for zone in fact.zones}
    for label in sorted(mentions(_QUOTES.sub(" ", text)) - labels):
        errors.append(f"{label} is not in the cited facts")
    for zone in dict.fromkeys(_QUOTES.findall(text)):
        if zone not in zones:
            errors.append(f"zone {zone!r} is not in the cited facts")
    return errors
