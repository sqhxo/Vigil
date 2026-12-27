"""Evaluate time-based conditions against per-frame scene state."""

from dataclasses import dataclass, field

from vigil.domain.models import Event


@dataclass(frozen=True)
class Scene:
    t: float
    labels: dict[int, str]
    zones: dict[str, set[int]]
    falls: list[Event]


@dataclass(frozen=True)
class ObjectsCondition:
    classes: frozenset[str]
    zone: str | None = None
    min_count: int = 1

    def match(self, scene: Scene) -> set[int] | None:
        candidates = scene.labels if self.zone is None else scene.zones.get(self.zone, set())
        matched = {
            track_id for track_id in candidates if scene.labels.get(track_id) in self.classes
        }
        return matched if len(matched) >= self.min_count else None


@dataclass(frozen=True)
class FallCondition:
    zone: str | None = None
    verified: bool | None = None

    def match(self, scene: Scene) -> set[int] | None:
        found = set()
        matched = False
        for event in scene.falls:
            if self.verified is not None and event.verified is not self.verified:
                continue
            tracks = set(event.track_ids)
            if self.zone is not None and event.zone != self.zone:
                tracks &= scene.zones.get(self.zone, set())
                if not tracks:
                    continue
            matched = True
            found.update(tracks)
        return found if matched else None


@dataclass(frozen=True)
class Rule:
    name: str
    conditions: tuple[ObjectsCondition | FallCondition, ...]
    match_all: bool = True
    min_duration_s: float = 0.0
    cooldown_s: float = 0.0
    grace_s: float = 0.0

    def match(self, scene: Scene) -> set[int] | None:
        matched = [
            tracks
            for condition in self.conditions
            if (tracks := condition.match(scene)) is not None
        ]
        if not matched or (self.match_all and len(matched) < len(self.conditions)):
            return None
        return set().union(*matched)


@dataclass
class Alert:
    rule: str
    t_start: float
    t_triggered: float
    t_end: float
    track_ids: list[int] = field(default_factory=list)
    closed: bool = False
    id: int | None = None


@dataclass
class _RuleState:
    start: float | None = None
    last_match: float = 0.0
    last_trigger: float = float("-inf")
    tracks: set[int] = field(default_factory=set)
    alert: Alert | None = None
    interrupted: bool = False

    def finish(self) -> None:
        if self.alert is not None:
            self.alert.closed = True
        self.start = None
        self.tracks.clear()
        self.alert = None
        self.interrupted = False


class RuleEngine:
    def __init__(self, rules: list[Rule]):
        self.rules = rules
        self.alerts: list[Alert] = []
        self._states = [_RuleState() for _ in rules]

    def update(self, scene: Scene) -> list[Alert]:
        opened = []
        t = scene.t
        for rule, state in zip(self.rules, self._states, strict=True):
            tracks = rule.match(scene)
            grace_expired = t - state.last_match > rule.grace_s + 1e-9
            if tracks is None:
                if state.alert is None or grace_expired:
                    state.finish()
                else:
                    state.interrupted = True
                continue
            # A sparse stream may give us the next positive sample after a known gap has expired.
            if state.interrupted and grace_expired:
                state.finish()

            if state.start is None:
                state.start = t
            state.interrupted = False
            state.last_match = t
            state.tracks.update(tracks)
            long_enough = t - state.start + 1e-9 >= rule.min_duration_s
            cooled_down = t - state.last_trigger + 1e-9 >= rule.cooldown_s
            if state.alert is None and long_enough and cooled_down:
                state.alert = Alert(rule.name, state.start, t, t)
                state.last_trigger = t
                self.alerts.append(state.alert)
                opened.append(state.alert)
            if state.alert is not None:
                state.alert.t_end = t
                state.alert.track_ids = sorted(state.tracks)
        return opened

    def close(self) -> None:
        for state in self._states:
            state.finish()
