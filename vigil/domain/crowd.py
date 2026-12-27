"""Detect sustained occupancy for independent frame and zone counts."""

from collections import deque
from dataclasses import dataclass, field
from statistics import median

from vigil.domain.models import Event, EventType


@dataclass(frozen=True)
class CrowdParams:
    min_people: int = 4
    min_duration_s: float = 3.0
    end_after_s: float = 1.0
    window_s: float = 0.4


@dataclass
class _Crowd:
    start: float
    last: float
    people: set[int] = field(default_factory=set)
    peak: int = 0
    event: Event | None = None
    quiet: bool = False


@dataclass
class _Scope:
    samples: deque[tuple[float, int]] = field(default_factory=deque)
    episode: _Crowd | None = None


class CrowdDetector:
    def __init__(self, params: CrowdParams, scopes: list[str | None]):
        self.params = params
        self.events: list[Event] = []
        self._scopes = {name: _Scope() for name in scopes}

    def update(self, t: float, counts: dict[str | None, set[int]]) -> list[Event]:
        opened = []
        for name, scope in self._scopes.items():
            people = counts.get(name, set())
            scope.samples.append((t, len(people)))
            while t - scope.samples[0][0] > self.params.window_s + 1e-9:
                scope.samples.popleft()
            crowded = median(n for _, n in scope.samples) >= self.params.min_people
            episode = scope.episode

            if (
                episode is not None
                and (episode.quiet or not crowded)
                and t - episode.last >= self.params.end_after_s - 1e-9
            ):
                self._finish(scope)
                episode = None
            if not crowded:
                if episode is not None:
                    if episode.event is None:
                        self._finish(scope)
                    else:
                        episode.quiet = True
                continue

            if episode is None:
                episode = scope.episode = _Crowd(t, t)
            episode.quiet = False
            episode.last = t
            episode.people.update(people)
            episode.peak = max(episode.peak, len(people))
            if episode.event is None and t - episode.start + 1e-9 >= self.params.min_duration_s:
                episode.event = Event(EventType.CROWD, episode.start, t, label="person", zone=name)
                self.events.append(episode.event)
                opened.append(episode.event)
            if episode.event is not None:
                episode.event.t_end = t
                episode.event.track_ids = sorted(episode.people)
                episode.event.details["peak"] = episode.peak

        return opened

    @staticmethod
    def _finish(scope: _Scope) -> None:
        if scope.episode is not None and scope.episode.event is not None:
            scope.episode.event.closed = True
        scope.episode = None

    def close(self) -> None:
        for scope in self._scopes.values():
            self._finish(scope)
            scope.samples.clear()
