"""Recognize sustained tracks and suppress stationary background objects."""

from collections import Counter
from dataclasses import dataclass, field
from math import hypot

from vigil.domain.geometry import Box
from vigil.domain.models import Event, EventType, Observation


@dataclass(frozen=True)
class PresenceParams:
    min_samples: int = 3
    lost_after_s: float = 1.0
    motion_threshold: float = 0.15


@dataclass
class _Track:
    start: float
    last: float
    first_box: Box
    labels: Counter[str] = field(default_factory=Counter)
    samples: int = 0
    confidence_sum: float = 0.0
    moving: bool = False
    event: Event | None = None


class PresenceTracker:
    def __init__(self, params: PresenceParams):
        self.params = params
        self.events: list[Event] = []
        self._tracks: dict[int, _Track] = {}

    def update(self, observation: Observation) -> list[Event]:
        t = observation.t
        opened = []
        for track_id, track in list(self._tracks.items()):
            if t - track.last > self.params.lost_after_s:
                self._finish(track_id)

        for obj in observation.objects:
            track = self._tracks.get(obj.track_id)
            if track is None:
                track = self._tracks[obj.track_id] = _Track(t, t, obj.box)

            track.last = t
            track.samples += 1
            track.confidence_sum += obj.confidence
            track.labels[obj.label] += 1
            label = track.labels.most_common(1)[0][0]
            x1, y1, x2, y2 = track.first_box
            a, b, c, d = obj.box
            distance = hypot((a + c - x1 - x2) / 2, (b + d - y1 - y2) / 2)
            scale = max(hypot(x2 - x1, y2 - y1), 1.0)
            track.moving |= distance / scale >= self.params.motion_threshold

            if (
                track.event is None
                and track.samples >= self.params.min_samples
                and (label == "person" or track.moving)
            ):
                track.event = Event(
                    EventType.APPEARANCE, track.start, t, label=label, track_ids=[obj.track_id]
                )
                self.events.append(track.event)
                opened.append(track.event)

            if track.event is not None:
                track.event.t_end = t
                track.event.label = label
                track.event.confidence = track.confidence_sum / track.samples

        return opened

    def _finish(self, track_id: int) -> None:
        track = self._tracks.pop(track_id)
        if track.event is not None:
            track.event.closed = True

    def close(self) -> None:
        for track_id in list(self._tracks):
            self._finish(track_id)
