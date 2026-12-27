"""Track visits using a detection's bottom center as its contact with the scene."""

from dataclasses import dataclass, field

from vigil.domain.geometry import Polygon, bottom_center, contains, scale
from vigil.domain.models import Event, EventType, Observation


@dataclass(frozen=True)
class Zone:
    name: str
    polygon: Polygon
    labels: frozenset[str] = field(default_factory=frozenset)
    normalized: bool = False


@dataclass(frozen=True)
class ZoneParams:
    enter_samples: int = 2
    exit_samples: int = 2
    lost_after_s: float = 1.0


@dataclass
class _Visit:
    start: float
    last_seen: float
    hits: int = 0
    misses: int = 0
    event: Event | None = None


class ZoneTracker:
    def __init__(self, zones: list[Zone], params: ZoneParams):
        self.zones = zones
        self.params = params
        self.events: list[Event] = []
        self._visits: dict[str, dict[int, _Visit]] = {zone.name: {} for zone in zones}

    def update(self, observation: Observation) -> list[Event]:
        t = observation.t
        objects = {obj.track_id: obj for obj in observation.objects}
        opened = []
        for zone in self.zones:
            visits = self._visits[zone.name]
            polygon = zone.polygon
            if zone.normalized:
                if observation.shape is None:
                    raise ValueError(f"Normalized zone {zone.name!r} requires a frame shape")
                height, width = observation.shape
                polygon = scale(polygon, width, height)

            for track_id, visit in list(visits.items()):
                lost = t - visit.last_seen > self.params.lost_after_s
                unconfirmed = track_id not in objects and visit.event is None
                if lost or unconfirmed:
                    self._finish(visits, track_id)

            for track_id, obj in objects.items():
                visit = visits.get(track_id)
                inside = (not zone.labels or obj.label in zone.labels) and contains(
                    polygon, bottom_center(obj.box)
                )
                if inside:
                    if visit is None:
                        visit = visits[track_id] = _Visit(t, t)
                    visit.last_seen = t
                    visit.misses = 0
                    visit.hits += 1
                    if visit.event is None and visit.hits >= self.params.enter_samples:
                        visit.event = Event(
                            EventType.ZONE,
                            visit.start,
                            t,
                            label=obj.label,
                            track_ids=[track_id],
                            zone=zone.name,
                        )
                        self.events.append(visit.event)
                        opened.append(visit.event)
                    if visit.event is not None:
                        visit.event.t_end = t
                elif visit is not None:
                    visit.last_seen = t
                    visit.misses += 1
                    if visit.event is None or visit.misses >= self.params.exit_samples:
                        self._finish(visits, track_id)

        return opened

    def members(self, name: str) -> set[int]:
        return {
            track_id for track_id, visit in self._visits[name].items() if visit.event is not None
        }

    @staticmethod
    def _finish(visits: dict[int, _Visit], track_id: int) -> None:
        visit = visits.pop(track_id)
        if visit.event is not None:
            visit.event.closed = True

    def close(self) -> None:
        for visits in self._visits.values():
            for track_id in list(visits):
                self._finish(visits, track_id)
