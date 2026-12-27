"""Reconnect brief fragments of the same track using recent box motion."""

from dataclasses import dataclass, replace
from math import hypot

from vigil.domain.geometry import Box
from vigil.domain.models import TrackedObject


@dataclass(frozen=True)
class StitchParams:
    max_gap_s: float = 1.0
    max_distance: float = 0.75
    max_size_ratio: float = 2.0
    labels: tuple[str, ...] = ()


def _geometry(box: Box) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, 1.0), max(y2 - y1, 1.0)


@dataclass
class _Fragment:
    canonical_id: int
    last: float
    box: Box
    label: str
    velocity: tuple[float, float] = (0.0, 0.0)

    def advance(self, t: float, box: Box) -> None:
        if t > self.last:
            x, y, _, _ = _geometry(box)
            old_x, old_y, _, _ = _geometry(self.box)
            dt = t - self.last
            self.velocity = ((x - old_x) / dt, (y - old_y) / dt)
        self.last = t
        self.box = box


class TrackStitcher:
    def __init__(self, params: StitchParams):
        self.params = params
        self._fragments: dict[int, _Fragment] = {}
        self._seen_ids: set[int] = set()
        self._fallback_id = -1

    def _distance(self, t: float, obj: TrackedObject, old: _Fragment) -> float | None:
        if obj.label != old.label:
            return None
        x, y, w, h = _geometry(obj.box)
        old_x, old_y, old_w, old_h = _geometry(old.box)
        if max(w / old_w, old_w / w, h / old_h, old_h / h) > self.params.max_size_ratio:
            return None
        dt = t - old.last
        vx, vy = old.velocity
        scale = max(hypot(old_w, old_h), hypot(w, h))
        # A stopped track and a track continuing at its last velocity are both plausible.
        distance = min(hypot(x - old_x, y - old_y), hypot(x - old_x - vx * dt, y - old_y - vy * dt))
        return distance / scale

    def update(self, t: float, objects: list[TrackedObject]) -> list[TrackedObject]:
        active = {obj.track_id for obj in objects}
        self._fragments = {
            raw_id: fragment
            for raw_id, fragment in self._fragments.items()
            if raw_id in active or t - fragment.last <= self.params.max_gap_s
        }
        missing = {raw_id for raw_id in self._fragments if raw_id not in active}
        reserved = {
            self._fragments[raw_id].canonical_id for raw_id in active if raw_id in self._fragments
        }
        candidates = []
        for obj in objects:
            # The tracker can reacquire an existing ID after its stitch fragment expires.
            # Only a genuinely new raw ID can continue a different fragment.
            if obj.track_id in self._seen_ids or (
                self.params.labels and obj.label not in self.params.labels
            ):
                continue
            for raw_id in missing:
                old = self._fragments[raw_id]
                distance = self._distance(t, obj, old)
                if (
                    old.canonical_id not in reserved
                    and distance is not None
                    and distance <= self.params.max_distance
                ):
                    candidates.append((distance, obj.track_id, raw_id))

        assigned = {}
        for _, new, old in sorted(candidates):
            if new not in assigned and old in missing:
                assigned[new] = self._fragments.pop(old)
                missing.remove(old)
                reserved.add(assigned[new].canonical_id)

        in_use = reserved | {fragment.canonical_id for fragment in self._fragments.values()}
        result = []
        for obj in objects:
            fragment = self._fragments.get(obj.track_id)
            if fragment is None:
                fragment = assigned.get(obj.track_id)
                if fragment is None:
                    # An earlier raw ID can reappear while its replacement is still visible.
                    # Retain both detections with distinct effective IDs.
                    canonical_id = obj.track_id
                    if canonical_id in in_use:
                        while self._fallback_id in active or self._fallback_id in in_use:
                            self._fallback_id -= 1
                        canonical_id = self._fallback_id
                        self._fallback_id -= 1
                    fragment = _Fragment(canonical_id, t, obj.box, obj.label)
                self._fragments[obj.track_id] = fragment
            fragment.advance(t, obj.box)
            fragment.label = obj.label
            in_use.add(fragment.canonical_id)
            result.append(replace(obj, track_id=fragment.canonical_id))
        self._seen_ids.update(active)
        return result
