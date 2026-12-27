"""Possible falls interrupted by a stationary foreground obstruction."""

from collections import deque

from vigil.domain.falls import features
from vigil.domain.models import Event, EventType, TrackedObject


class OccludedDescent:
    def __init__(
        self,
        *,
        allow_rapid: bool = False,
        allow_lateral: bool = False,
        guard_stationary: bool = False,
        wait_s: float = 1.8,
    ):
        self.wait_s = wait_s
        self.allow_rapid = allow_rapid
        self.allow_lateral = allow_lateral
        self.guard_stationary = guard_stationary
        self.history: deque[tuple[float, TrackedObject]] = deque()

    def _motion_samples(self) -> list[tuple[float, TrackedObject]]:
        """Keep four observations at the time scale used by the displacement tests."""
        samples = list(self.history)
        if len(samples) <= 4 or samples[-1][0] - samples[-4][0] >= 0.45:
            return samples[-4:]
        # Dense video can span less than the minimum transition in four frames.
        # Work backwards from the last sighting, using actual presentation times.
        last = samples[-1][0]
        selected = [samples[-1]]
        end = len(samples) - 1
        for step in (1, 2, 3):
            target = last - step * 0.2
            end = min(range(3 - step, end), key=lambda i: abs(samples[i][0] - target))
            selected.append(samples[end])
        return selected[::-1]

    def update(
        self,
        t: float,
        people: list[TrackedObject],
        shape: tuple[int, int],
        *,
        crop_pending: bool = False,
    ) -> Event | None:
        if people:
            if len(people) != 1:
                self.history.clear()
                return None
            person = people[0]
            if self.history:
                last, previous = self.history[-1]
                if previous.track_id != person.track_id or t <= last or t - last > 0.30 + 1e-9:
                    self.history.clear()
            while self.history and t - self.history[0][0] > 0.8 + 1e-9:
                self.history.popleft()
            self.history.append((t, person))
            return None
        if not self.history:
            return None
        last, person = self.history[-1]
        # Give an existing visible crop streak time to corroborate the fall.
        if crop_pending and t - last < 1.8 - 1e-9:
            return None
        if t - last < self.wait_s - 1e-9:
            return None
        samples = self._motion_samples()
        self.history.clear()
        if len(samples) < 4 or t - last > 2.1 or not 0.45 <= last - samples[0][0] <= 0.8:
            return None
        start, first = samples[0]
        upright = features(first.box, first.keypoints, 0.5)
        if upright.angle is None or upright.angle > 25 or upright.aspect > 0.8:
            return None
        height = upright.height
        h, w = shape
        fixed_bottom = True
        shoulder_x = []
        shoulders = []
        tops = []
        for _, obj in samples:
            x1, y1, x2, y2 = obj.box
            # A clipped person leaving the image is not evidence of occlusion.
            if abs(y2 - first.box[3]) > 0.06 * height:
                fixed_bottom = False
            if min(x1 / w, 1 - x2 / w, y1 / h, 1 - y2 / h) < 0.05:
                return None
            points = obj.keypoints
            if points is None or len(points) < 7 or not all(points[i, 2] >= 0.5 for i in (5, 6)):
                return None
            if self.allow_lateral or self.guard_stationary:
                shoulder_x.append(float(points[5:7, 0].mean()))
            shoulders.append(float(points[5:7, 1].mean()))
            tops.append(y1)
        # Rapid, accelerating descent in both box and landmarks before loss.
        drop = (shoulders[-1] - shoulders[0]) / height
        details = {"confirm_t": t, "last_visible_t": last, "occluded_shoulder_drop": drop}
        if (
            drop < 0.15
            or tops[-1] - tops[0] < 0.20 * height
            or shoulders[-1] - shoulders[-2] < 0.10 * height
            or shoulders[-1] - shoulders[-2] <= shoulders[-2] - shoulders[-3]
            or tops[-1] - tops[-2] < 0.10 * height
        ):
            if not self.allow_lateral or not fixed_bottom:
                return None
            # A sideways fall can carry the shoulders behind an obstruction
            # before a large vertical descent is visible. Compare speeds in
            # body heights per second, accounting for irregular sample times.
            dx = shoulder_x[-1] - shoulder_x[0]
            prev_dt = samples[-2][0] - samples[-3][0]
            dt = last - samples[-2][0]
            if min(prev_dt, dt) <= 0:
                return None
            previous_speed = (shoulder_x[-2] - shoulder_x[-3]) / prev_dt
            speed = (shoulder_x[-1] - shoulder_x[-2]) / dt
            if (
                drop < 0.06
                or tops[-1] - tops[0] < 0.06 * height
                or shoulders[-1] - shoulders[-2] < 0.03 * height
                or abs(dx) < 0.20 * height
                or speed * previous_speed <= 0
                or dx * speed <= 0
                or abs(speed) < max(0.5 * height, 1.3 * abs(previous_speed))
                or person.box[2] - person.box[0] < 1.15 * (first.box[2] - first.box[0])
            ):
                return None
            details["lateral_shoulder_shift"] = dx / height
        # Planted feet and a narrow, stationary body suggest bending in place.
        if (
            self.guard_stationary
            and fixed_bottom
            and abs(shoulder_x[-1] - shoulder_x[0]) < 0.10 * height
            and person.box[2] - person.box[0] <= 1.15 * (first.box[2] - first.box[0])
            and upright.shoulder_ankle_y is not None
            and all(
                len(obj.keypoints) >= 17
                and all(obj.keypoints[i, 2] >= 0.5 for i in (15, 16))
                and abs(float(obj.keypoints[15:17, 1].mean()) - upright.shoulder_ankle_y[1])
                <= 0.10 * height
                for _, obj in samples
            )
        ):
            return None
        if not fixed_bottom:
            # When approaching the camera, measure collapse relative to the feet.
            if not self.allow_rapid or upright.shoulder_ankle_y is None:
                return None
            final = features(person.box, person.keypoints, 0.5)
            if final.shoulder_ankle_y is None:
                return None
            ankle_drop = (final.shoulder_ankle_y[1] - upright.shoulder_ankle_y[1]) / height
            if (
                drop < 0.35
                or drop - ankle_drop < 0.25
                or tops[-1] - tops[0] < 0.40 * height
                or shoulders[-1] - shoulders[-2] < 0.20 * height
                or final.height > 0.75 * height
                or ankle_drop < 0
            ):
                return None
            details["relative_shoulder_drop"] = float(drop - ankle_drop)
        return Event(
            EventType.FALL,
            start,
            t,
            label="person",
            track_ids=[person.track_id],
            details=details,
        )
