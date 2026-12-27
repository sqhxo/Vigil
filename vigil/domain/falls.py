"""Flag a rapid descent into sustained lying as a possible fall."""

from dataclasses import dataclass
from enum import Enum, auto
from math import atan2, degrees, dist

from vigil.domain.geometry import Box, iou
from vigil.domain.models import Event, EventType, Observation


@dataclass(frozen=True)
class FallParams:
    keypoint_confidence: float = 0.3
    upright_max_angle: float = 25.0
    upright_max_aspect: float = 0.8
    lying_min_angle: float = 45.0
    lying_min_aspect: float = 0.9
    lying_max_height: float = 0.5
    max_transition_s: float = 3.0
    min_drop: float = 0.1
    min_lying_s: float = 0.6
    min_lying_at_end_s: float = 0.4
    recover_s: float = 1.0
    reference_s: float = 10.0
    lost_after_s: float = 2.0
    edge_margin: float = 0.0
    edge_max_transition_s: float = 2.0
    repeat_s: float = 3.0
    model: str | None = None
    trajectory_fallback: bool = False
    trajectory_model: str | None = None
    model_threshold: float = 0.5
    model_min_s: float = 0.3
    max_stationary_transition_s: float | None = None
    stationary_shift_ratio: float = 0.05
    early_ankle_lift_ratio: float | None = None
    min_early_ankle_lift_s: float | None = None
    bottom_crop_release_px: float = 1.0
    min_arm_support_s: float | None = None
    arm_support_floor_ratio: float = 0.15
    continue_oblique_lying: bool = False
    allow_low_wide_lying: bool = False
    allow_lying_drop: bool = False
    allow_crop_recovery: bool = False
    allow_anchored_collapse: bool = False
    allow_early_confirmation: bool = False
    allow_occluded_descent: bool = False
    allow_rapid_descent: bool = False
    allow_lateral_descent: bool = False
    allow_phase_guards: bool = False
    require_lying_evidence: bool = False
    allow_partial_descent: bool = False
    occlusion_wait_s: float = 1.8


class Posture(Enum):
    UPRIGHT = auto()
    UNCERTAIN = auto()
    LYING = auto()


@dataclass(frozen=True)
class PoseFeatures:
    top: float
    height: float
    aspect: float
    angle: float | None
    center_x: float
    shoulder_ankle_y: tuple[float, float] | None = None

    @property
    def center(self) -> float:
        return self.top + self.height / 2


def features(box: Box, keypoints, keypoint_confidence: float) -> PoseFeatures:
    x1, y1, x2, y2 = box
    height = max(y2 - y1, 1e-6)
    angle = None
    shoulder_ankle_y = None
    if keypoints is not None and len(keypoints) >= 13:
        shoulders = [keypoints[i] for i in (5, 6) if keypoints[i][2] >= keypoint_confidence]
        hips = [keypoints[i] for i in (11, 12) if keypoints[i][2] >= keypoint_confidence]
        if shoulders and hips:
            dx = sum(p[0] for p in shoulders) / len(shoulders) - sum(p[0] for p in hips) / len(hips)
            dy = sum(p[1] for p in shoulders) / len(shoulders) - sum(p[1] for p in hips) / len(hips)
            if dx or dy:
                angle = degrees(atan2(abs(dx), abs(dy)))
        if (
            len(shoulders) == 2
            and len(keypoints) >= 17
            and min(keypoints[15][2], keypoints[16][2]) >= keypoint_confidence
        ):
            shoulder_ankle_y = (
                (shoulders[0][1] + shoulders[1][1]) / 2,
                (keypoints[15][1] + keypoints[16][1]) / 2,
            )
    return PoseFeatures(y1, height, (x2 - x1) / height, angle, (x1 + x2) / 2, shoulder_ankle_y)


def posture(pose: PoseFeatures, reference_height: float, params: FallParams) -> Posture:
    horizontal = pose.angle is None or pose.angle >= params.lying_min_angle
    if horizontal and pose.aspect >= params.lying_min_aspect:
        return Posture.LYING
    if (
        pose.angle is not None
        and horizontal
        and pose.height <= reference_height * params.lying_max_height
    ):
        return Posture.LYING
    vertical = pose.angle is None or pose.angle <= params.upright_max_angle
    if vertical and pose.aspect <= params.upright_max_aspect:
        return Posture.UPRIGHT
    return Posture.UNCERTAIN


def _at_edge(box: Box, shape: tuple[int, int] | None, margin: float) -> bool:
    if shape is None or margin <= 0:
        return False
    h, w = shape
    x1, y1, x2, y2 = box
    return min(x1 / w, y1 / h, 1 - x2 / w, 1 - y2 / h) <= margin


@dataclass
class LyingPhase:
    track_id: int
    start: float
    end: float
    fast: bool
    drop: float = 0.0
    fall: Event | None = None
    transition_s: float | None = None
    _attempted: bool = False
    _needs_visible_confirmation: bool = False
    _seen_horizontal: bool = False
    _lying_evidence: bool = False
    _clear_since: float | None = None
    _drop_reference: PoseFeatures | None = None


@dataclass
class _Anchor:
    t: float
    height: float
    shoulder_y: float
    hips: tuple[float, float]
    ankles: tuple[tuple[float, float], ...]
    since: float | None = None


def _anchor_sample(t, box, points) -> tuple[PoseFeatures, _Anchor] | None:
    if (
        points is None
        or len(points) < 17
        or any(not points[i][2] >= 0.5 for i in (5, 6, 11, 12, 15, 16))
    ):
        return None
    pose = features(box, points, 0.5)
    if pose.angle is None:
        return None
    return pose, _Anchor(
        t,
        pose.height,
        float(points[5:7, 1].mean()),
        tuple(points[11:13, :2].mean(axis=0)),
        tuple(tuple(row[:2]) for row in points[15:17]),
    )


@dataclass(frozen=True)
class _Torso:
    t: float
    shoulder: float
    hip: float
    size: float
    top: float


@dataclass
class _PartialDescent:
    """Short, contiguous movement when the first track pose is already inclined."""

    start: _Torso
    last: _Torso
    side: int
    low_since: float | None = None
    peak_speed: float = 0.0

    def advance(self, current: _Torso, pose: PoseFeatures) -> bool:
        # Measure vertical travel in units of the initial visible body size.
        scale = self.start.size
        dt = current.t - self.last.t
        speed = (current.shoulder - self.last.shoulder) / (dt * scale)
        self.last = current
        self.peak_speed = max(self.peak_speed, speed)
        low = (
            pose.angle is not None
            and pose.angle >= 60
            and pose.aspect >= 1.0
            and self.start.size * 0.5 <= current.size <= self.start.size * 2
            and current.shoulder - self.start.shoulder >= 0.25 * scale
            and (
                current.hip - self.start.hip >= 0.1 * scale
                or (
                    current.shoulder - self.start.shoulder >= 0.35 * scale
                    and current.hip >= self.start.hip
                    and pose.aspect >= 1.5
                )
            )
            and current.top - self.start.top >= 0.15 * scale
            and self.peak_speed >= 0.5
        )
        if not low:
            self.low_since = None
        elif self.low_since is None:
            self.low_since = current.t
        return self.low_since is not None and current.t - self.low_since >= 0.4 - 1e-9


@dataclass
class _Track:
    last_seen: float
    box: Box
    previous: PoseFeatures
    upright_at: float | None = None
    upright: PoseFeatures | None = None
    phase: LyingPhase | None = None
    disturbed_at: float | None = None
    position: Posture = Posture.UNCERTAIN
    cropped_upright_top: float | None = None
    arm_support_since: float | None = None
    ankle_lift_since: float | None = None
    ankles_raised: bool = False
    last_sustained_arm_support: float | None = None
    upright_ankle_reference: tuple[float, PoseFeatures] | None = None
    upright_ankle_lift_since: float | None = None
    upright_ankles_raised: bool = False
    anchor: _Anchor | None = None
    collapse: Event | None = None
    partial: _PartialDescent | None = None


@dataclass(frozen=True)
class _Alarm:
    event: Event
    box: Box


class FallDetector:
    def __init__(self, params: FallParams):
        self.params = params
        self.events: list[Event] = []
        self.phases: list[LyingPhase] = []
        self._tracks: dict[int, _Track] = {}
        self._recent: list[_Alarm] = []
        self._last_t = 0.0

    def recovery_seed(self, track_id: int, t: float) -> tuple[float, float, PoseFeatures] | None:
        """Return observed descent evidence for a bounded search after track loss."""
        track = self._tracks.get(track_id)
        if (
            track is None
            or track.upright is None
            or track.upright_at is None
            or track.previous.angle is None
            or track.previous.angle < 20
            or track.phase is not None
            or track.previous.top - track.upright.top < 0.35 * track.upright.height
            or t - track.upright_at > 1.2
        ):
            return None
        return track.upright_at, track.last_seen, track.upright

    def _confirm(
        self,
        track: _Track,
        t: float,
        min_lying: float,
        *,
        observed: bool = True,
        torso_angle: float | None = None,
    ) -> Event | None:
        phase = track.phase
        if (
            phase is None
            or phase._attempted
            or phase.transition_s is None
            or not phase.fast
            or (phase._needs_visible_confirmation and not observed)
            or phase.drop < self.params.min_drop
            or phase.end - phase.start + 1e-9 < min_lying
        ):
            return None

        # A small detector-only shape change cannot establish a fall after track loss.
        if (
            self.params.allow_phase_guards
            and not observed
            and track.previous.angle is None
            and track.upright is not None
            and track.upright.angle is None
            and phase.drop < 0.20
        ):
            return None

        phase._attempted = True
        if self.params.require_lying_evidence:
            if not phase._lying_evidence:
                return None
            # Bracing through a slow transition can end in an exercise pose.
            support_t = track.last_sustained_arm_support
            if (
                support_t is not None
                and phase.transition_s > 2.0
                and 0 <= phase.start - support_t <= self.params.min_lying_s
            ):
                return None

        support = self.params.min_arm_support_s
        # A braced pose can resemble lying while the person is doing a push-up.
        if (
            support is not None
            and track.arm_support_since is not None
            and t - track.arm_support_since >= support - 1e-9
        ):
            return None
        if (
            self.params.allow_phase_guards
            and torso_angle is None
            and track.last_sustained_arm_support is not None
            and t - track.last_sustained_arm_support <= 0.45 + 1e-9
        ):
            return None

        start = phase.start - phase.transition_s
        if track.collapse is not None and start <= track.collapse.t_end:
            # Standard lying evidence may follow an already reported torso collapse.
            return None
        if self.params.repeat_s > 0 and any(
            old.event.track_ids != [phase.track_id]
            and abs(start - old.event.t_start) <= self.params.repeat_s + 1e-9
            and iou(track.box, old.box) >= 0.3
            for old in self._recent
        ):
            return None

        phase.fall = Event(
            EventType.FALL,
            start,
            phase.end,
            label="person",
            track_ids=[phase.track_id],
            details={
                "drop": phase.drop,
                "transition_s": phase.transition_s,
                "lying_t": phase.start,
                "confirm_t": t,
            },
        )
        self.events.append(phase.fall)
        self._recent.append(_Alarm(phase.fall, track.box))
        return phase.fall

    @staticmethod
    def _finish_phase(track: _Track) -> None:
        if track.phase is not None and track.phase.fall is not None:
            track.phase.fall.closed = True
        track.phase = None
        track.disturbed_at = None

    def _ankles_rose_first(self, current: PoseFeatures, upright: PoseFeatures | None) -> bool:
        ratio = self.params.early_ankle_lift_ratio
        if (
            ratio is None
            or upright is None
            or upright.shoulder_ankle_y is None
            or current.shoulder_ankle_y is None
        ):
            return False
        shoulder_y, ankle_y = current.shoulder_ankle_y
        upright_shoulder_y, upright_ankle_y = upright.shoulder_ankle_y
        distance = ratio * upright.height
        ankle_lift = upright_ankle_y - ankle_y
        shoulder_drop = shoulder_y - upright_shoulder_y
        return (
            ankle_lift >= distance and shoulder_drop < distance and 2 * shoulder_drop <= ankle_lift
        )

    def _supported_on_arm(self, box: Box, keypoints, upright: PoseFeatures | None) -> bool:
        if upright is None or keypoints is None or len(keypoints) < 13:
            return False
        confidence = max(0.5, self.params.keypoint_confidence)
        hips = keypoints[11:13]
        if any(hip[2] < confidence for hip in hips):
            return False
        wrists = [wrist[1] for wrist in keypoints[9:11] if wrist[2] >= confidence]
        if not wrists:
            return False
        lowest_wrist = max(wrists)
        return (
            abs(box[3] - lowest_wrist) <= self.params.arm_support_floor_ratio * upright.height
            and min(hip[1] for hip in hips) + 0.30 * upright.height <= lowest_wrist
        )

    def _record_early_ankle_lift(
        self, track: _Track, position: Posture, current: PoseFeatures, t: float
    ) -> None:
        duration = self.params.min_early_ankle_lift_s
        if duration is None or track.phase is not None:
            return
        if position is Posture.UPRIGHT:
            track.ankles_raised = False
        if position is not Posture.UNCERTAIN or not self._ankles_rose_first(current, track.upright):
            track.ankle_lift_since = None
            return
        if track.ankle_lift_since is None:
            track.ankle_lift_since = t
        elif t - track.ankle_lift_since >= duration - 1e-9:
            # Keep observed support for this transition through an occluded ankle
            # or a missing track sample. A new upright reference resets it.
            track.ankles_raised = True

    def _record_upright_ankle_lift(
        self, track: _Track, position: Posture, current: PoseFeatures, t: float
    ) -> None:
        duration = self.params.min_early_ankle_lift_s
        if duration is None or track.phase is not None:
            return
        reference = track.upright_ankle_reference
        if (
            reference is None
            and position is Posture.UPRIGHT
            and track.upright is not None
            and track.upright_at is not None
        ):
            reference = track.upright_at, track.upright
        if reference is None:
            return
        reference_t, upright = reference
        if t - reference_t > 1.5 + 1e-9:
            track.upright_ankle_reference = None
            track.upright_ankle_lift_since = None
            track.upright_ankles_raised = False
            return
        if position is Posture.LYING:
            return
        previous, current_points = upright.shoulder_ankle_y, current.shoulder_ankle_y
        if previous is None or current_points is None:
            track.upright_ankle_lift_since = None
            return
        lift = previous[1] - current_points[1]
        shoulder_drop = current_points[0] - previous[0]
        # Keep the pre-lift reference while the torso is still upright and the primary
        # posture reference can move. A visible return of the feet cancels the episode.
        if lift < 0.08 * upright.height or (
            not track.upright_ankles_raised and 2 * shoulder_drop > lift
        ):
            track.upright_ankle_reference = None
            track.upright_ankle_lift_since = None
            track.upright_ankles_raised = False
            return
        track.upright_ankle_reference = reference
        if not self._ankles_rose_first(current, upright):
            track.upright_ankle_lift_since = None
        elif track.upright_ankle_lift_since is None:
            track.upright_ankle_lift_since = t
        elif t - track.upright_ankle_lift_since >= duration - 1e-9:
            track.upright_ankles_raised = True

    def _additional_lying_evidence(self, track: _Track, current: PoseFeatures, t: float) -> bool:
        params = self.params
        upright = track.upright
        if upright is None or current.angle is None:
            return False
        top_drop = (current.top - upright.top) / upright.height
        # A clearly lying sample can be followed by a near-horizontal torso
        # whose bounding box is temporarily a little too narrow.
        if (
            params.continue_oblique_lying
            and track.phase is not None
            and track.phase.fast
            and track.position is Posture.LYING
            and t - track.last_seen <= 0.30 + 1e-9
            and current.angle >= params.lying_min_angle
            and current.aspect >= 0.85
            and top_drop >= 0.45
        ):
            return True

        # A fall toward the camera can foreshorten a horizontal torso.
        return (
            params.allow_low_wide_lying
            and current.aspect >= 1.15
            and current.height <= 0.55 * upright.height
            and top_drop >= 0.60
            and abs(current.center_x - upright.center_x) >= 0.12 * upright.height
        )

    @staticmethod
    def _dropped_while_lying(
        previous: PoseFeatures, current: PoseFeatures, frame_height: int
    ) -> bool:
        # Both box edges must move down. Growth at the bottom of a cropped
        # detection cannot by itself establish displacement of the person.
        threshold = 0.08 * frame_height
        top_drop = current.top - previous.top
        if (
            top_drop < threshold
            or top_drop + current.height - previous.height < threshold
            or not 0.65 * previous.height <= current.height <= 1.55 * previous.height
        ):
            return False
        half_width = current.aspect * current.height / 2
        old_half_width = previous.aspect * previous.height / 2
        overlap = min(current.center_x + half_width, previous.center_x + old_half_width) - max(
            current.center_x - half_width, previous.center_x - old_half_width
        )
        return overlap >= 1.5 * max(half_width, old_half_width)

    def _lying_drop_phase(
        self, track_id: int, track: _Track, current: PoseFeatures, t: float, frame_height: int
    ) -> LyingPhase | None:
        phase = track.phase
        if phase is None:
            return None
        if phase._drop_reference is not None:
            if not self._dropped_while_lying(phase._drop_reference, current, frame_height):
                self._finish_phase(track)
            return track.phase
        if (
            track.upright is None
            and track.position is Posture.LYING
            and phase._seen_horizontal
            and track.last_seen - phase.start >= 0.8 - 1e-9
            and t - track.last_seen <= 0.65 + 1e-9
            and self._dropped_while_lying(track.previous, current, frame_height)
        ):
            phase = track.phase = LyingPhase(
                track_id,
                t,
                t,
                fast=True,
                transition_s=t - track.last_seen,
                _needs_visible_confirmation=True,
                _drop_reference=track.previous,
            )
            self.phases.append(phase)
        return phase

    def _corroborates_lying(self, current: PoseFeatures, reference: PoseFeatures) -> bool:
        # A compact crouch can give a horizontal shoulder-to-hip vector.
        if current.aspect < self.params.lying_min_aspect:
            return False
        if current.angle is None:
            # Shortening alone can be occlusion. Require widening or a
            # center outside the original horizontal extent of the body.
            width = reference.aspect * reference.height
            widened = current.aspect * current.height > width
            moved_sideways = abs(current.center_x - reference.center_x) > width / 2
            return current.aspect >= 1.0 and (widened or moved_sideways)
        if current.angle >= 60:
            return True
        if reference.shoulder_ankle_y and current.shoulder_ankle_y:
            shoulder, ankle = current.shoulder_ankle_y
            lift = (reference.shoulder_ankle_y[1] - ankle) / reference.height
            if self.params.early_ankle_lift_ratio and lift >= self.params.early_ankle_lift_ratio:
                return False
            if abs(lift) <= 0.05 and ankle - shoulder > reference.height * 0.5:
                return False
        return True

    def _lying(
        self,
        track_id: int,
        track: _Track,
        current: PoseFeatures,
        t: float,
        clipped: bool,
        additional_evidence: bool,
        frame_height: int | None,
    ) -> Event | None:
        phase = track.phase
        if self.params.allow_lying_drop and frame_height is not None:
            phase = self._lying_drop_phase(track_id, track, current, t, frame_height)
        if phase is None:
            transition_s = None if track.upright_at is None else t - track.upright_at
            max_transition = self.params.max_transition_s
            if clipped:
                max_transition = min(max_transition, self.params.edge_max_transition_s)
            stationary_limit = self.params.max_stationary_transition_s
            upright = track.upright
            if (
                stationary_limit is not None
                and upright is not None
                and abs(current.center_x - upright.center_x)
                < self.params.stationary_shift_ratio * upright.height
            ):
                max_transition = min(max_transition, stationary_limit)
            phase = track.phase = LyingPhase(
                track_id,
                t,
                t,
                transition_s is not None
                and transition_s <= max_transition + 1e-9
                and not track.ankles_raised
                and not track.upright_ankles_raised
                and not self._ankles_rose_first(current, upright),
                transition_s=transition_s,
            )
            self.phases.append(phase)
        if additional_evidence:
            phase._needs_visible_confirmation = True
        if current.angle is not None and current.angle >= 60:
            phase._seen_horizontal = True
        track.disturbed_at = None
        phase.end = t
        reference = phase._drop_reference or track.upright
        if reference is not None:
            if self.params.require_lying_evidence and self._corroborates_lying(current, reference):
                phase._lying_evidence = True
            drop = max(current.top - reference.top, current.center - reference.center)
            phase.drop = max(phase.drop, drop / reference.height)
        if phase.fall is not None:
            phase.fall.t_end = t
        duration = self.params.min_lying_s
        if self.params.allow_early_confirmation and phase.fall is None:
            # Require visible, consecutive horizontal poses after a substantial descent.
            clear = (
                current.angle is not None
                and current.angle >= 60
                and current.aspect >= 1.0
                and track.upright is not None
                and current.top - track.upright.top >= 0.25 * track.upright.height
                and track.arm_support_since is None
            )
            if (
                not clear
                or t - track.last_seen > 0.30 + 1e-9
                or track.position is not Posture.LYING
            ):
                phase._clear_since = None
            if clear:
                if phase._clear_since is None:
                    phase._clear_since = t
                if t - phase._clear_since >= 0.15 - 1e-9:
                    duration = min(duration, 0.15)
        return self._confirm(track, t, duration, torso_angle=current.angle)

    def _partial_descent(self, track, obj, t, pose, shape) -> Event | None:
        # An established upright reference belongs to the standard detector.
        # Only use a single, continuously observed person at track acquisition.
        points = obj.keypoints
        if (
            track.upright is not None
            or track.collapse is not None
            or pose.angle is None
            or points is None
            or len(points) < 13
            or (shape is not None and obj.box[3] >= shape[0] - self.params.bottom_crop_release_px)
        ):
            track.partial = None
            return None
        # Follow the same visible side through the transition. Switching
        # sides during rotation can manufacture a vertical displacement.
        if track.partial is None:
            side = max((5, 6), key=lambda i: min(points[i, 2], points[i + 6, 2]))
        else:
            side = track.partial.side
        if min(points[side, 2], points[side + 6, 2]) < 0.5:
            track.partial = None
            return None
        current = _Torso(
            t,
            float(points[side, 1]),
            float(points[side + 6, 1]),
            max(pose.height, obj.box[2] - obj.box[0]),
            pose.top,
        )
        if track.partial is None:
            if t == track.last_seen:
                track.partial = _PartialDescent(current, current, side)
            return None
        motion = track.partial
        if not 0 < t - motion.last.t <= 0.3 + 1e-9 or t - motion.start.t > 1.6 + 1e-9:
            track.partial = None
            return None
        if not motion.advance(current, pose):
            return None
        track.partial = None
        if any(e.track_ids == [obj.track_id] and e.t_end >= motion.start.t for e in self.events):
            return None
        event = Event(
            EventType.FALL,
            motion.start.t,
            t,
            label="person",
            track_ids=[obj.track_id],
            details={
                "confirm_t": t,
                "lying_t": motion.low_since,
                "partial_shoulder_drop": (current.shoulder - motion.start.shoulder)
                / motion.start.size,
            },
        )
        track.collapse = event
        self.events.append(event)
        self._recent.append(_Alarm(event, obj.box))
        return event

    def _anchored_collapse(self, track, obj, t: float) -> Event | None:
        """Detect sustained shoulder descent when a seated person's legs stay in place."""
        sample = _anchor_sample(t, obj.box, obj.keypoints)
        anchor = track.anchor
        if sample is None:
            if anchor is not None:
                anchor.since = None
            return None
        pose, current = sample
        if pose.angle <= 25 and pose.aspect <= 0.8:
            track.anchor = current
            return None
        if anchor is None:
            return None
        drop = (current.shoulder_y - anchor.shoulder_y) / anchor.height
        if (
            t - anchor.t > 2.0 + 1e-9
            or pose.angle < 60
            or drop < 0.20
            or dist(current.hips, anchor.hips) > 0.12 * anchor.height
            or any(
                dist(a, b) > 0.10 * anchor.height
                for a, b in zip(current.ankles, anchor.ankles, strict=True)
            )
        ):
            anchor.since = None
            return None
        if anchor.since is None or t - track.last_seen > 0.30 + 1e-9:
            anchor.since = t
        if t - anchor.since < 0.60 - 1e-9:
            return None
        track.anchor = None
        if any(
            event.track_ids == [obj.track_id] and event.t_end >= anchor.t for event in self.events
        ):
            return None
        event = Event(
            EventType.FALL,
            anchor.t,
            t,
            label="person",
            track_ids=[obj.track_id],
            details={"confirm_t": t, "lying_t": anchor.since, "anchored_shoulder_drop": drop},
        )
        track.collapse = event
        self.events.append(event)
        self._recent.append(_Alarm(event, obj.box))
        return event

    def update(self, observation: Observation) -> list[Event]:
        params = self.params
        t = self._last_t = observation.t
        self._recent = [
            alarm
            for alarm in self._recent
            if t - alarm.event.t_end
            <= params.repeat_s + params.max_transition_s + params.lost_after_s
        ]
        people = {obj.track_id: obj for obj in observation.objects if obj.label == "person"}
        opened = []

        for track_id, track in list(self._tracks.items()):
            if track.collapse is not None:
                track.collapse.closed = True
            if len(people) != 1 or track_id not in people:
                track.partial = None
            if track_id not in people:
                if track.anchor is not None:
                    track.anchor.since = None
                track.arm_support_since = None
                track.ankle_lift_since = None
                track.upright_ankle_lift_since = None
            if t - track.last_seen > params.lost_after_s + 1e-9:
                self._finish_phase(track)
                del self._tracks[track_id]
            elif (
                track_id not in people
                and track.phase is not None
                and track.position is Posture.LYING
            ):
                track.phase._clear_since = None
                track.phase.end = t
                if track.phase.fall is not None:
                    track.phase.fall.t_end = t
                event = self._confirm(track, t, params.min_lying_s, observed=False)
                if event is not None:
                    opened.append(event)

        for track_id, obj in people.items():
            current = features(obj.box, obj.keypoints, params.keypoint_confidence)
            track = self._tracks.get(track_id)
            if track is None:
                track = self._tracks[track_id] = _Track(t, obj.box, current)
            if params.min_arm_support_s is not None:
                if self._supported_on_arm(obj.box, obj.keypoints, track.upright):
                    if track.arm_support_since is None:
                        track.arm_support_since = t
                else:
                    track.arm_support_since = None
            reference_height = track.upright.height if track.upright is not None else current.height
            position = posture(current, reference_height, params)
            additional_evidence = (
                position is not Posture.LYING
                and (params.continue_oblique_lying or params.allow_low_wide_lying)
                and self._additional_lying_evidence(track, current, t)
            )
            if additional_evidence:
                position = Posture.LYING

            # At the bottom edge, an upright person leaving the frame can produce a
            # wide box as their visible height shrinks and their torso landmarks disappear.
            # Keep the crop state across small shifts of a previously clipped box.
            bottom_margin = (
                params.bottom_crop_release_px if track.cropped_upright_top is not None else 1.0
            )
            bottom_cropped = (
                observation.shape is not None and obj.box[3] >= observation.shape[0] - bottom_margin
            )
            if not bottom_cropped:
                track.cropped_upright_top = None
            elif (
                current.angle is None and params.allow_phase_guards and position is Posture.UPRIGHT
            ):
                # With no torso landmarks, a box clipped from the outset can
                # become wide solely because its lower half leaves the frame.
                if track.cropped_upright_top is None or current.top < track.cropped_upright_top:
                    track.cropped_upright_top = current.top
            elif current.angle is not None:
                track.cropped_upright_top = (
                    current.top if current.angle <= params.upright_max_angle else None
                )
            elif (
                position is Posture.LYING
                and track.cropped_upright_top is not None
                and current.top >= track.cropped_upright_top
            ):
                position = Posture.UNCERTAIN

            self._record_early_ankle_lift(track, position, current, t)
            if params.allow_phase_guards:
                if (
                    params.min_arm_support_s is not None
                    and track.arm_support_since is not None
                    and t - track.arm_support_since >= params.min_arm_support_s - 1e-9
                ):
                    track.last_sustained_arm_support = t
                self._record_upright_ankle_lift(track, position, current, t)
            dt = t - track.last_seen
            track.box = obj.box
            if position is Posture.LYING:
                event = self._lying(
                    track_id,
                    track,
                    current,
                    t,
                    _at_edge(obj.box, observation.shape, params.edge_margin),
                    additional_evidence,
                    observation.shape[0] if observation.shape is not None else None,
                )
                if event is not None:
                    opened.append(event)
            elif track.phase is not None:
                if track.disturbed_at is None:
                    track.disturbed_at = t
                if t - track.disturbed_at + 1e-9 >= params.recover_s:
                    self._finish_phase(track)
                    track.upright = None
                    track.upright_at = None
                    track.ankle_lift_since = None
                    track.ankles_raised = False
                    track.upright_ankle_reference = None
                    track.upright_ankle_lift_since = None
                    track.upright_ankles_raised = False
                    track.last_sustained_arm_support = None

            if position is Posture.UPRIGHT and track.phase is None:
                top_speed = (current.top - track.previous.top) / max(dt, 1e-9)
                stable = top_speed <= 0.2 * reference_height
                expired = track.upright_at is not None and t - track.upright_at > params.reference_s
                if track.upright is None or stable or expired:
                    track.upright_at = t
                    track.upright = current
                    track.arm_support_since = None
            if params.allow_anchored_collapse:
                collapse = self._anchored_collapse(track, obj, t)
                if collapse is not None:
                    opened.append(collapse)
            if params.allow_partial_descent and len(people) == 1:
                event = self._partial_descent(track, obj, t, current, observation.shape)
                if event is not None:
                    opened.append(event)
            track.last_seen = t
            track.previous = current
            track.position = position
        return opened

    def active(self) -> list[Event]:
        return [
            event
            for track in self._tracks.values()
            for event in (track.phase.fall if track.phase else None, track.collapse)
            if event is not None and not event.closed
        ]

    def close(self) -> list[Event]:
        opened = []
        for track in self._tracks.values():
            if track.position is Posture.LYING:
                event = self._confirm(
                    track,
                    self._last_t,
                    self.params.min_lying_at_end_s,
                    observed=track.last_seen == self._last_t,
                    torso_angle=track.previous.angle if track.last_seen == self._last_t else None,
                )
                if event is not None:
                    opened.append(event)
            self._finish_phase(track)
            if track.collapse is not None:
                track.collapse.closed = True
        self._tracks.clear()
        self._recent.clear()
        return opened
