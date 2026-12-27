import numpy as np
import pytest

from vigil.domain.models import TrackedObject
from vigil.domain.occlusion import OccludedDescent


def trajectory(*, drift=0, edge=False, weak=False, still=False, wait_s=1.8):
    detector = OccludedDescent(wait_s=wait_s)
    for i, offset in enumerate([0, 2, 7, 30]):
        if still:
            offset = 0
        points = np.zeros((17, 3))
        points[5:7] = [100, 50 + offset, 0.1 if weak and i == 3 else 0.95]
        points[11:13] = [100, 100, 0.9]
        person = TrackedObject(
            1, "person", 0.9, (0 if edge else 80, 30 + offset, 120, 130 + i * drift), points
        )
        assert not detector.update(i * 0.2, [person], (200, 200))
    return detector


def test_accelerating_descent_is_only_a_possible_fall_after_sustained_absence():
    detector = trajectory()
    assert not detector.update(0.8, [], (200, 200))
    assert not detector.update(2.2, [], (200, 200))
    event = detector.update(2.4, [], (200, 200))
    assert event.verified is None and event.details["confirm_t"] == 2.4
    assert event.details["last_visible_t"] == pytest.approx(0.6)
    assert not detector.update(2.6, [], (200, 200))


@pytest.mark.parametrize(
    "options", [dict(drift=5), dict(edge=True), dict(weak=True), dict(still=True)]
)
def test_loss_alone_or_unreliable_motion_cannot_confirm(options):
    assert not trajectory(**options).update(2.4, [], (200, 200))


def test_reappearance_cancels_pending_descent():
    detector = trajectory()
    other = TrackedObject(2, "person", 0.9, (20, 20, 60, 120))
    assert not detector.update(1, [other], (200, 200))
    assert not detector.update(2.8, [], (200, 200))


def approaching_camera(enabled=True, ankle_shift=12, confidence=0.95):
    detector = OccludedDescent(allow_rapid=enabled)
    for i, offset in enumerate((0, 5, 15, 45)):
        points = np.zeros((17, 3))
        points[5:7] = [100, 50 + offset, 0.95]
        points[11:13] = [100, 90 + offset / 2, 0.95]
        points[15:17] = [100, 120 + (ankle_shift if i == 3 else 0), confidence]
        person = TrackedObject(1, "person", 0.9, (80, 30 + offset, 120, 130 + 4 * i), points)
        assert not detector.update(i * 0.2, [person], (200, 200))
    for i in range(4, 12):
        assert not detector.update(i * 0.2, [], (200, 200))
    return detector.update(2.4, [], (200, 200))


def test_approaching_camera_requires_descent_relative_to_visible_feet():
    event = approaching_camera()
    assert event.verified is None
    assert event.details["relative_shoulder_drop"] == pytest.approx(0.33)
    assert not approaching_camera(enabled=False)
    assert not approaching_camera(ankle_shift=30)
    assert not approaching_camera(confidence=0.1)


def test_shorter_wait_preserves_visible_crop_evidence_and_resets_on_return():
    direct = trajectory(wait_s=1.0)
    assert not direct.update(1.4, [], (200, 200))
    assert direct.update(1.6, [], (200, 200)).details["confirm_t"] == 1.6
    pending = trajectory(wait_s=1.0)
    assert not pending.update(1.6, [], (200, 200), crop_pending=True)
    assert pending.update(1.8, [], (200, 200)).details["confirm_t"] == 1.8
    returned = trajectory(wait_s=1.0)
    assert not returned.update(1.4, [], (200, 200))
    person = TrackedObject(1, "person", 0.9, (20, 20, 60, 120))
    assert not returned.update(1.6, [person], (200, 200))
    assert not returned.update(2.6, [], (200, 200))


def sideways(xs, *, enabled=True, ys=(0, 1, 3, 10), times=(0, 0.2, 0.4, 0.6), widen=True):
    detector = OccludedDescent(allow_lateral=enabled, wait_s=1)
    for t, x, y in zip(times, xs, ys, strict=True):
        points = np.zeros((17, 3))
        points[5:7] = [100 + x, 50 + y, 0.95]
        points[11:13] = [100 + x, 100, 0.9]
        width = 25 if widen and t == times[-1] else 20
        obj = TrackedObject(
            1, "person", 0.9, (100 + x - width, 30 + y, 100 + x + width, 130), points
        )
        assert not detector.update(t, [obj], (200, 200))
    return detector.update(times[-1] + 1, [], (200, 200))


@pytest.mark.parametrize("direction", [-1, 1])
def test_accelerating_sideways_descent_requires_opt_in(direction):
    offsets = [direction * d for d in (0, 3, 10, 26)]
    assert not sideways(offsets, enabled=False)
    event = sideways(offsets)
    assert event.verified is None
    assert event.details["lateral_shoulder_shift"] == pytest.approx(0.26 * direction)


def test_lateral_walk_or_reversal_is_not_a_fall():
    assert not sideways([0, 10, 20, 30])
    assert not sideways([0, 3, 10, 26], ys=(0, 0, 0, 0))
    assert not sideways([0, 10, 6, 26])
    assert not sideways([0, 3, 10, 26], widen=False)
    # A longer frame interval accounts for the larger last step.
    assert not sideways([0, 4, 12, 26], times=(0, 0.2, 0.34, 0.62))


@pytest.mark.parametrize(
    "guard,feet_visible,expected", [(False, True, True), (True, True, False), (True, False, True)]
)
def test_bending_with_visible_stationary_feet(guard, feet_visible, expected):
    detector = OccludedDescent(guard_stationary=guard, wait_s=1)
    for i, offset in enumerate([0, 2, 7, 30]):
        points = np.zeros((17, 3))
        points[5:7] = [100, 50 + offset, 0.95]
        points[11:13] = [100, 100, 0.9]
        points[15:17] = [100, 125, 0.9 if feet_visible else 0.1]
        person = TrackedObject(1, "person", 0.9, (80, 30 + offset, 120, 130), points)
        assert not detector.update(i * 0.2, [person], (200, 200))
    assert bool(detector.update(1.6, [], (200, 200))) is expected


@pytest.mark.parametrize("fps", [5, 10, 15, 30])
def test_same_descent_at_different_sampling_rates(fps):
    detector = OccludedDescent(wait_s=1)
    for i in range(round(1.6 * fps) + 1):
        t = i / fps
        offset = 30 * (max(t - 1, 0) / 0.6) ** 3
        points = np.zeros((17, 3))
        points[5:7] = [100, 50 + offset, 0.95]
        points[11:13] = [100, 100, 0.9]
        person = TrackedObject(1, "person", 0.9, (80, 30 + offset, 120, 130), points)
        assert not detector.update(t, [person], (200, 200))
    assert not detector.update(2.5, [], (200, 200))
    event = detector.update(2.6, [], (200, 200))
    assert event.t_start == pytest.approx(1.0)
    assert event.details["last_visible_t"] == pytest.approx(1.6)
    assert event.details["confirm_t"] == pytest.approx(2.6)


@pytest.mark.parametrize("change_id", [False, True])
def test_dense_samples_cannot_bridge_gaps_or_track_changes(change_id):
    detector = OccludedDescent(wait_s=1)
    for i in range(7):
        if not change_id and 0 < i < 4:
            continue
        points = np.zeros((17, 3))
        points[5:7] = [100, 50 + i**2, 0.95]
        points[11:13] = [100, 100, 0.9]
        person = TrackedObject(
            2 if change_id and i >= 4 else 1, "person", 0.9, (80, 30 + i**2, 120, 130), points
        )
        detector.update(i / 10, [person], (200, 200))
    assert not detector.update(1.6, [], (200, 200))
