import numpy as np
import pytest

from vigil.config import load_config
from vigil.domain.falls import FallDetector, FallParams
from vigil.domain.models import Observation, TrackedObject


def person(t, *, bend=False, edge=False):
    f = min(t / 0.6, 1) ** 2
    points = np.zeros((17, 3))
    points[5:7] = [80, 60 + 50 * f, 0.9]
    points[11:13] = [110, 90 + (0 if bend else 25 * f), 0.9]
    return TrackedObject(1, "person", 0.9, (40, 40 + 45 * f, 140, 200 if edge else 160), points)


def run(samples, enabled=True):
    detector = FallDetector(FallParams(allow_partial_descent=enabled))
    for t, people in samples:
        detector.update(Observation(t, people, (200, 200)))
    detector.close()
    return detector.events


@pytest.mark.parametrize("fps,first_low", [(5, 0.6), (10, 0.5)])
def test_track_starts_in_motion(fps, first_low):
    samples = [(i / fps, [person(i / fps)]) for i in range(2 * fps)]
    assert not run(samples, False)
    (event,) = run(samples)
    assert event.verified is None and event.closed
    assert event.t_start == 0
    assert event.details["lying_t"] == pytest.approx(first_low)
    assert event.details["confirm_t"] == pytest.approx(first_low + 0.4)
    assert event.details["partial_shoulder_drop"] == pytest.approx(50 / 120)


@pytest.mark.parametrize("case", ["bend", "edge", "still", "gap", "crowd", "weak", "brief"])
def test_partial_descent_requires_uninterrupted_motion_and_sustained_low_pose(case):
    samples = []
    for i in range(5 if case == "brief" else 10):
        t = i / 5
        obj = person(1 if case == "still" else t, bend=case == "bend", edge=case == "edge")
        visible = [obj]
        if i == 2:
            if case == "gap":
                visible = []
            if case == "crowd":
                visible.append(TrackedObject(2, "person", 0.9, (5, 5, 25, 55)))
            if case == "weak":
                obj.keypoints[5, 2] = 0.1
        samples.append((t, visible))
    assert not run(samples)


def test_partial_descent_is_opt_in():
    original = load_config("configs/gpu-quality-guarded.yaml").model_dump()
    candidate = load_config("configs/gpu-quality-motion.yaml").model_dump()
    assert original["falls"]["allow_partial_descent"] is False
    original["falls"]["allow_partial_descent"] = True
    assert original == candidate
