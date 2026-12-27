import numpy as np
import pytest

from vigil.domain.falls import FallDetector, FallParams
from vigil.domain.models import Observation, TrackedObject


def sample(t, upright=False, *, ankle_shift=0, hip_shift=0, confidence=1, wide=False):
    points = np.zeros((17, 3))
    points[5:7] = (40, 20, 1) if upright else (10, 52, 1)
    points[11:13] = (40 + hip_shift, 55, 1)
    points[15:17] = (40, 95, 1)
    points[15] = (40 + ankle_shift, 95, confidence)
    box = (0, 20, 110, 100) if wide else (0, 0, 80, 100)
    return Observation(t, [TrackedObject(1, "person", 0.9, box, points)])


def test_one_possible_fall_even_when_standard_detector_later_confirms():
    detector = FallDetector(FallParams(allow_anchored_collapse=True))
    detector.update(sample(0, upright=True))
    for t in (0.2, 0.4, 0.6):
        assert not detector.update(sample(t))
    (event,) = detector.update(sample(0.8))
    assert detector.active() == [event]
    assert event.verified is None and event.details["confirm_t"] == 0.8
    for t in (1, 1.2, 1.4, 1.6):
        assert not detector.update(sample(t, wide=True))
    assert not detector.close()
    assert event.closed and detector.events == [event]


@pytest.mark.parametrize("change", [{"ankle_shift": 12}, {"hip_shift": 14}, {"confidence": 0.2}])
def test_unstable_or_occluded_landmarks_break_streak(change):
    detector = FallDetector(FallParams(allow_anchored_collapse=True))
    detector.update(sample(0, upright=True))
    for t in (0.2, 0.4, 0.6, 0.8, 1):
        detector.update(sample(t, **(change if t == 0.6 else {})))
    detector.close()
    assert not detector.events


def test_missing_frame_breaks_streak_and_default_remains_disabled():
    for enabled in (False, True):
        detector = FallDetector(FallParams(allow_anchored_collapse=enabled))
        detector.update(sample(0, upright=True))
        for t in (0.2, 0.4, 0.6, 0.8, 1):
            detector.update(Observation(t, []) if enabled and t == 0.6 else sample(t))
        detector.close()
        assert not detector.events
