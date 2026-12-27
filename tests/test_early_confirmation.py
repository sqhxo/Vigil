import numpy as np
import pytest

from vigil.domain.falls import FallDetector, FallParams
from vigil.domain.models import Observation, TrackedObject


def lying(t, visible=True):
    points = np.zeros((17, 3))
    points[5:7] = [20, 70, 0.9]
    points[11:13] = [70, 70, 0.9]
    return Observation(
        t, [TrackedObject(1, "person", 0.9, (0, 50, 100, 100), points if visible else None)]
    )


def start(enabled=True):
    detector = FallDetector(FallParams(allow_early_confirmation=enabled))
    detector.update(Observation(0, [TrackedObject(1, "person", 0.9, (10, 0, 50, 100))]))
    assert not detector.update(lying(0.2))
    return detector


def test_clear_descent_confirms_once_and_retains_interval():
    detector = start()
    (event,) = detector.update(lying(0.4))
    assert event.verified is None and event.details["confirm_t"] == 0.4
    for t in (0.6, 0.8):
        assert not detector.update(lying(t))
    detector.close()
    assert detector.events == [event] and event.closed and event.t_end == 0.8
    assert not start(False).update(lying(0.4))


@pytest.mark.parametrize("middle", [Observation(0.3, []), lying(0.3, False)])
def test_interrupted_pose_requires_fresh_evidence(middle):
    detector = start()
    assert not detector.update(middle)
    assert not detector.update(lying(0.4))
    assert detector.update(lying(0.6))


def test_sparse_or_nearly_simultaneous_samples_cannot_accelerate_alert():
    detector = start()
    assert not detector.update(lying(0.25))
    assert not detector.update(lying(0.6))
