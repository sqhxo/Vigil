import numpy as np
import pytest

from vigil.domain.falls import FallDetector, FallParams
from vigil.domain.models import Observation, TrackedObject
from vigil.gateways.yolo import Detections, Poses
from vigil.report import EventOut
from vigil.services.fall_recovery import CropFallRecovery

FRAME = np.zeros((220, 240, 3), dtype=np.uint8)
UPRIGHT = TrackedObject(1, "person", 0.9, (100, 20, 140, 120))
LYING = TrackedObject(1, "person", 0.9, (70, 94, 150, 154))
POSE = np.zeros((17, 3), dtype=np.float32)
POSE[5] = [120, 72, 0.9]
POSE[11] = [132, 88, 0.9]
DESCENT = TrackedObject(1, "person", 0.9, (105, 58, 150, 128), POSE)


class Detector:
    names = {0: "person"}

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, view: np.ndarray, imgsz: int, confidence: float) -> Detections:
        assert view.shape == (161, 151, 3)
        assert imgsz == 640 and confidence == 0.65
        self.calls += 1
        return Detections(np.array([[18, 57, 98, 117, 0.85, 0]]), view.shape[:2])


class Pose:
    def __init__(self) -> None:
        self.agrees = True
        self.calls = 0

    def __call__(self, frame: np.ndarray, imgsz: int, confidence: float) -> Poses:
        assert frame is FRAME
        assert imgsz == 640 and confidence == 0.50
        self.calls += 1
        box = LYING.box if self.agrees else (0, 0, 7, 7)
        return Poses(np.array([[*box, 0.8, 0]]), np.zeros((1, 17, 3)))


@pytest.fixture
def recovery() -> tuple[CropFallRecovery, FallDetector, Detector, Pose]:
    normal = FallDetector(FallParams())
    detector, pose = Detector(), Pose()
    return CropFallRecovery(normal, detector, pose), normal, detector, pose


def update(controller: CropFallRecovery, t: float, *objects: TrackedObject):
    return controller.update(Observation(t, list(objects), FRAME.shape[:2]), FRAME)


def test_recovers_once_after_a_stable_crop_without_inserting_track_observations(recovery):
    controller, normal, detector, pose = recovery
    car = TrackedObject(2, "car", 0.8, (0, 0, 10, 10))
    assert not update(controller, 0, UPRIGHT)
    assert not update(controller, 0.2, DESCENT)
    assert not update(controller, 0.4, car)
    assert not update(controller, 0.6)
    (event,) = update(controller, 0.8)

    assert (event.t_start, event.t_end) == (0, 0.8)
    assert event.verified is None and event.track_ids == [1]
    assert event.details == {
        "confirm_t": 0.8,
        "crop_first_match_t": 0.4,
        "crop_box_x1": 70,
        "crop_box_y1": 94,
        "crop_box_x2": 150,
        "crop_box_y2": 154,
        "crop_detector_confidence": 0.85,
        "crop_pose_iou": 1,
    }
    serialized = EventOut.from_event(event, event_id=1, description="Possible fall")
    restored = EventOut.model_validate_json(serialized.model_dump_json())
    assert restored.details == event.details and restored.verified is None
    assert controller.active() == [event] and not event.closed
    assert not update(controller, 1.0)
    assert not controller.active() and event.closed
    assert not controller.close() and controller.events == [event]
    assert not normal.events
    assert detector.calls == pose.calls == 3


def test_pose_disagreement_restarts_the_evidence_timer(recovery):
    controller, _, detector, pose = recovery
    update(controller, 0, UPRIGHT)
    update(controller, 0.2, DESCENT)
    assert not update(controller, 0.4)
    pose.agrees = False
    assert not update(controller, 0.6)
    pose.agrees = True
    assert not update(controller, 0.8)
    assert not update(controller, 1.0)
    (event,) = update(controller, 1.2)
    assert event.details["crop_first_match_t"] == 0.8
    assert event.details["confirm_t"] == 1.2
    assert detector.calls == pose.calls == 5


def test_ambiguous_tracks_and_reappearance_cancel_the_search(recovery):
    controller, _, detector, pose = recovery
    other_person = TrackedObject(2, "person", 0.8, (180, 60, 200, 190))
    update(controller, 0, UPRIGHT)
    update(controller, 0.2, DESCENT, other_person)
    assert not update(controller, 0.4)
    assert detector.calls == pose.calls == 0

    update(controller, 0.6, DESCENT)
    assert not update(controller, 0.8)
    update(controller, 1.0, other_person)
    assert not update(controller, 1.2)
    assert not controller.events
    assert detector.calls == pose.calls == 1


def test_does_not_infer_past_the_search_deadline(recovery):
    controller, _, detector, pose = recovery
    update(controller, 0, UPRIGHT)
    update(controller, 0.2, DESCENT)
    assert not update(controller, 0.4)
    assert not update(controller, 2.01)
    assert not controller.close()
    assert not controller.events
    assert detector.calls == pose.calls == 1


def test_later_tracked_confirmation_cannot_reopen_the_same_fall(recovery):
    controller, normal, detector, pose = recovery
    update(controller, 0, UPRIGHT)
    update(controller, 0.2, DESCENT)
    for t in (0.4, 0.6):
        assert not update(controller, t)
    (event,) = update(controller, 0.8)
    for t in (1.0, 1.2, 1.4, 1.6):
        assert not update(controller, t, LYING)
        assert not controller.active()
    assert len(normal.events) == 1
    assert normal.events[0].details["confirm_t"] == 1.6
    assert not controller.close()
    assert controller.events == [event]
    assert detector.calls == pose.calls == 3
