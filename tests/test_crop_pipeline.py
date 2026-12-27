"""Exercise recovered event reporting and batch isolation without neural inference."""

from types import SimpleNamespace

import numpy as np

from vigil.config import Config
from vigil.domain.models import Observation, TrackedObject
from vigil.gateways.yolo import Detections, Poses
from vigil.services import analysis


def test_recovery_reaches_report_and_rules_without_fabricated_tracks(tmp_path, monkeypatch):
    frame = np.zeros((220, 240, 3), dtype=np.uint8)
    pose = np.zeros((17, 3), dtype=np.float32)
    pose[5] = [120, 72, 0.9]
    pose[11] = [132, 88, 0.9]
    objects = {
        0: [TrackedObject(1, "person", 0.9, (100, 20, 140, 120))],
        0.2: [TrackedObject(1, "person", 0.9, (105, 58, 150, 128), pose)],
    }

    class ControlledModel:
        names = {0: "person"}
        version = runtime = "controlled adapter; no neural inference"

        def __init__(self, directory, name, device, pose=False):
            self.name, self.is_pose = name, pose

        def __call__(self, image, imgsz, confidence):
            if self.is_pose:
                return Poses(np.array([[70, 94, 150, 154, 0.8, 0]]), np.zeros((1, 17, 3)))
            assert image.shape == (161, 151, 3)
            return Detections(np.array([[18, 57, 98, 117, 0.85, 0]]), image.shape[:2])

    def perception(*args):
        return lambda t, detected, poses: Observation(t, objects.get(t, []), frame.shape[:2])

    monkeypatch.setattr(analysis, "Yolo", ControlledModel)
    monkeypatch.setattr(analysis, "Perception", perception)
    monkeypatch.setattr(
        analysis.Analyzer, "_objects", lambda *a: Detections(np.empty((0, 6)), frame.shape[:2])
    )
    monkeypatch.setattr(
        analysis.video,
        "probe",
        lambda path: SimpleNamespace(width=240, height=220, fps=5, frame_count=6, duration_s=1.2),
    )
    monkeypatch.setattr(
        analysis.video,
        "sample",
        lambda *a, **k: iter((t, frame) for t in (0, 0.2, 0.4, 0.6, 0.8, 1.0)),
    )
    config = Config.model_validate(
        {
            "models": {"device": "cuda:0", "crowd_imgsz": 0},
            "falls": {"allow_crop_recovery": True},
            "rules": [{"name": "Possible fall", "conditions": [{"fall": {}}]}],
        }
    )
    analyzer = analysis.Analyzer(config)
    first, second = [analyzer.analyze(tmp_path / name) for name in ("one.mp4", "two.mp4")]
    for report in (first, second):
        (event,) = report.filter_events(event_type="fall")
        assert event.verified is None
        assert event.details["confirm_t"] == 0.8
        assert event.details["crop_pose_iou"] == 1
        assert report.alerts[0].t_triggered == 0.8
        assert len(report.tracks) == 1
        assert len(report.tracks[0].boxes) == 2
        assert report.model_validate_json(report.model_dump_json()).events == report.events
    assert first.events == second.events
    assert first.alerts == second.alerts
