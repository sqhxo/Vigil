import numpy as np
import pytest

from vigil.config import Config, load_config
from vigil.domain.falls import FallParams
from vigil.domain.models import Observation, TrackedObject
from vigil.domain.trajectory import N_FEATURES, WINDOW, History, Network, TrajectoryDetector


def person(t, ident=1, scale=1):
    points = np.zeros((17, 3))
    points[5:7] = [20 * scale, (20 + 25 * t) * scale, 0.9]
    return TrackedObject(
        ident, "person", 0.9, tuple(scale * x for x in (10, 10 + 25 * t, 40, 130)), points
    )


def test_features_have_no_absolute_pixel_scale_and_reset_on_gaps():
    a, b = History(), History()
    for i in range(12):
        t = i / 5
        row = a.push(t, person(t))
        assert row.shape == (WINDOW, N_FEATURES)
        np.testing.assert_allclose(row, b.push(t, person(t, scale=2)))
    assert not a.push(4, person(4))[:-1].any()


def test_confirmation_gap_and_duplicate_suppression():
    d = TrajectoryDetector(FallParams(model_min_s=0.15), lambda batch: np.full(len(batch), 0.9))
    for t in (0, 0.2, 0.4):
        assert not d.update(Observation(t, [person(t), person(t, 2)]))
    [event] = d.update(Observation(0.6, [person(0.6), person(0.6, 2)]))
    assert event.verified is None and event.details["confirm_t"] == 0.6
    assert d.active() == [event]
    d.update(Observation(0.8, []))
    assert event.closed and not d.active()
    assert not d.update(Observation(1.0, [person(1)]))
    d.close()
    assert not d.states


def test_invalid_profile_and_missing_pose():
    with pytest.raises(ValueError, match="5 fps"):
        Config.model_validate(
            {"detection": {"sample_fps": 10}, "falls": {"trajectory_model": "x.npz"}}
        )
    with pytest.raises(ValueError, match="standalone"):
        Config.model_validate({"falls": {"trajectory_model": "x.npz", "model": "y.npz"}})
    with pytest.raises(ValueError, match="pose"):
        Config.model_validate({"models": {"pose": None}, "falls": {"trajectory_model": "x.npz"}})


def test_weights_batch_matches_single():
    cfg = load_config("configs/gpu-trajectory.yaml")
    network = Network(cfg.falls.trajectory_model)
    windows = np.random.default_rng(42).normal(size=(4, WINDOW, N_FEATURES))
    batch = network(windows)
    assert np.all((batch >= 0) & (batch <= 1))
    np.testing.assert_allclose(batch, [network([w])[0] for w in windows], atol=2e-6)


def test_hybrid_report_selects_one_rule_stream(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from vigil.domain.models import Event, EventType
    from vigil.gateways.yolo import Detections
    from vigil.services import analysis

    frame = np.zeros((160, 160, 3), dtype=np.uint8)
    model = SimpleNamespace(name="test", names={0: "person"}, version="test", runtime="controlled")
    monkeypatch.setattr(analysis, "Yolo", lambda *a, **k: model)
    monkeypatch.setattr(analysis, "Network", lambda path: lambda x: np.ones(len(x)))
    monkeypatch.setattr(
        analysis,
        "Perception",
        lambda *a: lambda t, *args: Observation(t, [person(t)], frame.shape[:2]),
    )
    monkeypatch.setattr(
        analysis.Analyzer, "_objects", lambda *a: Detections(np.empty((0, 6)), frame.shape[:2])
    )
    monkeypatch.setattr(
        analysis.video,
        "probe",
        lambda path: SimpleNamespace(width=160, height=160, fps=5, frame_count=6, duration_s=1.2),
    )
    monkeypatch.setattr(
        analysis.video, "sample", lambda *a, **k: iter((i / 5, frame) for i in range(6))
    )
    config = load_config("configs/gpu-hybrid.yaml").model_dump()
    config["models"]["crowd_imgsz"] = 0
    config["rules"] = [{"name": "possible", "conditions": [{"fall": {}}]}]
    analyzer = analysis.Analyzer(Config.model_validate(config))
    report = analyzer.analyze(tmp_path / "fallback.mp4")
    [event] = report.filter_events(event_type="fall")
    assert event.verified is None and event.details["confirm_t"] == 0.6
    assert [a.t_triggered for a in report.alerts] == [0.6]

    def late(self):
        e = Event(
            EventType.FALL,
            0.2,
            1.0,
            label="person",
            track_ids=[1],
            details={"confirm_t": 1.0},
            closed=True,
        )
        self._recovered.append(e)
        return [e]

    monkeypatch.setattr(analysis.CropFallRecovery, "close", late)
    report = analyzer.analyze(tmp_path / "primary.mp4")
    [event] = report.filter_events(event_type="fall")
    assert event.details["confirm_t"] == 1.0
    assert [a.t_triggered for a in report.alerts] == [1.0]
