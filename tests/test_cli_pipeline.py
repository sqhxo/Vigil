"""Exercise CLI orchestration with real decoding and a controlled inference adapter."""

import json
import shutil
import subprocess

import numpy as np
import pytest

from vigil.__main__ import main
from vigil.gateways.yolo import Detections
from vigil.report import Report
from vigil.services import analysis


class ControlledDetector:
    names = {0: "person"}
    version = "test"
    runtime = "controlled test adapter; not neural inference"

    def __init__(self, directory, name, device, pose=False):
        self.name = name

    def __call__(self, frame, imgsz, confidence):
        return Detections(np.array([[10, 5, 20, 45, 0.9, 0]], dtype=np.float32), frame.shape[:2])


@pytest.fixture
def batch(tmp_path, monkeypatch):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg/ffprobe are required for real decode integration")
    monkeypatch.setattr(analysis, "Yolo", ControlledDetector)
    source = tmp_path / "videos"
    source.mkdir()
    for suffix in ("avi", "mkv"):
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=black:s=64x48:r=5",
                "-t",
                "2",
                "-c:v",
                "ffv1",
                str(source / f"same.{suffix}"),
            ],
            check=True,
            capture_output=True,
        )
    config = tmp_path / "rules.yaml"
    config.write_text(
        "models: {pose: null, crowd_imgsz: 0}\n"
        "crowd: {min_people: 1, min_duration_s: 0.4}\n"
        "zones:\n  - name: hall\n    polygon: [[0, 0], [1, 0], [1, 1], [0, 1]]\n"
        "rules:\n  - name: Person in hall\n"
        "    conditions:\n      - objects: {classes: [person], zone: hall}\n"
        "    min_duration_s: 0.4\n",
        encoding="utf-8",
    )
    return source, config, tmp_path / "reports"


def test_batch_isolates_corrupt_file_and_video_state_and_preserves_same_stem(batch, capsys):
    source, config, output = batch
    (source / "broken.mp4").write_bytes(b"not a video")
    assert main(["analyze", str(source), "-o", str(output), "-c", str(config), "--no-vlm"]) == 1
    assert sorted(p.name for p in output.iterdir()) == ["same.avi.json", "same.mkv.json"]
    reports = [Report.model_validate_json(p.read_text()) for p in sorted(output.iterdir())]
    for report in reports:
        assert report.analysis.samples == 10
        assert report.summary_source == "template"
        assert {event.type for event in report.events} == {"appearance", "zone", "crowd"}
        assert len(report.alerts) == 1
        assert report.alerts[0].rule == "Person in hall"
        assert report.alerts[0].t_triggered >= 0.4
        assert report.tracks[0].id == 1
    assert reports[0].events == reports[1].events
    left, right = reports[0].alerts[0], reports[1].alerts[0]
    assert left.track_ids == right.track_ids
    assert left.rule == right.rule
    assert (left.t_start, left.t_triggered, left.t_end) == pytest.approx(
        (right.t_start, right.t_triggered, right.t_end), abs=1e-6
    )
    assert "broken.mp4" in capsys.readouterr().err


def test_cli_filter_finds_reported_zone_and_rejects_bad_time(batch, capsys):
    source, config, output = batch
    assert main(["analyze", str(source / "same.avi"), "-o", str(output), "-c", str(config)]) == 0
    report = output / "same.json"
    capsys.readouterr()
    assert (
        main(
            [
                "filter",
                str(report),
                "--type",
                "zone",
                "--zone",
                "hall",
                "--label",
                "person",
                "--start",
                "0.5",
                "--end",
                "1.5",
            ]
        )
        == 0
    )
    matches = json.loads(capsys.readouterr().out)
    assert len(matches) == 1 and matches[0]["zone"] == "hall"
    for invalid in ("nan", "inf", "-1"):
        assert main(["filter", str(report), "--start", invalid]) == 1
        assert "finite nonnegative" in capsys.readouterr().err


def test_malformed_rule_config_fails_before_model_loading(tmp_path, monkeypatch, capsys):
    path = tmp_path / "clip.mp4"
    path.touch()
    config = tmp_path / "invalid.yaml"
    config.write_text("rules: [", encoding="utf-8")

    def unexpected(*args, **kwargs):
        raise AssertionError("invalid config must be rejected before inference")

    monkeypatch.setattr(analysis, "Yolo", unexpected)
    assert main(["analyze", str(path), "-o", str(tmp_path / "out"), "-c", str(config)]) == 1
    assert str(config) in capsys.readouterr().err
