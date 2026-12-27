from datetime import datetime
from pathlib import Path

import pytest

from scripts.score_fall_reports import ClipTruth, score
from vigil.domain.models import EventType
from vigil.report import AnalysisOut, EventOut, Report, VideoOut


def write_report(directory: Path, name: str, *falls: EventOut) -> None:
    report = Report(
        video=VideoOut(
            path=f"clips/{name}.mp4", width=100, height=100, fps=30, frame_count=240, duration_s=8
        ),
        analysis=AnalysisOut(
            started_at=datetime.fromisoformat("2026-12-17T00:00:00+00:00"),
            elapsed_s=2,
            device="cpu",
            detector="detector",
            sample_fps=5,
            samples=40,
        ),
        events=list(falls),
    )
    (directory / f"{name}.json").write_text(report.model_dump_json(), encoding="utf-8")


def test_fall_matching_counts_possible_and_verified_and_requires_measured_delay(tmp_path: Path):
    write_report(
        tmp_path,
        "positive",
        EventOut(id=1, type=EventType.FALL, t_start=0.5, t_end=6, details={"confirm_t": 2.5}),
        EventOut(id=2, type=EventType.FALL, t_start=1, t_end=1, verified=True),
        EventOut(id=3, type=EventType.FALL, t_start=0, t_end=1, verified=True),
        EventOut(id=4, type=EventType.FALL, t_start=4.5, t_end=5, verified=False),
    )
    manifest = {"positive.json": [(1.0, 2.0), (4.0, 5.0)]}
    baseline = score(tmp_path, manifest)
    assert (baseline["tp"], baseline["fp"], baseline["fn"]) == (2, 1, 0)
    assert baseline["confirmation_delay_samples"] == 1
    assert baseline["median_confirmation_delay_s"] == -1.5

    verified = score(tmp_path, manifest, confirmed_only=True)
    assert (verified["tp"], verified["fp"], verified["fn"]) == (1, 1, 1)
    assert verified["confirmation_delay_samples"] == 0
    assert verified["median_confirmation_delay_s"] is None


def test_coverage_excludes_missing_wrong_source_and_invalid_reports(tmp_path: Path):
    write_report(tmp_path, "negative", EventOut(id=1, type=EventType.FALL, t_start=1, t_end=2))
    write_report(tmp_path, "alternate")
    (tmp_path / "corrupt.json").write_text("no report", encoding="utf-8")
    result = score(
        tmp_path,
        {
            "negative.json": ClipTruth(video=Path("clips/negative.mp4"), duration_s=8, truth_s=[]),
            "missing.json": ClipTruth(
                video=Path("clips/missing.mp4"), duration_s=8, truth_s=[(1, 2)]
            ),
            "alternate.json": ClipTruth(video=Path("clips/wrong.mp4"), duration_s=8, truth_s=[]),
            "corrupt.json": ClipTruth(video=Path("clips/corrupt.mp4"), duration_s=8, truth_s=[]),
        },
    )
    assert result["coverage"] == {
        "expected_clips": 4,
        "scored_clips": 1,
        "expected_positive_clips": 1,
        "expected_negative_clips": 3,
        "expected_falls": 1,
        "missing_reports": 1,
        "invalid_reports": 2,
    }
    assert result["recall"] is None
    assert result["negative_false_alarms"] == 1
    assert result["negative_false_alarms_per_hour"] == 450
    assert result["analysis_s_per_video_s"] == 0.25


def test_inventory_rejects_annotations_past_the_video(tmp_path: Path):
    invalid = ClipTruth(video=Path("clips/positive.mp4"), duration_s=8, truth_s=[(7.5, 8.5)])
    with pytest.raises(ValueError, match="interval exceeds the video duration"):
        score(tmp_path, {"positive.json": invalid})
