import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from vigil.gateways import video


@pytest.fixture
def clip(tmp_path: Path) -> Path:
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 10.0, (64, 48))
    for index in range(30):
        writer.write(np.full((48, 64, 3), index * 8, np.uint8))
    writer.release()
    return path


def test_sample_keeps_frame_times(clip: Path) -> None:
    sampled = list(video.sample(clip, 5.0))
    assert [round(t, 3) for t, _ in sampled] == [round(0.2 * i, 3) for i in range(15)]
    assert [round(float(frame.mean()) / 8) for _, frame in sampled] == list(range(0, 30, 2))


def test_frame_at_finds_the_frame_shown_at_a_time(clip: Path) -> None:
    for t, index in ((0.0, 0), (1.3, 13), (2.9, 29)):
        frame = video.frame_at(clip, t)
        assert frame is not None and round(float(frame.mean()) / 8) == index
    assert video.frame_at(clip, 5.0) is None


def test_sample_phase_shifts_the_grid(clip: Path) -> None:
    sampled = list(video.sample(clip, 5.0, 0.5))
    assert [round(t, 3) for t, _ in sampled] == [round(0.1 + 0.2 * i, 3) for i in range(15)]
    assert [round(float(frame.mean()) / 8) for _, frame in sampled] == list(range(1, 30, 2))


def test_matroska_duration_uses_video_track_and_relative_time(tmp_path: Path) -> None:
    path = tmp_path / "delayed.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=black:s=64x48:r=10:d=2",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=d=8",
            "-vf",
            "setpts=PTS+5/TB",
            "-c:v",
            "ffv1",
            "-c:a",
            "pcm_s16le",
            str(path),
        ],
        check=True,
    )

    assert video.probe(path).duration_s == pytest.approx(2.0)
    assert [t for t, _ in video.sample(path, 1)] == pytest.approx([0.0, 1.0])
    assert video.frame_at(path, 1.95) is not None
    assert video.frame_at(path, 2.0) is None
