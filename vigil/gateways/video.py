"""FFmpeg decoding with presentation timestamps relative to the first video frame."""

import json
import math
import re
import subprocess
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from queue import Queue
from threading import Thread

import numpy as np

EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov", ".m4v", ".webm"}
_SHOWINFO = re.compile(rb"\bn:\s*\d+\s+pts:\s*(-?\d+)\s+pts_time:\s*([\d.eE+-]+)")
_TIME_BASE = re.compile(rb"config in time_base:\s*(\d+)/(\d+)")
_DURATION_TAG = re.compile(r"(\d+):(\d{2}):(\d{2}(?:\.\d+)?)")


class VideoError(ValueError):
    """The input could not be decoded as video."""


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    frame_count: int
    duration_s: float


def _duration(stream: dict, container: dict) -> float:
    duration = stream.get("duration")
    if duration and duration != "N/A":
        return float(duration)

    # Matroska's DURATION tag can give the end timestamp of the video track,
    # while the container duration can include a longer audio track or initial offset.
    if "matroska" in container.get("format_name", "").split(","):
        start = stream.get("start_time")
        tag = stream.get("tags", {}).get("DURATION", "")
        if start is not None and start != "N/A" and (match := _DURATION_TAG.fullmatch(tag)):
            hours, minutes, seconds = match.groups()
            length = int(hours) * 3600 + int(minutes) * 60 + float(seconds) - float(start)
            if length > 0:
                return length

    duration = container.get("duration")
    return float(duration) if duration and duration != "N/A" else 0.0


def probe(path: Path) -> VideoInfo:
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_streams",
                "-show_format",
                "-of",
                "json",
                str(path.resolve()),
            ],
            capture_output=True,
            check=True,
        )
        metadata = json.loads(result.stdout)
        stream = metadata["streams"][0]
        rate = stream.get("avg_frame_rate", "0/0")
        fps = (
            float(Fraction(stream.get("r_frame_rate", "0")))
            if rate == "0/0"
            else float(Fraction(rate))
        )
        duration_s = _duration(stream, metadata.get("format", {}))
        count = stream.get("nb_frames")
        frame_count = int(count) if count and count != "N/A" else 0
        width, height = int(stream["width"]), int(stream["height"])
        if min(width, height) <= 0:
            raise ValueError("invalid dimensions")
        return VideoInfo(width, height, fps, frame_count, duration_s)
    except FileNotFoundError as exc:
        raise VideoError("ffprobe is required on PATH") from exc
    except subprocess.CalledProcessError as exc:
        raise VideoError(exc.stderr.decode(errors="replace").strip()) from exc
    except (ValueError, KeyError, IndexError, ZeroDivisionError) as exc:
        raise VideoError(f"unreadable video metadata in {path.name}") from exc


def _decode(
    path: Path,
    info: VideoInfo,
    selection: str | None = None,
) -> Iterator[tuple[float, np.ndarray]]:
    filters = ["setpts=PTS-STARTPTS"]
    if selection:
        filters.append(f"select='{selection}'")
    filters.append("showinfo")
    command = [
        "ffmpeg",
        "-hide_banner",
        "-nostdin",
        "-loglevel",
        "info",
        "-xerror",
        "-noautorotate",
        "-i",
        str(path.resolve()),
        "-map",
        "0:v:0",
        "-an",
        "-filter_threads",
        "1",
        "-vf",
        ",".join(filters),
        "-fps_mode",
        "passthrough",
        "-threads",
        "1",
        "-pix_fmt",
        "bgr24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    try:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError as exc:
        raise VideoError("ffmpeg is required on PATH") from exc
    assert process.stdout is not None
    stderr = process.stderr
    assert stderr is not None

    times: Queue[float | None] = Queue()
    diagnostic: deque[str] = deque(maxlen=6)

    def read_times() -> None:
        time_base = None
        try:
            for line in stderr:
                if scale := _TIME_BASE.search(line):
                    time_base = int(scale[1]) / int(scale[2])
                match = _SHOWINFO.search(line)
                if match is not None:
                    t = int(match[1]) * time_base if time_base is not None else float(match[2])
                    times.put(t)
                elif b"showinfo" not in line:
                    diagnostic.append(line.decode(errors="replace").strip())
        finally:
            times.put(None)

    reader = Thread(target=read_times, daemon=True)
    reader.start()
    try:
        frame_size = info.width * info.height * 3
        while raw := process.stdout.read(frame_size):
            t = times.get()
            if len(raw) != frame_size or t is None:
                raise VideoError("decoder returned an incomplete frame or missing timestamp")
            yield t, np.frombuffer(raw, np.uint8).reshape(info.height, info.width, 3)
        if process.wait():
            reader.join()
            raise VideoError("video decoding failed: " + "\n".join(diagnostic))
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()
        reader.join()
        process.stdout.close()
        stderr.close()


def sample(
    path: Path,
    fps: float,
    phase: float = 0.0,
    *,
    info: VideoInfo | None = None,
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield the first available frame at or after each sampling grid point."""
    if not math.isfinite(fps) or fps <= 0 or not 0 <= phase < 1:
        raise ValueError("sample fps must be positive and phase must be in [0, 1)")
    grid = f"t*{fps!r}-{phase!r}+1e-8"
    previous = f"prev_selected_t*{fps!r}-{phase!r}+1e-8"
    selection = f"gte({grid},0)*if(isnan(prev_selected_t),1,gt(floor({grid}),floor({previous})))"
    yield from _decode(path, info or probe(path), selection)


def frames(
    path: Path,
    *,
    info: VideoInfo | None = None,
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield every decoded frame and its presentation timestamp."""
    yield from _decode(path, info or probe(path))


def frame_at(path: Path, t: float) -> np.ndarray | None:
    """Return the frame shown at t, including between presentation timestamps."""
    info = probe(path)
    if t < 0 or (info.duration_s and t >= info.duration_s):
        return None
    decoded = frames(path, info=info)
    last_frame = None
    try:
        for presented, frame in decoded:
            if presented > t + 1e-8:
                break
            last_frame = frame
    finally:
        decoded.close()
    return last_frame
