"""Stage full image sequences from three approved MOT development scenes."""

from __future__ import annotations

import argparse
import json
import subprocess
from configparser import ConfigParser
from fractions import Fraction
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SEQUENCES = {
    "MOT17-02": "mot17/mot17/train/MOT17-02-FRCNN",
    "MOT17-04": "mot17/mot17/train/MOT17-04-FRCNN",
    "MOT20-03": "mot20/MOT20/train/MOT20-03",
}


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def stage_clip(source: Path, video: Path) -> dict:
    config = ConfigParser()
    with (source / "seqinfo.ini").open(encoding="utf-8") as handle:
        config.read_file(handle)
    sequence = config["Sequence"]
    fps = sequence.getint("frameRate")
    frames = sequence.getint("seqLength")
    width = sequence.getint("imWidth")
    height = sequence.getint("imHeight")
    if min(fps, frames, width, height) < 1:
        raise ValueError(f"{source}: invalid sequence metadata")

    ground_truth = source / "gt/gt.txt"
    if not ground_truth.is_file() or ground_truth.stat().st_size == 0:
        raise ValueError(f"{source}: missing ground truth")
    image_dir = source / sequence["imDir"]
    extension = sequence["imExt"]
    expected = {f"{frame:06d}{extension}" for frame in range(1, frames + 1)}
    actual = {path.name for path in image_dir.glob(f"*{extension}") if path.is_file()}
    if actual != expected:
        raise ValueError(
            f"{source}: image sequence mismatch ({len(expected - actual)} missing, "
            f"{len(actual - expected)} extra)"
        )

    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-n",
            "-filter_threads",
            "2",
            "-framerate",
            str(fps),
            "-start_number",
            "1",
            "-i",
            str(image_dir / f"%06d{extension}"),
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-preset",
            "fast",
            "-crf",
            "15",
            "-pix_fmt",
            "yuv444p",
            str(video),
        ],
        check=True,
    )
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-threads",
            "4",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate,nb_read_frames:format=duration",
            "-of",
            "json",
            str(video),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    if probe.stderr:
        raise ValueError(f"{video}: decode errors: {probe.stderr.strip()}")
    metadata = json.loads(probe.stdout)
    (stream,) = metadata["streams"]
    duration = Fraction(metadata["format"]["duration"])
    if (
        int(stream["nb_read_frames"]) != frames
        or Fraction(stream["avg_frame_rate"]) != fps
        or (stream["width"], stream["height"]) != (width, height)
        or abs(duration - Fraction(frames, fps)) > Fraction(2, 1000)
    ):
        raise ValueError(f"{video}: video metadata differs from source sequence: {metadata}")
    return {
        "frames": frames,
        "fps": fps,
        "duration_s": float(duration),
        "width": width,
        "height": height,
        "video_sha256": sha256(video),
        "ground_truth_sha256": sha256(ground_truth),
    }


def prepare(datasets: Path, output: Path) -> Path:
    output = output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        staged = Path(temp)
        (staged / "inputs").mkdir()
        clips = {}
        for name, source in SEQUENCES.items():
            video = Path("inputs") / f"{name}.mkv"
            clips[name] = {
                "video": video.as_posix(),
                "ground_truth": f"{source}/gt/gt.txt",
                **stage_clip(datasets / source, staged / video),
            }
        (staged / "manifest.json").write_text(json.dumps({"clips": clips}, indent=2) + "\n")
        staged.rename(output)
    return output / "manifest.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(prepare(ROOT / "data/datasets", args.output))
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
