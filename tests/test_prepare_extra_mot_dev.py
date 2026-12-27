import json
import shutil
import subprocess

import pytest

from scripts import prepare_extra_mot_dev as dev


def make_sequence(source, *, frames=3, fps=30, width=65, height=48):
    (source / "img1").mkdir(parents=True)
    (source / "gt").mkdir()
    (source / "gt/gt.txt").write_text("1,1,1,1,2,2,1,1,1\n")
    (source / "seqinfo.ini").write_text(
        f"[Sequence]\nimDir=img1\nimExt=.jpg\nframeRate={fps}\nseqLength={frames}\n"
        f"imWidth={width}\nimHeight={height}\n"
    )


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="requires FFmpeg and ffprobe"
)
def test_stages_approved_sequences_at_native_geometry_and_rate(tmp_path):
    datasets = tmp_path / "datasets"
    output = tmp_path / "out"
    for name, source in dev.SEQUENCES.items():
        sequence = datasets / source
        make_sequence(sequence, fps=25 if name.startswith("MOT20") else 30)
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-filter_threads",
                "1",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=65x48",
                "-frames:v",
                "3",
                "-threads",
                "1",
                "-pix_fmt",
                "yuvj444p",
                str(sequence / "img1/%06d.jpg"),
            ],
            check=True,
        )
    manifest = json.loads(dev.prepare(datasets, output).read_text())
    assert set(manifest["clips"]) == {"MOT17-02", "MOT17-04", "MOT20-03"}
    for name, clip in manifest["clips"].items():
        assert clip["video"] == f"inputs/{name}.mkv"
        assert clip["fps"] == (25 if name == "MOT20-03" else 30)
        assert clip["frames"] == 3
        assert clip["duration_s"] == pytest.approx(3 / clip["fps"], abs=0.002)
        assert (clip["width"], clip["height"]) == (65, 48)
        assert clip["video_sha256"] == dev.sha256(output / clip["video"])
        assert clip["ground_truth_sha256"] == dev.sha256(datasets / clip["ground_truth"])


def test_rejects_missing_frame_without_publishing_manifest(tmp_path):
    datasets = tmp_path / "datasets"
    source = datasets / dev.SEQUENCES["MOT17-02"]
    make_sequence(source)
    (source / "img1/000001.jpg").touch()
    (source / "img1/000003.jpg").touch()
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="1 missing, 0 extra"):
        dev.prepare(datasets, output)
    assert not output.exists()
    assert list(tmp_path.iterdir()) == [datasets]


def test_refuses_to_replace_existing_output(tmp_path):
    output = tmp_path / "out"
    output.mkdir()
    with pytest.raises(FileExistsError, match="choose a new output directory"):
        dev.prepare(tmp_path / "datasets", output)
