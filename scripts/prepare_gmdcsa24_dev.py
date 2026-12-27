"""Prepare the historical Vigil GMDCSA24 dev inputs and fall-transition manifest."""

import argparse
import csv
import hashlib
import json
import re
import subprocess
from collections import defaultdict
from math import isfinite
from pathlib import Path

SUBJECT = "Subject_4"
PATH_PATTERN = re.compile(r"Subject_4/(ADL|Fall)/([0-9]{2})")


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def duration_seconds(path: Path) -> float:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=duration",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture_output=True,
        check=True,
        text=True,
    )
    duration = float(result.stdout.strip())
    if not isfinite(duration) or duration <= 0:
        raise ValueError(f"invalid video duration for {path}")
    return duration


def prepare(datasets: Path, output: Path) -> None:
    datasets = datasets.resolve()
    omnifall = datasets / "omnifall"
    raw = datasets / "gmdcsa24"
    releases = [p for p in (raw, *raw.glob("ekramalam-GMDCSA24-*")) if (p / "Subject 4").is_dir()]
    if len(releases) != 1:
        raise ValueError(f"expected one GMDCSA24 release with Subject 4 under {raw}")
    release = releases[0]

    label_ids = omnifall / "labels/label2id.csv"
    annotations = omnifall / "labels/GMDCSA24.csv"
    splits = omnifall / "splits/cs/gmdcsa24"
    dev_split = splits / "test.csv"
    # Vigil historically assigned OmniFall's GMDCSA24 test subject to development.
    paths = [row["path"] for row in rows(dev_split)]
    if (
        not paths
        or len(paths) != len(set(paths))
        or any(not PATH_PATTERN.fullmatch(p) for p in paths)
    ):
        raise ValueError(f"expected unique {SUBJECT} recordings in {dev_split}")
    for split in ("train", "val"):
        if any(Path(row["path"]).parts[0] == SUBJECT for row in rows(splits / f"{split}.csv")):
            raise ValueError(f"{SUBJECT} also occurs in the OmniFall {split} split")

    fall_id = {row["label"]: row["id"] for row in rows(label_ids)}["fall"]
    timelines = defaultdict(list)
    dev_paths = set(paths)
    for row in rows(annotations):
        if row["path"] in dev_paths:
            timelines[row["path"]].append(row)

    clips = {}
    inputs = {}
    for path in sorted(paths):
        _, category, index = path.split("/")
        source = release / "Subject 4" / category / f"{index}.mp4"
        duration = duration_seconds(source)
        labels = timelines[path]
        if not labels or any(r["subject"] != "4" or r["dataset"] != "GMDCSA24" for r in labels):
            raise ValueError(f"missing or inconsistent labels for {path}")
        truth = sorted(
            (float(r["start"]), float(r["end"])) for r in labels if r["label"] == fall_id
        )
        if bool(truth) != (category == "Fall") or any(
            not 0 <= start < end <= duration for start, end in truth
        ):
            raise ValueError(f"fall labels disagree with category or duration for {path}")
        key = f"{category.lower()}-{index}"
        inputs[f"{key}.mp4"] = source
        clips[f"{key}.json"] = {
            "video": source.relative_to(datasets).as_posix(),
            "duration_s": duration,
            "truth_s": truth,
        }

    input_dir = output / "inputs"
    input_dir.mkdir(parents=True, exist_ok=True)
    unexpected = {path.name for path in input_dir.iterdir()} - inputs.keys()
    if unexpected:
        raise ValueError(f"unexpected inputs in {input_dir}: {', '.join(sorted(unexpected))}")
    for name, source in inputs.items():
        target = input_dir / name
        if target.is_symlink() and target.resolve() == source.resolve():
            continue
        target.symlink_to(source)

    manifest = {
        "dataset": "GMDCSA24",
        "split": "Vigil development from OmniFall cross-subject GMDCSA24 test",
        "subject": SUBJECT,
        "annotations": "OmniFall fall transitions, in video seconds",
        "source_sha256": {
            path.relative_to(datasets).as_posix(): digest(path)
            for path in (annotations, label_ids, dev_split)
        },
        "clips": clips,
    }
    manifest_path = output / "gmdcsa24-dev.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(clips)} clips in {input_dir} and wrote {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, default=Path("data/datasets"))
    parser.add_argument("--output", type=Path, default=Path("out/rebuilt/dev-validation"))
    args = parser.parse_args()
    try:
        prepare(args.datasets, args.output)
    except subprocess.CalledProcessError as exc:
        parser.exit(1, f"ffprobe failed: {exc.stderr.strip()}\n")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
