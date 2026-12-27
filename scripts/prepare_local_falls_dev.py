"""Stage local OmniFall cross-subject validation clips and fall-transition truth."""

import argparse
import csv
import hashlib
import io
import json
import re
import subprocess
import tempfile
from collections import defaultdict
from itertools import pairwise
from math import isfinite
from pathlib import Path

DATASETS = ("le2i", "caucafall", "edf", "occu")
REVISION = "83572a37b9e3081df8c06a56874b1d1f2a19386c"
SPLITS = ("train", "val", "test")
RECORDING = re.compile(r"[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*")
BOUNDARY_TOLERANCE_S = 0.05


class ExcludedClip(ValueError):
    def __init__(self, reason: str, detail: str):
        super().__init__(detail)
        self.reason = reason


def _read_metadata(root: Path, relative: str, checksums: dict[str, str]) -> str:
    path = root / relative
    if path.resolve() != path:
        raise ValueError(f"{path}: expected an original local metadata file")
    data = path.read_bytes()
    checksums[relative] = hashlib.sha256(data).hexdigest()
    return data.decode("utf-8-sig")


def _csv_rows(root: Path, relative: str, fields: set[str], checksums: dict[str, str]):
    reader = csv.DictReader(io.StringIO(_read_metadata(root, relative, checksums)), strict=True)
    if (
        not reader.fieldnames
        or len(reader.fieldnames) != len(fields)
        or (set(reader.fieldnames) != fields)
    ):
        raise ValueError(f"{relative}: expected CSV fields {', '.join(sorted(fields))}")
    for row in reader:
        if None in row or any(value is None or value == "" for value in row.values()):
            raise ValueError(f"{relative}:{reader.line_num}: invalid CSV row")
        yield row


def _recording(path: str) -> str:
    if not RECORDING.fullmatch(path):
        raise ValueError(f"unsafe or invalid OmniFall recording path {path!r}")
    return path


def _split_paths(root: Path, dataset: str, checksums: dict[str, str]) -> dict[str, set[str]]:
    split_paths: dict[str, set[str]] = {}
    seen: set[str] = set()
    for split in SPLITS:
        paths = set()
        relative = f"splits/cs/{dataset}/{split}.csv"
        for row in _csv_rows(root, relative, {"path"}, checksums):
            path = _recording(row["path"])
            if path in paths:
                raise ValueError(f"{relative}: duplicate recording {path}")
            if path in seen:
                raise ValueError(f"{relative}: recording {path} also occurs in another split")
            paths.add(path)
        if not paths:
            raise ValueError(f"{relative}: empty split")
        split_paths[split] = paths
        seen.update(paths)
    return split_paths


def _annotation_rows(
    root: Path,
    dataset: str,
    known_ids: set[str],
    checksums: dict[str, str],
) -> dict[str, list[dict[str, str]]]:
    records: dict[str, list[dict[str, str]]] = defaultdict(list)
    relative = f"labels/{dataset}.csv"
    fields = {"path", "label", "start", "end", "subject", "cam", "dataset"}
    for row in _csv_rows(root, relative, fields, checksums):
        path = _recording(row["path"])
        if (
            row["dataset"] != dataset
            or row["label"] not in known_ids
            or not re.fullmatch(r"0|[1-9][0-9]*", row["subject"])
        ):
            raise ValueError(f"{relative}: inconsistent dataset, subject or label for {path}")
        previous = records[path]
        if previous and any(row[key] != previous[0][key] for key in ("subject", "cam")):
            raise ValueError(f"{relative}: conflicting subject or camera for {path}")
        previous.append(row)
    return records


def _grouping(
    dataset: str,
    split_paths: dict[str, set[str]],
    annotations: dict[str, list[dict[str, str]]],
) -> dict:
    grouping = {}
    previous_subjects: set[str] = set()
    for split, paths in split_paths.items():
        missing = paths - annotations.keys()
        if missing:
            raise ValueError(f"{dataset}/{split}: missing labels for {', '.join(sorted(missing))}")
        subjects = [annotations[path][0]["subject"] for path in paths]
        known = set(subjects) - {"0"}
        overlap = known & previous_subjects
        if overlap:
            raise ValueError(
                f"{dataset}/{split}: subjects cross splits: {', '.join(sorted(overlap))}"
            )
        grouping[split] = {
            "paths": len(paths),
            "known_subjects": sorted(known, key=int),
            "unknown_subject_paths": subjects.count("0"),
        }
        previous_subjects.update(known)
    return grouping


def _duration_seconds(path: Path) -> float:
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-protocol_whitelist",
                "file",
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
            timeout=30,
        )
    except subprocess.CalledProcessError as exc:
        raise ExcludedClip("video_probe_failed", exc.stderr.strip() or str(exc)) from exc
    except subprocess.TimeoutExpired as exc:
        raise ExcludedClip("video_probe_failed", "ffprobe timed out") from exc
    try:
        duration = float(result.stdout.strip())
    except ValueError as exc:
        raise ExcludedClip("invalid_duration", "no numeric video stream duration") from exc
    if not isfinite(duration) or duration <= 0:
        raise ExcludedClip("invalid_duration", "expected a finite positive video stream duration")
    return duration


def _truth(
    key: str, rows: list[dict[str, str]], duration: float, label_ids: dict[str, str]
) -> dict:
    intervals: dict[tuple[float, float], str] = {}
    for row in rows:
        try:
            start, end = float(row["start"]), float(row["end"])
        except ValueError as exc:
            raise ExcludedClip("invalid_timing", "expected numeric annotation endpoints") from exc
        if not 0 <= start < end or not isfinite(end):
            raise ExcludedClip("invalid_timing", f"invalid annotation interval {(start, end)}")
        if (start, end) in intervals:
            error = "duplicate" if intervals[start, end] == row["label"] else "conflicting"
            raise ValueError(f"{key}: {error} labels for interval {(start, end)}")
        intervals[start, end] = row["label"]

    spans = sorted(intervals)
    fall = [span for span in spans if intervals[span] == label_ids["fall"]]
    if any(end > duration for _, end in fall):
        raise ExcludedClip("invalid_timing", f"fall transition exceeds the {duration}s video")
    if any(left[1] > right[0] for left, right in pairwise(fall)):
        raise ExcludedClip("invalid_timing", "fall transitions overlap")
    if not fall and label_ids["fallen"] in intervals.values():
        raise ExcludedClip("invalid_timing", "fallen posture without a labeled fall transition")

    annotation_end = max(end for _, end in spans)
    if abs(annotation_end - duration) > BOUNDARY_TOLERANCE_S + 1e-9:
        raise ExcludedClip(
            "invalid_timing", f"annotation ends at {annotation_end}s, video ends at {duration}s"
        )
    covered_until = 0.0
    for start, end in spans:
        if covered_until - start > BOUNDARY_TOLERANCE_S:
            raise ExcludedClip("invalid_timing", "annotation intervals overlap materially")
        if start - covered_until > BOUNDARY_TOLERANCE_S:
            raise ExcludedClip("invalid_timing", f"unlabeled interval {covered_until}s–{start}s")
        covered_until = max(end, covered_until)

    return {
        "truth_s": fall,
        "annotation_end_s": annotation_end,
    }


def _clip(
    root: Path, dataset: str, key: str, rows: list[dict[str, str]], label_ids: dict[str, str]
) -> tuple[str, dict]:
    relative = f"videos/{dataset}/video/{key}.mp4"
    source = root / relative
    if source.resolve() != source:
        raise ValueError(f"{source}: expected an original local prepared video")
    if not source.is_file():
        raise ExcludedClip("missing_video", relative)
    duration = _duration_seconds(source)
    truth = _truth(f"{dataset}/{key}", rows, duration, label_ids)
    name = key.rsplit("/", 1)[-1][:48]
    digest = hashlib.sha256(f"{dataset}/{key}".encode()).hexdigest()[:20]
    clip = {
        "video": f"omnifall/{relative}",
        "duration_s": duration,
        "dataset": dataset,
        "recording": key,
        "subject": None if rows[0]["subject"] == "0" else rows[0]["subject"],
        "camera": rows[0]["cam"],
        **truth,
    }
    return f"{dataset}-{name}-{digest}", clip


def _stage(output: Path, datasets: Path, clips: dict[str, dict], manifest: dict) -> Path:
    inputs = output / "inputs"
    if inputs.is_symlink():
        raise ValueError(f"{inputs}: expected an input directory")
    inputs.mkdir(parents=True, exist_ok=True)
    planned = {f"{stem}.mp4": datasets / clip["video"] for stem, clip in clips.items()}
    for path in inputs.iterdir():
        if (
            path.name not in planned
            or not path.is_symlink()
            or path.resolve() != planned[path.name]
        ):
            raise ValueError(f"unexpected input {path}; use a fresh output directory")
    for name, source in planned.items():
        target = inputs / name
        try:
            target.symlink_to(source)
        except FileExistsError:
            if not target.is_symlink() or target.resolve() != source:
                raise

    destination = output / "local-falls-dev.json"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output, delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
            handle.close()
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    return destination


def prepare(datasets: Path, output: Path, per_kind: int | None = None) -> Path:
    if per_kind is not None and per_kind < 1:
        raise ValueError("per-kind must be a positive integer")
    datasets = datasets.resolve()
    root = datasets / "omnifall"
    checksums: dict[str, str] = {}
    revision = _read_metadata(root, "revision", checksums).strip()
    if revision != REVISION:
        raise ValueError(f"expected pinned OmniFall revision {REVISION}, found {revision!r}")
    label_ids = {}
    used_ids: set[str] = set()
    for row in _csv_rows(root, "labels/label2id.csv", {"label", "id"}, checksums):
        if row["label"] in label_ids or row["id"] in used_ids:
            raise ValueError("duplicate OmniFall label name or ID")
        label_ids[row["label"]] = row["id"]
        used_ids.add(row["id"])
    if not {"fall", "fallen"} <= label_ids.keys():
        raise ValueError("expected separate fall and fallen OmniFall labels")

    grouping = {}
    clips: dict[str, dict] = {}
    counts = {}
    exclusions = []
    unselected = []
    for dataset in DATASETS:
        split_paths = _split_paths(root, dataset, checksums)
        annotations = _annotation_rows(root, dataset, used_ids, checksums)
        grouping[dataset] = _grouping(dataset, split_paths, annotations)
        candidates = []
        for key in sorted(split_paths["val"]):
            try:
                stem, clip = _clip(root, dataset, key, annotations[key], label_ids)
            except ExcludedClip as exc:
                exclusions.append(
                    {"dataset": dataset, "recording": key, "reason": exc.reason, "detail": str(exc)}
                )
                continue
            candidates.append((stem, clip))

        dataset_counts = {"positive": 0, "negative": 0}
        # Rank paths by hash before applying a cap to avoid alphabetic scene clustering.
        for stem, clip in sorted(candidates, key=lambda pair: pair[0].rsplit("-", 1)[-1]):
            kind = "positive" if clip["truth_s"] else "negative"
            if per_kind is not None and dataset_counts[kind] >= per_kind:
                unselected.append(
                    {"dataset": dataset, "recording": clip["recording"], "kind": kind}
                )
                continue
            if stem in clips:
                raise ValueError(f"duplicate staged video stem {stem}")
            clips[stem] = clip
            dataset_counts[kind] += 1
        counts[dataset] = dataset_counts

    manifest = {
        "omnifall_revision": revision,
        "split": "OmniFall cross-subject validation (splits/cs/*/val.csv)",
        "source_sha256": {f"omnifall/{relative}": digest for relative, digest in checksums.items()},
        "split_grouping": grouping,
        "grouping_limits": (
            "Known subject IDs are checked for disjointness within each component. Subject 0 "
            "indicates an unknown identity. Cameras and clips from a shared subject may be "
            "correlated. Subject IDs are local to a component."
        ),
        "annotations": (
            "OmniFall fall transitions in video seconds. Fall endpoints are preserved exactly. "
            "Gaps, overlaps and differences between annotation and video end times are allowed "
            "within boundary_tolerance_s for timeline metadata."
        ),
        "boundary_tolerance_s": BOUNDARY_TOLERANCE_S,
        "selection": {
            "per_kind": per_kind,
            "method": "Ascending SHA-256 prefix of dataset/recording, among eligible clips",
            "selected_counts": counts,
            "unselected": unselected,
        },
        "exclusions": exclusions,
        "clips": {f"{stem}.json": clips[stem] for stem in sorted(clips)},
    }
    return _stage(output, datasets, clips, manifest)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, default=Path("data/datasets"))
    parser.add_argument("--output", type=Path, default=Path("out/rebuilt/local-dev"))
    parser.add_argument(
        "--per-kind", type=int, help="cap eligible clips per dataset and fall status"
    )
    args = parser.parse_args()
    try:
        destination = prepare(args.datasets, args.output, args.per_kind)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"{exc}\n")
    manifest = json.loads(destination.read_text(encoding="utf-8"))
    print(f"Prepared {len(manifest['clips'])} clips and wrote {destination}")
    return int(not manifest["clips"])


if __name__ == "__main__":
    raise SystemExit(main())
