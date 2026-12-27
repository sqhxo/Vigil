"""Score fall intervals from rebuilt reports against a JSON annotation manifest."""

import argparse
import json
from collections.abc import Mapping
from math import isclose, isfinite
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, RootModel, ValidationError
from scipy.sparse import csr_array
from scipy.sparse.csgraph import maximum_bipartite_matching

from vigil.domain.models import EventType
from vigil.report import EventOut, Report

Intervals = list[tuple[float, float]]
Manifest = RootModel[dict[str, Intervals]]


class ClipTruth(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    video: Path
    duration_s: float = Field(gt=0)
    truth_s: Intervals


class Inventory(BaseModel):
    clips: dict[str, ClipTruth]


def _validate_manifest(manifest: Mapping[str, Intervals | ClipTruth]) -> None:
    if not manifest:
        raise ValueError("the manifest must name at least one report")
    for file, clip in manifest.items():
        if Path(file).name != file or not file.endswith(".json"):
            raise ValueError(f"expected a report file name, got {file!r}")
        truth = clip.truth_s if isinstance(clip, ClipTruth) else clip
        if any(not (0 <= start < end and isfinite(end)) for start, end in truth):
            raise ValueError(f"{file}: expected finite, increasing ground-truth intervals")
        if isinstance(clip, ClipTruth) and any(end > clip.duration_s for _, end in truth):
            raise ValueError(f"{file}: ground-truth interval exceeds the video duration")


def _load_report(path: Path, clip: Intervals | ClipTruth) -> Report:
    report = Report.model_validate_json(path.read_text(encoding="utf-8"))
    if report.analysis.samples == 0 or report.video.duration_s <= 0:
        raise ValueError("report has no sampled footage")
    if isinstance(clip, ClipTruth):
        if Path(report.video.path).parts[-len(clip.video.parts) :] != clip.video.parts:
            raise ValueError(f"report source differs from {clip.video}")
        if not isclose(report.video.duration_s, clip.duration_s, rel_tol=0, abs_tol=0.05):
            raise ValueError(f"report duration differs from the inventoried {clip.duration_s}s")
    return report


def _match(truth: Intervals, predictions: list[EventOut]) -> list[tuple[int, int]]:
    overlaps = np.zeros((len(truth), len(predictions)), dtype=bool)
    for i, (start, end) in enumerate(truth):
        for j, event in enumerate(predictions):
            if event.t_start == event.t_end:
                overlaps[i, j] = start <= event.t_start < end
            else:
                overlaps[i, j] = event.t_start < end and event.t_end > start
    pairs = maximum_bipartite_matching(csr_array(overlaps), perm_type="column")
    return [(i, int(j)) for i, j in enumerate(pairs) if j >= 0]


def score(
    directory: Path,
    manifest: Mapping[str, Intervals | ClipTruth],
    *,
    confirmed_only: bool = False,
) -> dict:
    _validate_manifest(manifest)
    entries: list[dict[str, Any]] = []
    matched_delays = []
    for file, clip in sorted(manifest.items()):
        truth = clip.truth_s if isinstance(clip, ClipTruth) else clip
        row: dict[str, Any] = {"report": file, "truth_s": truth}
        entries.append(row)
        try:
            report = _load_report(directory / file, clip)
        except FileNotFoundError:
            row.update(status="missing", error="no report file")
            continue
        except ValidationError as exc:
            first = exc.errors(include_url=False, include_context=False, include_input=False)[0]
            location = ".".join(map(str, first["loc"])) or "report"
            row.update(status="error", error=f"{location}: {first['msg']}")
            continue
        except (OSError, ValueError) as exc:
            row.update(status="error", error=str(exc))
            continue

        falls = report.filter_events(event_type=EventType.FALL)
        predictions = [
            event
            for event in falls
            if event.verified is True or (event.verified is None and not confirmed_only)
        ]
        pairs = _match(truth, predictions)
        for i, j in pairs:
            confirm_t = predictions[j].details.get("confirm_t")
            if confirm_t is not None:
                matched_delays.append(confirm_t - truth[i][0])
        row.update(
            status="scored",
            predictions_s=[
                [event.t_start, event.t_end, event.details.get("confirm_t")]
                for event in predictions
            ],
            matches=pairs,
            reported_falls={
                "possible": sum(event.verified is None for event in falls),
                "verified": sum(event.verified is True for event in falls),
                "rejected": sum(event.verified is False for event in falls),
            },
            video_s=report.video.duration_s,
            analysis_s=report.analysis.elapsed_s,
            tp=len(pairs),
            fp=len(predictions) - len(pairs),
            fn=len(truth) - len(pairs),
        )
    scored = [row for row in entries if row["status"] == "scored"]
    tp, fp, fn = (sum(row[key] for row in scored) for key in ("tp", "fp", "fn"))
    negatives = [row for row in scored if not row["truth_s"]]
    negative_alarms = sum(row["fp"] for row in negatives)
    negative_seconds = sum(row["video_s"] for row in negatives)
    seconds = sum(row["video_s"] for row in scored)
    elapsed = sum(row["analysis_s"] for row in scored)
    return {
        "matching": "One-to-one maximum matching by overlapping half-open intervals. "
        "A point event matches if its timestamp is within the fall annotation.",
        "prediction_policy": (
            "Report-marked verified falls"
            if confirmed_only
            else "Possible and report-marked verified falls"
        ),
        "metric_scope": "Successfully scored reports. Missing or invalid reports are excluded.",
        "coverage": {
            "expected_clips": len(entries),
            "scored_clips": len(scored),
            "expected_positive_clips": sum(bool(row["truth_s"]) for row in entries),
            "expected_negative_clips": sum(not row["truth_s"] for row in entries),
            "expected_falls": sum(len(row["truth_s"]) for row in entries),
            "missing_reports": sum(row["status"] == "missing" for row in entries),
            "invalid_reports": sum(row["status"] == "error" for row in entries),
        },
        "clips": len(scored),
        "positive_clips": len(scored) - len(negatives),
        "negative_clips": len(negatives),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "scored_falls": tp + fn,
        "predicted_falls": tp + fp,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        "negative_video_s": negative_seconds,
        "negative_false_alarms": negative_alarms,
        "negative_clips_with_alarms": sum(row["fp"] > 0 for row in negatives),
        "negative_false_alarms_per_hour": (
            3600 * negative_alarms / negative_seconds if negative_seconds else None
        ),
        "video_s": seconds,
        "analysis_s": elapsed,
        "analysis_s_per_video_s": elapsed / seconds if seconds else None,
        "confirmation_delay_definition": "Confirmation timestamp minus labeled fall onset.",
        "confirmation_delay_samples": len(matched_delays),
        "median_confirmation_delay_s": median(matched_delays) if matched_delays else None,
        "reports": entries,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, help="directory containing analysis JSON")
    parser.add_argument("manifest", type=Path, help="fall-truth JSON mapping or prepared inventory")
    parser.add_argument(
        "--confirmed-only",
        action="store_true",
        help="score only falls marked verified by the report",
    )
    args = parser.parse_args()
    try:
        data = json.loads(args.manifest.read_text(encoding="utf-8"))
        manifest = (
            Inventory.model_validate(data).clips
            if isinstance(data, dict) and "clips" in data
            else Manifest.model_validate(data).root
        )
        result = score(args.reports, manifest, confirmed_only=args.confirmed_only)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    coverage = result["coverage"]
    return int(coverage["scored_clips"] != coverage["expected_clips"])


if __name__ == "__main__":
    raise SystemExit(main())
