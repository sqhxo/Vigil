"""Summarize paired sampling runs without treating repetitions as new labels."""

from statistics import median


def summarize(grids: dict[str, list[dict]]) -> dict:
    if not grids:
        raise ValueError("No sampling runs")
    labels, matched, results = None, [], {}
    for grid, rows in grids.items():
        truth = {row["report"]: row["truth_s"] for row in rows}
        if not truth or len(truth) != len(rows) or any(row["status"] != "scored" for row in rows):
            raise ValueError("Expected distinct, fully scored reports")
        if labels is None:
            labels = truth
        elif labels != truth:
            raise ValueError("Sampling runs must use the same clips and labels")
        hits, delays = set(), []
        for row in rows:
            for index, prediction in row["matches"]:
                hits.add((row["report"], index))
                confirm = row["predictions_s"][prediction][2]
                if confirm is not None:
                    delays.append(confirm - row["truth_s"][index][0])
        matched.append(hits)
        tp = len(hits)
        fp = sum(row["fp"] for row in rows)
        count = sum(map(len, truth.values()))
        results[grid] = {
            "tp": tp,
            "fp": fp,
            "fn": count - tp,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / count if count else None,
            "median_delay_s": median(delays) if delays else None,
            "delay_samples": len(delays),
            "negative_s": sum(row["video_s"] for row in rows if not row["truth_s"]),
            "analysis_s": sum(row["analysis_s"] for row in rows),
        }
    always, ever = set.intersection(*matched), set.union(*matched)
    return {
        "clips": len(labels),
        "labels": count,
        "always_found": len(always),
        "never_found": count - len(ever),
        "sensitive": sorted(ever - always),
        "runs": results,
    }


def by_source(grids: dict, sources: dict) -> dict:
    if any({row["report"] for row in rows} != sources.keys() for rows in grids.values()):
        raise ValueError("Source manifest and reports differ")
    return {
        "overall": summarize(grids),
        "sources": {
            name: summarize(
                {
                    grid: [r for r in rows if sources[r["report"]] == name]
                    for grid, rows in grids.items()
                }
            )
            for name in sorted(set(sources.values()))
        },
    }
