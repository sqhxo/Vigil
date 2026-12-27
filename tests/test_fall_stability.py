import pytest

from scripts.fall_stability import by_source, summarize


def clip(name="a", indices=(0,), truth=((1, 2), (4, 5)), fp=0):
    return dict(
        report=name,
        status="scored",
        truth_s=truth,
        video_s=6,
        fp=fp,
        analysis_s=2,
        matches=[(i, j) for j, i in enumerate(indices)],
        predictions_s=[(truth[i][0], truth[i][1], truth[i][0] + 0.5) for i in indices],
    )


def test_equal_recall_can_hide_different_matches():
    first = [clip(), clip("b", ()), clip("c", (), (), 1)]
    second = [clip("b", ()), clip("a", (1,)), clip("c", (), ())]
    scores = by_source({"a": first, "b": second}, {"a": "one", "b": "two", "c": "three"})
    combined = scores["overall"]
    assert combined["labels"] == 4
    assert combined["never_found"] == 2
    assert combined["always_found"] == 0
    assert combined["sensitive"] == [("a", 0), ("a", 1)]
    assert combined["runs"]["a"]["precision"] == 0.5
    assert combined["runs"]["a"]["negative_s"] == 6
    assert scores["sources"]["three"]["runs"]["b"]["recall"] is None
    assert scores["sources"]["one"]["runs"]["b"]["median_delay_s"] == 0.5


def test_repeated_match_is_one_label_and_missing_delay_is_not_zero():
    row = clip()
    row["predictions_s"] = [(1, 2, None)]
    result = summarize({"first": [row], "second": [row]})
    assert result["always_found"] == 1
    assert not result["sensitive"]
    assert result["runs"]["first"]["median_delay_s"] is None


@pytest.mark.parametrize(
    "other",
    [[], [clip(), clip()], [clip("b")], [clip(truth=((0, 1),))], [dict(clip(), status="missing")]],
)
def test_comparison_rejects_mismatched_labels_or_coverage(other):
    with pytest.raises(ValueError):
        summarize({"first": [clip()], "second": other})


def test_source_manifest_requires_exact_keys():
    with pytest.raises(ValueError):
        by_source({"first": [clip()]}, {"a": "one", "b": "two"})
