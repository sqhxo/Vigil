import pytest

from vigil.domain.geometry import bottom_center, contains, iou, match_by_iou, scale

SQUARE = ((0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0))


def test_iou_identical_and_disjoint():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_iou_half_overlap():
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)


def test_contains():
    assert contains(SQUARE, (5, 5))
    assert not contains(SQUARE, (15, 5))
    assert not contains(SQUARE, (5, -1))


def test_contains_concave():
    l_shape = ((0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10))
    assert contains(l_shape, (2, 8))
    assert not contains(l_shape, (8, 8))


def test_bottom_center_and_scale():
    assert bottom_center((0, 0, 10, 20)) == (5, 20)
    assert scale(((0.5, 0.25),), 200, 100) == ((100, 25),)


def test_match_by_iou_is_greedy_and_one_to_one():
    a = [(0, 0, 10, 10), (20, 0, 30, 10)]
    b = [(21, 0, 31, 10), (1, 0, 11, 10), (100, 100, 110, 110)]
    assert sorted(match_by_iou(a, b, 0.5)) == [(0, 1), (1, 0)]
