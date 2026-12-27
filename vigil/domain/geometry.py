"""Geometry in source-frame pixels, with boxes in left, top, right, bottom order."""

from collections.abc import Sequence
from math import isclose

type Point = tuple[float, float]
type Box = tuple[float, float, float, float]
type Polygon = tuple[Point, ...]


def bottom_center(box: Box) -> Point:
    """Return the point where a tracked object's box meets the ground."""
    left, _, right, bottom = box
    return (left + right) / 2, bottom


def scale(polygon: Sequence[Point], width: int, height: int) -> Polygon:
    """Convert normalized polygon coordinates to source-frame pixels."""
    return tuple((x * width, y * height) for x, y in polygon)


def contains(polygon: Sequence[Point], point: Point) -> bool:
    """Check a point against a simple polygon, including its boundary."""
    if len(polygon) < 3:
        return False

    x, y = point
    inside = False
    previous_x, previous_y = polygon[-1]
    for next_x, next_y in polygon:
        dx = next_x - previous_x
        dy = next_y - previous_y
        cross = (x - previous_x) * dy - (y - previous_y) * dx
        if (
            min(previous_x, next_x) <= x <= max(previous_x, next_x)
            and min(previous_y, next_y) <= y <= max(previous_y, next_y)
            and isclose(cross, 0.0, abs_tol=1e-9)
        ):
            return True
        if (previous_y > y) != (next_y > y):
            crossing_x = previous_x + (y - previous_y) * dx / dy
            if x < crossing_x:
                inside = not inside
        previous_x, previous_y = next_x, next_y
    return inside


def iou(first: Box, second: Box) -> float:
    """Return intersection over union, or zero when either box has no area."""
    left_a, top_a, right_a, bottom_a = first
    left_b, top_b, right_b, bottom_b = second
    width = min(right_a, right_b) - max(left_a, left_b)
    height = min(bottom_a, bottom_b) - max(top_a, top_b)
    if width <= 0 or height <= 0:
        return 0.0
    intersection = width * height
    area_a = (right_a - left_a) * (bottom_a - top_a)
    area_b = (right_b - left_b) * (bottom_b - top_b)
    return intersection / (area_a + area_b - intersection)


def match_by_iou(
    first: Sequence[Box], second: Sequence[Box], threshold: float
) -> list[tuple[int, int]]:
    """Greedily match overlapping boxes by descending IoU, breaking ties by index."""
    candidates = []
    for left_index, left in enumerate(first):
        for right_index, right in enumerate(second):
            overlap = iou(left, right)
            if overlap > 0 and overlap >= threshold:
                candidates.append((-overlap, left_index, right_index))

    matched_left: set[int] = set()
    matched_right: set[int] = set()
    matches = []
    for _, left_index, right_index in sorted(candidates):
        if left_index in matched_left or right_index in matched_right:
            continue
        matched_left.add(left_index)
        matched_right.add(right_index)
        matches.append((left_index, right_index))
    return matches
