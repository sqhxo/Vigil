import numpy as np

from vigil.gateways.yolo import distinct


def test_overlapping_boxes_of_any_class_keep_the_most_confident():
    boxes = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [50, 50, 60, 60]], dtype=float)
    scores = np.array([0.4, 0.9, 0.5])
    assert distinct(boxes, scores, 0.7).tolist() == [1, 2]


def test_separate_boxes_are_kept():
    boxes = np.array([[0, 0, 10, 10], [5, 0, 15, 10]], dtype=float)
    assert distinct(boxes, np.array([0.9, 0.8]), 0.7).tolist() == [0, 1]
