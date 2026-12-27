from typing import get_args

import numpy as np
import pytest

from vigil.config import DetectionConfig, TrackerName
from vigil.gateways.yolo import Detections
from vigil.services.perception import tracker

NAMES = {0: "person", 56: "chair"}


def frames(count: int = 15) -> list[Detections]:
    found = []
    for i in range(count):
        walker = (100 + 6 * i, 100, 140 + 6 * i, 260, 0.9, 0)
        rows = [walker, (300, 200, 360, 260, 0.8, 56), (500, 100, 540, 260, 0.85, 0)]
        found.append(Detections(np.array(rows, dtype=np.float32), (480, 640)))
    return found


def which(label: str, box: tuple[float, float, float, float]) -> str:
    if label == "chair":
        return "chair"
    return "standing" if box[0] >= 490 else "walker"


@pytest.mark.parametrize("name", get_args(TrackerName))
def test_tracks_keep_their_ids_and_objects_never_share_one(name: TrackerName):
    track = tracker(NAMES, DetectionConfig(tracker=name))
    ids: dict[str, set[int]] = {}
    for index, detections in enumerate(frames()):
        for found in track(detections, index * 0.2):
            ids.setdefault(which(found.label, found.box), set()).add(found.track_id)
    assert set(ids) == {"walker", "chair", "standing"}
    assert all(len(found) == 1 for found in ids.values())
    assert len(set.union(*ids.values())) == 3


def test_an_empty_frame_tracks_nothing():
    track = tracker(NAMES, DetectionConfig(tracker="ocsort"))
    assert track(Detections(np.zeros((0, 6), dtype=np.float32), (480, 640)), 0.0) == []


@pytest.mark.parametrize("name", [name for name in get_args(TrackerName) if name != "bytetrack"])
@pytest.mark.parametrize("fps", [5.0, 10.0])
def test_a_new_track_is_reported_after_the_same_time_at_any_rate(name: TrackerName, fps: float):
    track = tracker(NAMES, DetectionConfig(tracker=name, sample_fps=fps))
    standing = (500, 100, 540, 260, 0.85, 0)
    reported = []
    for i in range(round(2 * fps)):
        t = i / fps
        rows = [standing, (100, 100, 140, 260, 0.9, 0)] if t >= 1.0 else [standing]
        found = track(Detections(np.array(rows, dtype=np.float32), (480, 640)), t)
        reported += [t for d in found if which(d.label, d.box) == "walker"]
    assert reported[0] == pytest.approx(1.2)
