"""Track detections and associate optional pose evidence."""

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace

import numpy as np

from vigil.config import Config, DetectionConfig
from vigil.domain.geometry import iou
from vigil.domain.models import Observation
from vigil.gateways.yolo import NO_POSES, Detections, Poses, Tracker


@dataclass(frozen=True)
class RawFrame:
    t: float
    detections: Detections
    poses: Poses = NO_POSES


def tracker(names: dict[int, str], config: DetectionConfig) -> Tracker:
    if config.tracker != "bytetrack":
        raise ValueError(f"tracker {config.tracker!r} is unavailable in this build")
    return Tracker(
        names,
        config.track_buffer,
        sample_fps=config.sample_fps,
        track_high_thresh=config.track_high_thresh,
        track_low_thresh=config.track_low_thresh,
        new_track_thresh=config.new_track_thresh,
        match_thresh=config.match_thresh,
        fuse_score=config.fuse_score,
    )


def whole_people(
    detections: Detections,
    person_ids: Iterable[int],
    part_share: float,
    aspect: float,
) -> Detections:
    rows = detections.data
    people = np.flatnonzero(np.isin(rows[:, 5], list(person_ids)))
    output = rows.copy()
    keep = np.ones(len(rows), dtype=bool)
    for index in people:
        x1, y1, x2, y2, _, _ = rows[index]
        width, height = x2 - x1, y2 - y1
        if width <= 0 or height <= 0:
            keep[index] = False
            continue
        for other in people:
            if other == index:
                continue
            ox1, oy1, ox2, oy2, _, _ = rows[other]
            other_area = (ox2 - ox1) * (oy2 - oy1)
            if other_area <= width * height:
                continue
            overlap_x = max(0, min(x2, ox2) - max(x1, ox1))
            overlap_y = max(0, min(y2, oy2) - max(y1, oy1))
            if overlap_x * overlap_y >= part_share * width * height:
                keep[index] = False
                break
            if y1 < oy1 < y2 and overlap_x >= part_share * width:
                output[index, 3] = min(detections.shape[0], max(y2, y1 + aspect * width))
    return Detections(output[keep], detections.shape)


def detector_input(
    probe: Iterable[tuple[float, Detections]],
    names: dict[int, str],
    config: Config,
) -> int:
    models = config.models
    if not models.crowd_imgsz:
        return models.imgsz
    people = [index for index, name in names.items() if name == "person"]
    counts = [
        int(np.count_nonzero(np.isin(rows.data[:, 5], people) & (rows.data[:, 4] >= 0.25)))
        for t, rows in probe
        if t < 2.0
    ]
    if counts and np.median(counts) >= 5:
        return models.crowd_imgsz
    return models.imgsz


class Perception:
    def __init__(self, names: dict[int, str], config: Config, crowded: bool = False) -> None:
        params = config.detection
        self.config = params.at_crowd_input() if crowded else params
        self.track = tracker(names, self.config)
        self.people = [index for index, name in names.items() if name == "person"]
        self.crowded = crowded

    def __call__(
        self,
        t: float,
        detections: Detections,
        poses: Callable[[], Poses],
    ) -> Observation:
        if self.crowded and self.config.crowd_part_share:
            detections = whole_people(
                detections,
                self.people,
                self.config.crowd_part_share,
                self.config.crowd_body_aspect,
            )
        objects = self.track(detections, t)
        if any(obj.label == "person" for obj in objects):
            pose = poses()
            candidates = sorted(
                (
                    (iou(obj.box, tuple(box[:4])), i, j)
                    for i, obj in enumerate(objects)
                    if obj.label == "person"
                    for j, box in enumerate(pose.boxes)
                ),
                reverse=True,
            )
            matched_objects = set()
            matched_poses = set()
            for overlap, i, j in candidates:
                if overlap < self.config.pose_match_iou:
                    break
                if i not in matched_objects and j not in matched_poses:
                    objects[i] = replace(objects[i], keypoints=pose.keypoints[j])
                    matched_objects.add(i)
                    matched_poses.add(j)
        return Observation(t, objects, detections.shape)


def replay(
    frames: Iterable[RawFrame],
    names: dict[int, str],
    config: Config,
    crowded: bool = False,
) -> Iterator[Observation]:
    perception = Perception(names, config, crowded)
    for frame in frames:
        yield perception(frame.t, frame.detections, lambda frame=frame: frame.poses)
