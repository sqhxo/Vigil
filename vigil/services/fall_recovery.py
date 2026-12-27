"""Recover a possible fall after losing the only visible person during descent."""

from collections.abc import Callable
from dataclasses import dataclass
from math import ceil, floor
from typing import Protocol

import numpy as np

from vigil.domain.falls import FallDetector
from vigil.domain.geometry import Box, iou
from vigil.domain.models import Event, EventType, Observation, TrackedObject
from vigil.domain.occlusion import OccludedDescent
from vigil.gateways.yolo import Detections, Poses

_SEARCH_S = 1.80
_EPSILON = 1e-9


class CropDetector(Protocol):
    @property
    def names(self) -> dict[int, str]: ...

    def __call__(
        self, frame: np.ndarray, imgsz: int, confidence: float, /
    ) -> Detections | Poses: ...


type PoseInference = Callable[[np.ndarray, int, float], Detections | Poses]


@dataclass
class Search:
    track_id: int
    start: float
    anchor: float
    reference_y: float
    reference_h: float
    region: tuple[int, int, int, int]
    first_match: float | None = None
    last_match: Box | None = None

    def update(
        self, frame: np.ndarray, t: float, detector: CropDetector, pose: PoseInference
    ) -> Event | None:
        left, top, right, bottom = self.region
        detections = detector(frame[top:bottom, left:right], 640, 0.65)
        assert isinstance(detections, Detections)
        poses = None
        for x1, y1, x2, y2, score, label in detections.data:
            if detector.names[int(label)] != "person":
                continue
            box = float(x1 + left), float(y1 + top), float(x2 + left), float(y2 + top)
            height = box[3] - box[1]
            if (
                box[2] - box[0] < 0.82 * height
                or box[1] - self.reference_y < 0.70 * self.reference_h
                or not 0.40 * self.reference_h <= height <= 0.75 * self.reference_h
            ):
                continue
            if poses is None:
                poses = pose(frame, 640, 0.50)
                assert isinstance(poses, Poses)
            agreement = max(
                (iou(box, tuple(candidate[:4])) for candidate in poses.boxes), default=0.0
            )
            if agreement < 0.75:
                continue
            if (
                self.first_match is None
                or self.last_match is None
                or iou(box, self.last_match) < 0.60
            ):
                self.first_match = t
            self.last_match = box
            if t - self.first_match < 0.40 - _EPSILON:
                return None
            return Event(
                EventType.FALL,
                self.start,
                t,
                label="person",
                track_ids=[self.track_id],
                verified=None,
                details={
                    "confirm_t": t,
                    "crop_first_match_t": self.first_match,
                    "crop_box_x1": box[0],
                    "crop_box_y1": box[1],
                    "crop_box_x2": box[2],
                    "crop_box_y2": box[3],
                    "crop_detector_confidence": float(score),
                    "crop_pose_iou": float(agreement),
                },
            )
        self.first_match = self.last_match = None
        return None


def start_search(
    person: TrackedObject, falls: FallDetector, t: float, shape: tuple[int, int]
) -> Search | None:
    seed = falls.recovery_seed(person.track_id, t)
    if seed is None:
        return None
    start, anchor, upright = seed
    height, width = shape
    x1, y1, x2, y2 = person.box
    h = y2 - y1
    left = max(0, floor(x1 - 0.75 * h))
    top = max(0, floor(y1 - 0.30 * h))
    right = min(width, ceil(x2 + 0.75 * h))
    bottom = min(height, ceil(y2 + h))
    if left >= right or top >= bottom:
        return None
    return Search(
        person.track_id, start, anchor, upright.top, upright.height, (left, top, right, bottom)
    )


def _same_episode(first: Event, second: Event) -> bool:
    return (
        first.track_ids == second.track_ids
        and first.t_start <= second.t_end + _EPSILON
        and second.t_start <= first.t_end + _EPSILON
    )


class CropFallRecovery:
    """Wrap one video's heuristic detector and keep crop evidence out of its tracks."""

    def __init__(self, falls: FallDetector, detector: CropDetector, pose: PoseInference) -> None:
        self._falls = falls
        self._occlusion = (
            OccludedDescent(
                allow_rapid=falls.params.allow_rapid_descent,
                allow_lateral=falls.params.allow_lateral_descent,
                guard_stationary=falls.params.allow_phase_guards,
                wait_s=falls.params.occlusion_wait_s,
            )
            if falls.params.allow_occluded_descent
            else None
        )
        self._detector = detector
        self._pose = pose
        self._previous_person: TrackedObject | None = None
        self._search: Search | None = None
        self._current: Event | None = None
        self._recovered: list[Event] = []

    def _distinct(self, events: list[Event]) -> list[Event]:
        # A later confirmation by the tracker belongs to the already alerted episode.
        return [
            event
            for event in events
            if not any(_same_episode(event, recovered) for recovered in self._recovered)
        ]

    @property
    def events(self) -> list[Event]:
        return self._distinct(self._falls.events) + self._recovered

    def update(self, observation: Observation, frame: np.ndarray) -> list[Event]:
        self._close_current()
        people = [person for person in observation.objects if person.label == "person"]
        t = observation.t
        if people:
            self._search = None
        elif self._previous_person is not None:
            shape = frame.shape[0], frame.shape[1]
            self._search = start_search(self._previous_person, self._falls, t, shape)
        self._previous_person = people[0] if len(people) == 1 else None

        opened = self._distinct(self._falls.update(observation))
        search = self._search
        event = None
        if search is not None:
            if t > search.anchor + _SEARCH_S + _EPSILON:
                self._search = None
            else:
                event = search.update(frame, t, self._detector, self._pose)
        if self._occlusion is not None:
            fallback = self._occlusion.update(
                t,
                people,
                frame.shape[:2],
                crop_pending=self._search is not None and self._search.first_match is not None,
            )
            event = event or fallback
        if event is not None:
            self._search = None
            if not any(_same_episode(event, prior) for prior in self.events):
                self._current = event
                self._recovered.append(event)
                opened.append(event)
        return opened

    def active(self) -> list[Event]:
        active = self._distinct(self._falls.active())
        if self._current is not None:
            active.append(self._current)
        return active

    def _close_current(self) -> None:
        if self._current is not None:
            self._current.closed = True
            self._current = None

    def close(self) -> list[Event]:
        self._close_current()
        self._previous_person = self._search = None
        return self._distinct(self._falls.close())
