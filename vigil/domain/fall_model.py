"""NumPy inference for the optional pre-trained GRU fall classifier."""

from collections import deque
from dataclasses import dataclass, field
from math import log, log1p
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from vigil.domain.falls import FallDetector, FallParams
from vigil.domain.geometry import Box, iou
from vigil.domain.models import Event, EventType, Observation
from vigil.domain.trajectory import Network, TrajectoryDetector

FEATURES = (
    "aspect",
    "log height vs window max",
    "centre drop from window top",
    "box top drop from window top",
    "box bottom shift from window median",
    "centre speed",
    "height speed",
    "aspect speed",
    "confidence",
    "log gap",
)


@dataclass
class TrackFeatures:
    window_s: float = 2.0
    _recent: deque[tuple[float, float, float, float, float]] = field(default_factory=deque)

    def __call__(self, t: float, box: Box, confidence: float) -> NDArray[np.float64]:
        x1, top, x2, bottom = box
        height = max(bottom - top, 1e-6)
        center = top + height / 2
        aspect = (x2 - x1) / height
        previous = self._recent[-1] if self._recent else None
        self._recent.append((t, top, bottom, height, aspect))
        while t - self._recent[0][0] > self.window_s + 1e-9:
            self._recent.popleft()

        scale = max(row[3] for row in self._recent)
        highest_center = min(row[1] + row[3] / 2 for row in self._recent)
        highest_top = min(row[1] for row in self._recent)
        median_bottom = float(np.median([row[2] for row in self._recent]))
        gap = center_speed = height_speed = aspect_speed = 0.0
        if previous is not None and t > previous[0]:
            old_t, old_top, _, old_height, old_aspect = previous
            gap = t - old_t
            center_speed = (center - old_top - old_height / 2) / (gap * scale)
            height_speed = (height - old_height) / (gap * scale)
            aspect_speed = (aspect - old_aspect) / gap

        return np.array(
            [
                aspect,
                log(height / scale),
                (center - highest_center) / scale,
                (top - highest_top) / scale,
                (bottom - median_bottom) / scale,
                center_speed,
                height_speed,
                aspect_speed,
                confidence,
                log1p(gap),
            ]
        )


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -700.0, 700.0)))


@dataclass(frozen=True)
class GRUWeights:
    w_ih: NDArray[np.float64]
    w_hh: NDArray[np.float64]
    b_ih: NDArray[np.float64]
    b_hh: NDArray[np.float64]
    w_out: NDArray[np.float64]
    b_out: float
    mean: NDArray[np.float64]
    std: NDArray[np.float64]

    @property
    def hidden(self) -> int:
        return self.w_hh.shape[1]

    def step(
        self,
        x: NDArray[np.float64],
        h: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], float]:
        normalized = (x - self.mean) / self.std
        ir, iz, inn = np.split(self.w_ih @ normalized + self.b_ih, 3)
        hr, hz, hn = np.split(self.w_hh @ h + self.b_hh, 3)
        reset = _sigmoid(ir + hr)
        update = _sigmoid(iz + hz)
        candidate = np.tanh(inn + reset * hn)
        state = (1 - update) * candidate + update * h
        return state, float(_sigmoid(self.w_out @ state + self.b_out))


def load_weights(path: str | Path) -> GRUWeights:
    names = ("w_ih", "w_hh", "b_ih", "b_hh", "w_out", "b_out", "mean", "std")
    try:
        with np.load(path, allow_pickle=False) as archive:
            arrays = {key: np.asarray(archive[key], dtype=np.float64) for key in names}
    except (OSError, KeyError, ValueError, TypeError) as error:
        raise ValueError(f"Cannot load fall model {path}: {error}") from error

    hidden = arrays["w_out"].size
    inputs = len(FEATURES)
    expected = (
        (3 * hidden, inputs),
        (3 * hidden, hidden),
        (3 * hidden,),
        (3 * hidden,),
        (hidden,),
        (),
        (inputs,),
        (inputs,),
    )
    for key, shape in zip(names, expected, strict=True):
        if arrays[key].shape != shape or not np.isfinite(arrays[key]).all():
            raise ValueError(f"Invalid parameter {key} in fall model {path}")
    if not hidden or np.any(arrays["std"] <= 0):
        raise ValueError(f"Invalid hidden size or feature scaling in fall model {path}")
    return GRUWeights(
        arrays["w_ih"],
        arrays["w_hh"],
        arrays["b_ih"],
        arrays["b_hh"],
        arrays["w_out"],
        float(arrays["b_out"]),
        arrays["mean"],
        arrays["std"],
    )


@dataclass
class _Track:
    last_seen: float
    box: Box
    hidden: NDArray[np.float64]
    features: TrackFeatures = field(default_factory=TrackFeatures)
    above_since: float | None = None
    attempted: bool = False
    event: Event | None = None

    def reset_episode(self) -> None:
        if self.event is not None:
            self.event.closed = True
        self.event = None
        self.above_since = None
        self.attempted = False


class ModelFallDetector:
    def __init__(self, params: FallParams, weights: GRUWeights):
        self.params = params
        self.weights = weights
        self.events: list[Event] = []
        self._tracks: dict[int, _Track] = {}

    def update(self, observation: Observation) -> list[Event]:
        params = self.params
        t = observation.t
        opened = []
        for track_id, track in list(self._tracks.items()):
            if t - track.last_seen > params.lost_after_s + 1e-9:
                track.reset_episode()
                del self._tracks[track_id]

        for obj in observation.objects:
            if obj.label != "person":
                continue
            track = self._tracks.get(obj.track_id)
            if track is None:
                track = self._tracks[obj.track_id] = _Track(
                    t, obj.box, np.zeros(self.weights.hidden)
                )
            track.last_seen = t
            track.box = obj.box
            row = track.features(t, obj.box, obj.confidence)
            track.hidden, probability = self.weights.step(row, track.hidden)

            if probability < params.model_threshold:
                track.reset_episode()
                continue
            if track.above_since is None:
                track.above_since = t
            if not track.attempted and t - track.above_since + 1e-9 >= params.model_min_s:
                track.attempted = True
                duplicate = any(
                    other is not track
                    and other.event is not None
                    and iou(obj.box, other.box) >= 0.3
                    for other in self._tracks.values()
                )
                if not duplicate:
                    track.event = Event(
                        EventType.FALL,
                        track.above_since,
                        t,
                        label="person",
                        track_ids=[obj.track_id],
                        confidence=probability,
                        verified=True,
                        details={"confirm_t": t, "probability": probability},
                    )
                    self.events.append(track.event)
                    opened.append(track.event)
            if track.event is not None:
                track.event.t_end = t
                peak = max(track.event.details["probability"], probability)
                track.event.confidence = peak
                track.event.details["probability"] = peak
        return opened

    def active(self) -> list[Event]:
        return [track.event for track in self._tracks.values() if track.event is not None]

    def close(self) -> list[Event]:
        for track in self._tracks.values():
            track.reset_episode()
        self._tracks.clear()
        return []


def fall_detector(params: FallParams) -> FallDetector | ModelFallDetector | TrajectoryDetector:
    if params.trajectory_model and not params.trajectory_fallback:
        return TrajectoryDetector(params, Network(params.trajectory_model))
    if params.model:
        return ModelFallDetector(params, load_weights(params.model))
    return FallDetector(params)
