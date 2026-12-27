"""Causal person trajectory features and a compact temporal classifier at 5 Hz."""

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from vigil.domain.geometry import iou
from vigil.domain.models import Event, EventType, Observation, TrackedObject

WINDOW = 9
GROUPS = ((0,), (5, 6), (9, 10), (11, 12), (13, 14), (15, 16))
N_FEATURES = 12 + 5 * len(GROUPS)
MAX_GAP = 0.45


@dataclass
class History:
    last: float | None = None
    box: tuple | None = None
    pose: np.ndarray | None = None
    rows: deque = field(default_factory=lambda: deque(maxlen=WINDOW))

    def push(self, t: float, obj: TrackedObject):
        if self.last is not None and (t <= self.last or t - self.last > MAX_GAP):
            self.rows.clear()
            self.box = self.pose = self.last = None
        x1, y1, x2, y2 = obj.box
        w, h = max(1.0, x2 - x1), max(1.0, y2 - y1)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        scale = max(w, h)
        old = self.box or (cx, cy, w, h)
        ox, oy, ow, oh = old
        dt = t - self.last if self.last is not None else 0.2
        norm = max(scale, ow, oh) * max(dt, 0.05)
        pts = np.zeros((len(GROUPS), 3))
        if obj.keypoints is not None and len(obj.keypoints) >= 17:
            kp = obj.keypoints
            for i, group in enumerate(GROUPS):
                good = [j for j in group if kp[j, 2] >= 0.3]
                if len(good) == 1:
                    pts[i] = kp[good[0]]
                elif good:
                    pts[i] = (kp[good[0]] + kp[good[1]]) * 0.5
        valid = pts[:, 2] > 0
        rel = (pts[:, :2] - (cx, cy)) / scale
        rel[~valid] = 0
        delta = np.zeros_like(rel)
        if self.pose is not None:
            both = valid & (self.pose[:, 2] > 0)
            delta[both] = (pts[both, :2] - self.pose[both, :2]) / norm
        shoulder, hip = pts[1], pts[3]
        torso = (shoulder[:2] - hip[:2]) / scale if valid[1] and valid[3] else (0.0, 0.0)
        row = [
            1.0,
            w / scale,
            h / scale,
            obj.confidence,
            abs(cx - ox) / norm,
            (cy - oy) / norm,
            (w - ow) / norm,
            (h - oh) / norm,
            (y1 - oy + oh / 2) / norm,
            (y2 - oy - oh / 2) / norm,
            abs(torso[0]),
            torso[1],
        ]
        for i in range(len(GROUPS)):
            row.extend((abs(rel[i, 0]), rel[i, 1], pts[i, 2], abs(delta[i, 0]), delta[i, 1]))
        self.rows.append((t, np.clip(np.asarray(row, dtype=np.float32), -3, 3)))
        self.last, self.box, self.pose = t, (cx, cy, w, h), pts
        window = np.zeros((WINDOW, N_FEATURES), dtype=np.float32)
        window[-len(self.rows) :] = [r for _, r in self.rows]
        return window


class Network:
    """Average compact two-hidden-layer networks without a torch runtime dependency."""

    def __init__(self, path: Path | str):
        with np.load(path, allow_pickle=False) as data:
            self.layers = [(data[f"w{i}"], data[f"b{i}"]) for i in range(3)]
        width = WINDOW * N_FEATURES
        members = self.layers[0][0].shape[0]
        for w, b in self.layers:
            if (
                not members
                or w.ndim != 3
                or w.shape[0] != members
                or w.shape[2] != width
                or b.shape != w.shape[:2]
                or not np.isfinite(w).all()
                or not np.isfinite(b).all()
            ):
                raise ValueError("Invalid trajectory model")
            width = w.shape[1]
        if width != 1:
            raise ValueError("Expected one trajectory score")

    def __call__(self, windows):
        x = np.asarray(windows, dtype=np.float32).reshape(1, -1, WINDOW * N_FEATURES)
        for i, (w, b) in enumerate(self.layers):
            x = x @ w.transpose(0, 2, 1) + b[:, None, :]
            if i < 2:
                x = np.maximum(x, 0.0)
        return (1 / (1 + np.exp(-np.clip(x[:, :, 0], -50, 50)))).mean(axis=0)


@dataclass
class _State:
    history: History = field(default_factory=History)
    since: float | None = None
    event: Event | None = None
    last_alert: float | None = None

    def stop(self):
        if self.event is not None:
            self.event.closed = True
        self.since = self.event = None


class TrajectoryDetector:
    """Open one possible fall per sustained burst of evidence on a single track."""

    def __init__(self, params, network):
        self.params = params
        self.network = network
        self.events = []
        self.states = {}

    def update(self, observation: Observation):
        t = observation.t
        opened = []
        people = {o.track_id: o for o in observation.objects if o.label == "person"}
        if self.params.trajectory_fallback and len(people) != 1:
            people.clear()
        for ident, state in list(self.states.items()):
            assert state.history.last is not None
            elapsed = t - state.history.last
            if ident not in people or elapsed > MAX_GAP:
                state.stop()
            if elapsed > self.params.lost_after_s:
                del self.states[ident]
        windows = []
        ids = []
        for ident, obj in people.items():
            state = self.states.setdefault(ident, _State())
            x = state.history.push(t, obj)
            if len(state.history.rows) >= 3:
                windows.append(x)
                ids.append(ident)
        if not windows:
            return opened
        scores = self.network(windows)
        for ident, raw in zip(ids, scores, strict=True):
            state = self.states[ident]
            probability = float(raw)
            if not np.isfinite(probability) or probability < self.params.model_threshold:
                state.stop()
                continue
            if state.since is None:
                state.since = t
            if state.event is not None:
                state.event.t_end = t
                state.event.confidence = max(state.event.confidence or 0, probability)
                continue
            if t - state.since + 1e-9 < self.params.model_min_s:
                continue
            if state.last_alert is not None and t - state.last_alert < self.params.repeat_s:
                continue
            if any(
                other.event is not None and iou(people[ident].box, people[j].box) >= 0.3
                for j, other in self.states.items()
                if j in people and j != ident
            ):
                continue
            # Estimate onset from the strongest recent downward box movement.
            samples = list(state.history.rows)
            start = state.since
            peak = 0.15
            for (prev, _), (now, row) in zip(samples, samples[1:], strict=False):
                if state.since - 0.8 <= prev and now <= state.since and row[5] > peak:
                    start, peak = prev, row[5]
            event = Event(
                EventType.FALL,
                start,
                t,
                label="person",
                track_ids=[ident],
                confidence=probability,
                details={"confirm_t": t, "score_start_t": state.since},
            )
            state.last_alert = t
            state.event = event
            self.events.append(event)
            opened.append(event)
        return opened

    def active(self):
        return [s.event for s in self.states.values() if s.event is not None]

    def close(self):
        for state in self.states.values():
            state.stop()
        self.states.clear()
        return []
