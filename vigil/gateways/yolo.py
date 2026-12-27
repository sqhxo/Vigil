"""Load local YOLO checkpoints and translate predictions to absolute XYXY boxes."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from vigil.domain.geometry import Box, iou
from vigil.domain.models import TrackedObject


@dataclass(frozen=True)
class Detections:
    data: np.ndarray  # x1, y1, x2, y2, confidence, class index
    shape: tuple[int, int]


@dataclass(frozen=True)
class Poses:
    boxes: np.ndarray
    keypoints: np.ndarray


NO_POSES = Poses(np.empty((0, 6), np.float32), np.empty((0, 17, 3), np.float32))


def distinct(boxes: np.ndarray, scores: np.ndarray, threshold: float) -> np.ndarray:
    """Keep the highest-confidence representative of overlapping boxes."""
    order = np.argsort(-scores, kind="stable")
    keep = []
    areas = np.prod(np.maximum(boxes[:, 2:] - boxes[:, :2], 0), axis=1)
    while order.size:
        index = order[0]
        keep.append(index)
        order = order[1:]
        if not order.size:
            break
        low = np.maximum(boxes[index, :2], boxes[order, :2])
        high = np.minimum(boxes[index, 2:], boxes[order, 2:])
        intersection = np.prod(np.maximum(high - low, 0), axis=1)
        union = areas[index] + areas[order] - intersection
        overlaps = np.divide(
            intersection, union, out=np.zeros_like(union, dtype=float), where=union > 0
        )
        order = order[overlaps < threshold]
    return np.asarray(keep, dtype=int)


def with_people(main: Detections, crowd: Detections, person: int = 0) -> Detections:
    people = crowd.data[crowd.data[:, 5] == 0].copy()
    people[:, 5] = person
    return Detections(np.concatenate((main.data[main.data[:, 5] != person], people)), main.shape)


def _resize(image: np.ndarray, width: int, height: int) -> np.ndarray:
    try:
        import cv2
    except ImportError:
        # Keep the exported-model path usable on systems without Python OpenCV.
        h, w = image.shape[:2]
        x = np.clip((np.arange(width) + 0.5) * w / width - 0.5, 0, w - 1)
        y = np.clip((np.arange(height) + 0.5) * h / height - 0.5, 0, h - 1)
        left, top = x.astype(int), y.astype(int)
        wx, wy = (x - left)[None, :, None], (y - top)[:, None, None]
        rows = image[:, left] * (1 - wx) + image[:, np.minimum(left + 1, w - 1)] * wx
        values = rows[top] * (1 - wy) + rows[np.minimum(top + 1, h - 1)] * wy
        return np.rint(values).astype(np.uint8)
    return cv2.resize(image, (width, height))


class Yolo:
    """A local OpenVINO export on CPU or a local Ultralytics checkpoint."""

    def __init__(
        self,
        directory: Path,
        name: str,
        device: str = "cpu",
        pose: bool = False,
    ) -> None:
        self.name = name
        self.pose = pose
        self.device = device
        self._compiled = None
        self._model = None
        export = directory / f"{name}_openvino_model"
        checkpoint = directory / f"{name}.pt"
        if device.lower() == "cpu" and export.is_dir():
            self.path = export / f"{name}.xml"
            if not self.path.is_file() or not self.path.with_suffix(".bin").is_file():
                raise ValueError(f"incomplete OpenVINO export: {export}")
            metadata = yaml.safe_load((export / "metadata.yaml").read_text())
            expected_task = "pose" if pose else "detect"
            if metadata.get("task") != expected_task:
                raise ValueError(f"{export.name} is not a {expected_task} model")
            try:
                import openvino
            except ImportError:
                if not checkpoint.is_file():
                    raise RuntimeError("install OpenVINO to load the local export") from None
            else:
                self._compiled = openvino.Core().compile_model(str(self.path), "CPU")
                self.names = {int(key): name for key, name in metadata["names"].items()}
                self.version = str(metadata.get("version", "unknown"))
                self.runtime = f"openvino {getattr(openvino, '__version__', 'unknown')}"
                return
        if not checkpoint.is_file():
            raise ValueError(f"local checkpoint not found: {checkpoint}")
        try:
            import ultralytics
        except ImportError as exc:
            raise RuntimeError(
                "install OpenVINO for local exports or the cpu/cuda dependency group "
                "for Ultralytics checkpoints"
            ) from exc
        self.path = checkpoint
        self._model = ultralytics.YOLO(str(checkpoint), task="pose" if pose else "detect")
        self.names = dict(self._model.names)
        self.version = ultralytics.__version__
        self.runtime = f"ultralytics {self.version}"

    def __call__(self, frame: np.ndarray, imgsz: int, confidence: float) -> Detections | Poses:
        if self._model is not None:
            result = self._model.predict(
                frame,
                imgsz=imgsz,
                conf=confidence,
                device=self.device,
                verbose=False,
            )[0]
            rows = result.boxes.data.cpu().numpy()
            if self.pose:
                return Poses(rows, result.keypoints.data.cpu().numpy())
            return Detections(rows, frame.shape[:2])
        return self._infer_export(frame, imgsz, confidence)

    def _infer_export(self, frame: np.ndarray, imgsz: int, confidence: float) -> Detections | Poses:
        height, width = frame.shape[:2]
        size = ((imgsz + 31) // 32) * 32
        ratio = min(size / width, size / height)
        new_width, new_height = round(width * ratio), round(height * ratio)
        left, top = (size - new_width) // 2, (size - new_height) // 2
        image = np.full((size, size, 3), 114, dtype=np.uint8)
        image[top : top + new_height, left : left + new_width] = _resize(
            frame, new_width, new_height
        )
        tensor = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
        tensor /= 255.0
        assert self._compiled is not None
        predictions = np.asarray(self._compiled([tensor])[0])[0].T
        classes = predictions[:, 4 : 4 + len(self.names)]
        labels = classes.argmax(axis=1)
        scores = classes.max(axis=1)
        selected = np.flatnonzero(scores >= confidence)
        selected = selected[np.argsort(-scores[selected], kind="stable")[:3000]]
        values = predictions[selected]
        boxes = np.empty((len(values), 4), dtype=np.float32)
        boxes[:, :2] = values[:, :2] - values[:, 2:4] / 2
        boxes[:, 2:] = values[:, :2] + values[:, 2:4] / 2
        boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - left) / ratio).clip(0, width)
        boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - top) / ratio).clip(0, height)
        labels, scores = labels[selected], scores[selected]
        keep = []
        for label in np.unique(labels):
            group = np.flatnonzero(labels == label)
            keep.extend(group[distinct(boxes[group], scores[group], 0.7)])
        keep = np.asarray(keep, dtype=int)
        keep = keep[np.argsort(-scores[keep], kind="stable")[:300]]
        rows = np.column_stack((boxes[keep], scores[keep], labels[keep])).astype(np.float32)
        if self.pose:
            keypoints = values[keep, 4 + len(self.names) :].reshape(-1, 17, 3).copy()
            keypoints[..., 0] = ((keypoints[..., 0] - left) / ratio).clip(0, width)
            keypoints[..., 1] = ((keypoints[..., 1] - top) / ratio).clip(0, height)
            return Poses(rows, keypoints)
        return Detections(rows, (height, width))


@dataclass
class _Track:
    id: int
    label: int
    box: Box
    t: float
    first: float
    velocity: tuple[float, float] = (0, 0)

    def predicted(self, t: float) -> Box:
        dx, dy = self.velocity
        gap = t - self.t
        x1, y1, x2, y2 = self.box
        return x1 + dx * gap, y1 + dy * gap, x2 + dx * gap, y2 + dy * gap

    def observe(self, box: Box, t: float) -> None:
        gap = t - self.t
        if gap > 0:
            x1, y1, x2, y2 = self.box
            dx = (box[0] + box[2] - x1 - x2) / (2 * gap)
            dy = (box[1] + box[3] - y1 - y2) / (2 * gap)
            self.velocity = (0.5 * (self.velocity[0] + dx), 0.5 * (self.velocity[1] + dy))
        self.box, self.t = box, t


class Tracker:
    """Per-video, class-aware, two-stage association with short-term motion prediction."""

    def __init__(
        self,
        names: dict[int, str],
        track_buffer: int = 10,
        *,
        sample_fps: float = 5,
        track_high_thresh: float = 0.25,
        track_low_thresh: float = 0.1,
        new_track_thresh: float = 0.3,
        match_thresh: float = 0.8,
        confirm_s: float = 0.2,
        duplicate_iou: float = 0.8,
        fuse_score: bool = False,
    ) -> None:
        self.names = names
        self.sample_fps = sample_fps
        self.max_gap = track_buffer / sample_fps
        self.high = track_high_thresh
        self.low = track_low_thresh
        self.new = new_track_thresh
        self.match = match_thresh
        self.fuse_score = fuse_score
        self.confirm_s = confirm_s
        self.duplicate_iou = duplicate_iou
        self.tracks: dict[int, _Track] = {}
        self.next_id = 1
        self.frame = 0

    def _associate(
        self,
        tracks: list[_Track],
        rows: np.ndarray,
        t: float,
        weak: bool,
    ) -> list[tuple[int, int]]:
        if not tracks or not len(rows):
            return []
        from scipy.optimize import linear_sum_assignment

        limit = min(0.65, self.match) if weak else self.match
        cost = np.full((len(tracks), len(rows)), len(tracks) + len(rows) + 1.0)
        for i, track in enumerate(tracks):
            predicted = track.predicted(t)
            for j, row in enumerate(rows):
                if track.label == row[5]:
                    x1, y1, x2, y2 = row[:4]
                    box = (float(x1), float(y1), float(x2), float(y2))
                    overlap = max(iou(predicted, box), iou(track.box, box))
                    if self.fuse_score and not weak:
                        overlap *= float(row[4])
                    if overlap > 0 and 1 - overlap <= limit:
                        cost[i, j] = 1 - overlap
        left, right = linear_sum_assignment(cost)
        return [(int(i), int(j)) for i, j in zip(left, right, strict=True) if cost[i, j] <= limit]

    def __call__(self, detections: Detections, t: float | None = None) -> list[TrackedObject]:
        t = self.frame / self.sample_fps if t is None else t
        self.frame += 1
        self.tracks = {
            key: track for key, track in self.tracks.items() if t - track.t <= self.max_gap + 1e-8
        }
        rows = detections.data
        rows = rows[np.isfinite(rows).all(axis=1) & (rows[:, 4] >= self.low)]
        rows = rows[distinct(rows[:, :4], rows[:, 4], self.duplicate_iou)]
        high, low = rows[rows[:, 4] >= self.high], rows[rows[:, 4] < self.high]
        active = list(self.tracks.values())
        strong = self._associate(active, high, t, weak=False)
        used_tracks = {i for i, _ in strong}
        used_rows = {j for _, j in strong}
        unmatched = [track for i, track in enumerate(active) if i not in used_tracks]
        weak = self._associate(unmatched, low, t, weak=True)
        pairs = [(active[i], high[j]) for i, j in strong]
        pairs.extend((unmatched[i], low[j]) for i, j in weak)
        for j, row in enumerate(high):
            if j in used_rows or row[4] < self.new:
                continue
            x1, y1, x2, y2 = row[:4]
            track = _Track(
                self.next_id,
                int(row[5]),
                (float(x1), float(y1), float(x2), float(y2)),
                t,
                t - self.confirm_s if self.frame == 1 else t,
            )
            self.tracks[track.id] = track
            self.next_id += 1
            pairs.append((track, row))
        result = []
        for track, row in sorted(pairs, key=lambda pair: pair[0].id):
            x1, y1, x2, y2 = row[:4]
            track.observe((float(x1), float(y1), float(x2), float(y2)), t)
            if t - track.first >= self.confirm_s - 1e-8:
                label = self.names.get(track.label, str(track.label))
                result.append(TrackedObject(track.id, label, float(row[4]), track.box))
        return result
