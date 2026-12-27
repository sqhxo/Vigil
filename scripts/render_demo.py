"""Draws a `vigil analyze` report onto its video: the tracked boxes, zones, events, alerts and
captions, a timeline of the whole video and, for evaluation clips, the annotated falls.

    uv run python scripts/render_demo.py out/demo/clip.json -o out/demo/clip.mp4
        [-c overlay.yaml] [--truth 3.2-4.8 ...] [--fall-free] [--width 1280]
"""

import argparse
import bisect
import subprocess
import textwrap
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from vigil.config import load_config
from vigil.gateways import video
from vigil.report import EventOut, Report, TrackOut

type Color = tuple[int, int, int]
type Box = tuple[float, float, float, float]

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE: Color = (255, 255, 255)
BLACK: Color = (0, 0, 0)
GRAY: Color = (150, 150, 150)
RED: Color = (40, 40, 230)
ORANGE: Color = (0, 140, 255)
YELLOW: Color = (0, 215, 255)
GREEN: Color = (60, 200, 60)
BLUE: Color = (230, 150, 40)
ZONE: Color = (200, 120, 0)
VEHICLES = {"car", "truck", "bus", "motorcycle", "bicycle", "train"}
BANNER_S = 3.0
CAPTION_S = 15.0
SUMMARY_S = 6.0


@dataclass(frozen=True, slots=True)
class Track:
    id: int
    label: str
    times: list[float]
    boxes: list[Box]

    @classmethod
    def of(cls, track: TrackOut) -> "Track":
        boxes = [(s[1], s[2], s[3], s[4]) for s in track.boxes]
        return cls(track.id, track.label, [sample[0] for sample in track.boxes], boxes)

    def at(self, t: float, step: float) -> Box | None:
        """The box at time t: the nearest sample within half a step, or one interpolated
        between samples at most three steps apart."""
        index = bisect.bisect_left(self.times, t)
        after = index if index < len(self.times) else None
        before = index - 1 if index > 0 else None
        for near in (before, after):
            if near is not None and abs(self.times[near] - t) <= step / 2:
                return self.boxes[near]
        if before is None or after is None or self.times[after] - self.times[before] > 3 * step:
            return None
        share = (t - self.times[before]) / (self.times[after] - self.times[before])
        start, end = self.boxes[before], self.boxes[after]
        x1, y1, x2, y2 = (a + (b - a) * share for a, b in zip(start, end, strict=True))
        return x1, y1, x2, y2


def color_of(label: str) -> Color:
    if label == "person":
        return GREEN
    return BLUE if label in VEHICLES else GRAY


def text(
    image: np.ndarray,
    content: str,
    origin: tuple[int, int],
    scale: float,
    color: Color = WHITE,
    background: Color | None = BLACK,
) -> int:
    """Draws a line of text with its top-left corner at `origin`; returns its height."""
    thickness = max(1, round(scale * 2))
    (width, height), base = cv2.getTextSize(content, FONT, scale, thickness)
    x, y = origin
    pad = max(2, round(4 * scale))
    if background is not None:
        corner = (x + width + 2 * pad, y + height + base + 2 * pad)
        cv2.rectangle(image, (x, y), corner, background, -1)
    cv2.putText(
        image, content, (x + pad, y + pad + height), FONT, scale, color, thickness, cv2.LINE_AA
    )
    return height + base + 2 * pad


def alarm(event: EventOut) -> float:
    """When a fall raises its alarm; the event itself lasts while the person stays down."""
    return event.details.get("confirm_t", event.t_end)


def fall_color(event: EventOut) -> Color:
    return GRAY if event.verified is False else RED


def fall_text(event: EventOut, threshold: float) -> str:
    if event.verified is None:
        return f"POSSIBLE FALL person {event.track_ids[0]} at {alarm(event):.1f} s"
    if event.verified and "probability" in event.details:
        probability = event.details["probability"]
        return f"MODEL FALL person {event.track_ids[0]} at {alarm(event):.1f} s, P {probability:.3f}"
    probability = event.details.get("vlm_probability", float("nan"))
    match event.verified:
        case True:
            check = f"VLM confirmed, P {probability:.3f} >= {threshold:g}"
        case False:
            check = f"VLM rejected, P {probability:.3f} < {threshold:g}"
    return f"FALL person {event.track_ids[0]} at {alarm(event):.1f} s, {check}"


@dataclass(frozen=True, slots=True)
class Scene:
    """What a report is drawn with besides itself."""

    zones: list[tuple[str, list[tuple[float, float]]]]
    truth: list[tuple[float, float]]
    threshold: float
    fall_free: bool


class Renderer:
    def __init__(self, report: Report, scene: Scene, width: int) -> None:
        self.report = report
        self.scene = scene
        video = report.video
        self.scale = width / video.width
        self.size = (
            round(video.width * self.scale) // 2 * 2,
            round(video.height * self.scale) // 2 * 2,
        )
        self.step = 1 / report.analysis.sample_fps
        self.tracks = [Track.of(track) for track in report.tracks]
        self.zones = [
            (name, np.array([(x * self.size[0], y * self.size[1]) for x, y in polygon], np.int32))
            for name, polygon in scene.zones
        ]
        self.falls = [e for e in report.events if e.type == "fall"]
        self.crowds = [e for e in report.events if e.type == "crowd"]
        self.visits = [e for e in report.events if e.type == "zone"]
        self.font = 0.45 * self.size[1] / 432
        self.strip = self._timeline()

    def _x(self, t: float) -> int:
        return round(t / max(self.report.video.duration_s, 1e-6) * (self.size[0] - 1))

    def _span(self, strip: np.ndarray, start: float, end: float, row: int, color: Color) -> None:
        height = strip.shape[0] // 4
        left = self._x(start)
        right = max(self._x(end), left + 2)
        cv2.rectangle(strip, (left, row * height), (right, (row + 1) * height - 2), color, -1)

    def _timeline(self) -> np.ndarray:
        """The whole video as a strip: annotated falls on top, then detected falls, crowds and
        alerts."""
        row = max(6, round(self.size[1] * 0.018))
        strip = np.full((row * 4, self.size[0], 3), 30, np.uint8)
        for start, end in self.scene.truth:
            self._span(strip, start, end, 0, GREEN)
        for event in self.falls:
            self._span(strip, event.t_start, event.t_end, 1, fall_color(event))
        for event in self.crowds:
            self._span(strip, event.t_start, event.t_end, 2, ORANGE)
        for found in self.report.alerts:
            self._span(strip, found.t_triggered, found.t_end, 3, YELLOW)
        return strip

    def frame(self, image: np.ndarray, t: float) -> np.ndarray:
        image = cv2.resize(image, self.size, interpolation=cv2.INTER_AREA)
        overlay = image.copy()
        for _, polygon in self.zones:
            cv2.fillPoly(overlay, [polygon], ZONE)
        image = cv2.addWeighted(overlay, 0.25, image, 0.75, 0)
        thickness = max(1, round(self.font * 3))
        for name, polygon in self.zones:
            cv2.polylines(image, [polygon], True, ZONE, thickness)
            inside = {
                e.track_ids[0] for e in self.visits if e.zone == name and e.t_start <= t <= e.t_end
            }
            cx, cy = polygon.mean(axis=0)
            text(image, f"{name}: {len(inside)}", (int(cx), int(cy)), self.font, WHITE, ZONE)
        falling = {e.track_ids[0]: e for e in self.falls if e.t_start <= t <= e.t_end}
        for track in self.tracks:
            box = track.at(t, self.step)
            if box is None:
                continue
            x1, y1, x2, y2 = (round(v * self.scale) for v in box)
            color = color_of(track.label)
            if track.id in falling:
                event = falling[track.id]
                color = ORANGE if t < alarm(event) else fall_color(event)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
            label = (x1, max(0, y1 - round(22 * self.font)))
            text(image, f"{track.label} {track.id}", label, self.font * 0.8, BLACK, color)
        self._banners(image, t)
        self._caption(image, t)
        strip = self.strip.copy()
        x = self._x(t)
        cv2.line(strip, (x, 0), (x, strip.shape[0] - 1), WHITE, 2)
        return np.vstack([image, strip])

    def _banners(self, image: np.ndarray, t: float) -> None:
        font = self.font
        y = text(image, f"{Path(self.report.video.path).name}  t = {t:5.1f} s", (0, 0), font)
        if any(start <= t <= end for start, end in self.scene.truth):
            y += text(image, "annotated: fall", (0, y), font, BLACK, GREEN)
        for event in self.falls:
            if alarm(event) <= t <= alarm(event) + BANNER_S:
                false = "FALSE ALARM (nobody falls in this video): " if self.scene.fall_free else ""
                banner = false + fall_text(event, self.scene.threshold)
                y += text(image, banner, (0, y), font * 1.2, WHITE, fall_color(event))
            elif event.t_start <= t < alarm(event):
                going = f"person {event.track_ids[0]} going down?"
                y += text(image, going, (0, y), font, BLACK, ORANGE)
        for event in self.crowds:
            if event.t_start <= t <= event.t_end:
                where = f" in {event.zone}" if event.zone else ""
                crowd = f"CROWD{where}: up to {event.details.get('peak', 0):.0f} people"
                y += text(image, crowd, (0, y), font, BLACK, ORANGE)
        for found in self.report.alerts:
            if found.t_triggered <= t <= max(found.t_end, found.t_triggered + BANNER_S):
                y += text(image, f"ALERT: {found.rule}", (0, y), font * 1.1, BLACK, YELLOW)

    def _caption(self, image: np.ndarray, t: float) -> None:
        shown = [c for c in self.report.captions if c.t <= t]
        if not shown:
            return
        caption = shown[-1]
        later = [c.t for c in self.report.captions if c.t > caption.t]
        if t > (later[0] if later else caption.t + CAPTION_S):
            return
        lines = textwrap.wrap(caption.text, max(30, round(self.size[0] / (self.font * 22))))[:3]
        height = round(self.font * 30)
        y = self.size[1] - height * len(lines) - 4
        for line in lines:
            text(image, line, (0, y), self.font, WHITE, BLACK)
            y += height

    def summary(self) -> np.ndarray:
        card = np.full((self.size[1] + self.strip.shape[0], self.size[0], 3), 20, np.uint8)
        report = self.report
        objects = ", ".join(f"{n} {k}" for k, n in report.stats.objects.items())
        lines = [
            f"{Path(report.video.path).name}: {report.video.duration_s:.0f} s,"
            f" analysed in {report.analysis.elapsed_s:.0f} s",
            f"objects: {objects}; at most {report.stats.max_people} people at once",
            f"falls: {len(self.falls)}, alerts: {len(report.alerts)}, crowds: {len(self.crowds)}",
            "timeline rows: annotated falls (green), detected falls (red, grey if the VLM",
            "rejected them), crowds (orange), alerts (yellow)",
        ]
        if report.summary:
            columns = max(30, round(self.size[0] / (self.font * 20)))
            lines += ["", *textwrap.wrap(report.summary, columns)]
        y = round(self.font * 40)
        for line in lines:
            y += text(card, line, (round(self.font * 30), y), self.font, WHITE, None)
        return card


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("-o", "--out", type=Path, required=True)
    parser.add_argument("-c", "--config", type=Path, help="the overlay the analysis ran with")
    parser.add_argument("--truth", nargs="*", default=[], help="annotated falls, START-END s")
    parser.add_argument("--fall-free", action="store_true", help="nobody falls in this video")
    parser.add_argument("--width", type=int, default=1280)
    args = parser.parse_args()
    report = Report.model_validate_json(args.report.read_text())
    config = load_config(args.config)
    truth = [(float(start), float(end)) for start, end in (s.split("-") for s in args.truth)]
    zones = [(zone.name, zone.polygon) for zone in config.zones]
    scene = Scene(zones, truth, config.language.verify_threshold, args.fall_free)
    renderer = Renderer(report, scene, args.width)
    source = Path(report.video.path)
    info = video.probe(source)
    fps = info.fps or report.video.fps
    size = f"{renderer.size[0]}x{renderer.size[1] + renderer.strip.shape[0]}"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    encoder = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", size, "-r", f"{fps}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
         "-crf", "23", "-pix_fmt", "yuv420p", str(args.out)],
        stdin=subprocess.PIPE,
    )  # fmt: skip
    assert encoder.stdin is not None
    count = 0
    with encoder, closing(video.frames(source, info=info)) as decoded:
        for t, image in decoded:
            encoder.stdin.write(renderer.frame(image, t).tobytes())
            count += 1
        if not count:
            raise video.VideoError(f"no decodable frames in {source.name}")
        card = renderer.summary().tobytes()
        for _ in range(round(SUMMARY_S * fps)):
            encoder.stdin.write(card)
    if encoder.returncode:
        raise subprocess.CalledProcessError(encoder.returncode, encoder.args)
    print(f"{args.out}: {count} frames")


if __name__ == "__main__":
    main()
