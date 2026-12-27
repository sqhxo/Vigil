"""Compose video inference and deterministic event reporting."""

from collections import Counter
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime
from itertools import chain
from pathlib import Path
from time import perf_counter

import numpy as np

from vigil.config import Config
from vigil.domain.crowd import CrowdDetector, CrowdParams
from vigil.domain.fall_model import fall_detector
from vigil.domain.falls import FallParams
from vigil.domain.presence import PresenceParams, PresenceTracker
from vigil.domain.rules import FallCondition, ObjectsCondition, Rule, RuleEngine, Scene
from vigil.domain.stitching import StitchParams, TrackStitcher
from vigil.domain.trajectory import Network, TrajectoryDetector
from vigil.domain.zones import Zone, ZoneParams, ZoneTracker
from vigil.gateways import video
from vigil.gateways.yolo import NO_POSES, Detections, Poses, Yolo, with_people
from vigil.report import AlertOut, AnalysisOut, EventOut, Report, StatsOut, TrackOut, VideoOut
from vigil.services.fall_recovery import CropFallRecovery
from vigil.services.perception import Perception, detector_input
from vigil.services.summary import describe, facts, template


class Analyzer:
    """Share immutable detector weights while giving each video fresh tracking and events."""

    def __init__(self, config: Config) -> None:
        self.config = config
        models = config.models
        self.device = "cpu" if models.device == "auto" else models.device
        self.detector = Yolo(models.dir, models.detector, self.device)
        self.pose = None
        if models.pose and config.detection.uses_poses:
            self.pose = Yolo(models.dir, models.pose, self.device, pose=True)
        self.crowd_detector = None
        if models.crowd_people:
            self.crowd_detector = Yolo(models.dir, models.crowd_people, self.device)

    def _objects(self, frame: np.ndarray, imgsz: int) -> Detections:
        confidence = self.config.detection.track_low_thresh
        result = self.detector(frame, imgsz, confidence)
        assert isinstance(result, Detections)
        return result

    def _poses(self, frame: np.ndarray) -> Poses:
        if self.pose is None:
            return NO_POSES
        result = self.pose(frame, self.config.models.imgsz, self.config.detection.track_low_thresh)
        assert isinstance(result, Poses)
        return result

    def _frames(
        self,
        decoded: Iterator[tuple[float, np.ndarray]],
    ) -> tuple[int, Iterator[tuple[float, np.ndarray, Detections]]]:
        models = self.config.models
        if models.crowd_imgsz <= models.imgsz:
            return models.imgsz, (
                (t, frame, self._objects(frame, models.imgsz)) for t, frame in decoded
            )
        early = []
        for t, frame in decoded:
            early.append((t, frame, self._objects(frame, models.imgsz)))
            if t >= 2.0:
                break
        imgsz = detector_input(
            ((t, rows) for t, _, rows in early), self.detector.names, self.config
        )
        if imgsz != models.imgsz:
            frames = chain(((t, frame) for t, frame, _ in early), decoded)
            return imgsz, ((t, frame, self._objects(frame, imgsz)) for t, frame in frames)
        return imgsz, chain(
            early, ((t, frame, self._objects(frame, imgsz)) for t, frame in decoded)
        )

    def analyze(self, path: Path) -> Report:
        started, clock = datetime.now(UTC), perf_counter()
        config = self.config
        info = video.probe(path)
        zones = [
            Zone(z.name, z.polygon, frozenset(z.classes), normalized=True) for z in config.zones
        ]
        visits = ZoneTracker(zones, ZoneParams(**config.zone_tracking.model_dump()))
        presence = PresenceTracker(PresenceParams(**config.presence.model_dump()))
        crowd = CrowdDetector(
            CrowdParams(**config.crowd.model_dump()), [None, *(z.name for z in zones)]
        )
        params = FallParams(**config.falls.model_dump())
        falls = fall_detector(params)
        if config.falls.allow_crop_recovery:
            falls = CropFallRecovery(falls, self.detector, self.pose)
        rules = RuleEngine(
            [
                Rule(
                    rule.name,
                    tuple(
                        ObjectsCondition(
                            frozenset(item.objects.classes),
                            item.objects.zone,
                            item.objects.min_count,
                        )
                        if item.objects
                        else FallCondition(item.fall.zone, item.fall.verified)
                        for item in rule.conditions
                        if item.objects or item.fall
                    ),
                    rule.match == "all",
                    rule.min_duration_s,
                    rule.cooldown_s,
                    rule.grace_s,
                )
                for rule in config.rules
            ]
        )
        # Select a complete event/rule stream at EOF, including late crop confirmations.
        fallback = None
        if params.trajectory_fallback and params.trajectory_model:
            fallback = TrajectoryDetector(params, Network(params.trajectory_model))
            fallback_rules = RuleEngine(rules.rules)
        stitch = TrackStitcher(StitchParams(**config.stitching.model_dump()))
        tracks: dict[int, TrackOut] = {}
        max_people = 0
        count, last = 0, 0.0
        decoded = video.sample(
            path, config.detection.sample_fps, config.detection.sample_phase, info=info
        )
        labels: dict[int, str] = {}
        members: dict[str, set[int]] = {}
        try:
            imgsz, frames = self._frames(decoded)
            perception = Perception(self.detector.names, config, imgsz > config.models.imgsz)
            person_class = next(
                (i for i, label in self.detector.names.items() if label == "person"), None
            )
            for t, frame, detected in frames:
                if self.crowd_detector is not None and person_class is not None:
                    people = self.crowd_detector(frame, imgsz, config.detection.track_low_thresh)
                    assert isinstance(people, Detections)
                    detected = with_people(detected, people, person_class)
                count += 1
                last = t
                observation = perception(t, detected, lambda frame=frame: self._poses(frame))
                observation = replace(observation, objects=stitch.update(t, observation.objects))
                for obj in observation.objects:
                    track = tracks.get(obj.track_id)
                    if track is None:
                        track = tracks[obj.track_id] = TrackOut(
                            id=obj.track_id, label=obj.label, boxes=[]
                        )
                    track.boxes.append((t, *obj.box, obj.confidence))
                    if obj.keypoints is not None:
                        if track.keypoints is None:
                            track.keypoints = []
                        track.keypoints.append([t, *map(float, obj.keypoints.ravel())])

                labels = {obj.track_id: obj.label for obj in observation.objects}
                people_ids = {key for key, label in labels.items() if label == "person"}
                max_people = max(max_people, len(people_ids))
                presence.update(observation)
                visits.update(observation)
                members = {z.name: visits.members(z.name) for z in zones}
                counts = {name: ids & people_ids for name, ids in members.items()}
                crowd.update(t, {None: people_ids, **counts})
                if isinstance(falls, CropFallRecovery):
                    falls.update(observation, frame)
                else:
                    falls.update(observation)
                rules.update(Scene(t, labels, members, falls.active()))
                if fallback is not None:
                    fallback.update(observation)
                    fallback_rules.update(Scene(t, labels, members, fallback.active()))
        finally:
            decoded.close()
        if count == 0:
            raise video.VideoError(f"no sampled frames in {path.name}")
        active_falls = falls.active()
        late_falls = falls.close()
        if late_falls:
            rules.update(Scene(last, labels, members, active_falls + late_falls))
        if fallback is not None:
            fallback.close()
            if not falls.events:
                falls, rules = fallback, fallback_rules
        rules.close()
        presence.close()
        visits.close()
        crowd.close()
        events = sorted(
            presence.events + visits.events + crowd.events + falls.events,
            key=lambda event: (event.t_start, event.type, event.zone or "", event.track_ids),
        )
        alerts = sorted(rules.alerts, key=lambda alert: (alert.t_triggered, alert.rule))
        duration = max(last, info.duration_s)
        object_counts = Counter(track.label for track in tracks.values())
        versions = {
            "detector_export": self.detector.version,
            "detector_runtime": self.detector.runtime,
        }
        if self.pose is not None:
            versions["pose_runtime"] = self.pose.runtime
        return Report(
            video=VideoOut(
                path=str(path.resolve()),
                width=info.width,
                height=info.height,
                fps=info.fps,
                frame_count=info.frame_count,
                duration_s=duration,
            ),
            analysis=AnalysisOut(
                started_at=started,
                elapsed_s=perf_counter() - clock,
                device=self.device,
                detector=self.detector.name,
                pose=self.pose.name if self.pose else None,
                detector_imgsz=imgsz,
                sample_fps=config.detection.sample_fps,
                samples=count,
                versions=versions,
            ),
            stats=StatsOut(objects=dict(sorted(object_counts.items())), max_people=max_people),
            events=[
                EventOut.from_event(event, event_id=i, description=describe(event))
                for i, event in enumerate(events, 1)
            ],
            alerts=[
                AlertOut(
                    rule=alert.rule,
                    t_start=alert.t_start,
                    t_triggered=alert.t_triggered,
                    t_end=alert.t_end,
                    track_ids=alert.track_ids,
                    description=f"Rule '{alert.rule}' matched at {alert.t_triggered:.2f} s.",
                )
                for alert in alerts
            ],
            tracks=list(tracks.values()),
            summary=template(facts(duration, events, object_counts["person"]), events, duration),
            summary_source="template",
        )
