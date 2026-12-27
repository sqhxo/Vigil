"""Validated settings and YAML overlays for video analysis."""

from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

TrackerName = Literal["bytetrack", "botsort", "sort", "ocsort", "cbiou", "bytetrack-rf"]
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Fraction = Annotated[float, Field(ge=0, le=1)]
Seconds = Annotated[float, Field(ge=0)]
PositiveSeconds = Annotated[float, Field(gt=0)]
NormalizedPoint = tuple[Fraction, Fraction]


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True, allow_inf_nan=False)


class ModelConfig(Settings):
    dir: Path = Path("models")
    device: str = "auto"
    detector: Name = "yolo26s"
    pose: str | None = "yolo26n-pose"
    imgsz: int = Field(default=640, gt=0)
    crowd_imgsz: int = Field(default=1280, ge=0)
    crowd_people: str = ""


class DetectionConfig(Settings):
    sample_fps: float = Field(default=5.0, gt=0)
    sample_phase: float = Field(default=0.0, ge=0, lt=1)
    pose_match_iou: float = Field(default=0.5, ge=0)
    tracker: TrackerName = "bytetrack"
    track_buffer: int = Field(default=10, ge=0)
    track_high_thresh: Fraction = 0.25
    track_low_thresh: Fraction = 0.1
    new_track_thresh: Fraction = 0.3
    match_thresh: Fraction = 0.8
    fuse_score: bool = True
    crowd_track_high_thresh: Fraction | None = None
    crowd_new_track_thresh: Fraction | None = 0.25
    crowd_part_share: Fraction = 0.0
    crowd_body_aspect: float = Field(default=0.0, ge=0)

    @property
    def uses_poses(self) -> bool:
        return self.pose_match_iou <= 1

    def at_crowd_input(self) -> Self:
        return self.model_copy(
            update={
                field: value
                for field, value in (
                    ("track_high_thresh", self.crowd_track_high_thresh),
                    ("new_track_thresh", self.crowd_new_track_thresh),
                )
                if value is not None
            }
        )


class LanguageConfig(Settings):
    caption_model: str = "qwen3.5:2b"
    verify_model: str = "qwen3.5:4b"
    verify_frames: int = Field(default=1, ge=1)
    verify_threshold: Fraction = 0.5
    tune_verify_threshold: bool = False
    gpu_layers: dict[str, int] = Field(default_factory=dict)


class PresenceConfig(Settings):
    min_samples: int = Field(default=3, ge=1)
    lost_after_s: PositiveSeconds = 1.0
    motion_threshold: Fraction = 0.15


class ZoneConfig(Settings):
    name: Name
    polygon: list[NormalizedPoint] = Field(min_length=3)
    classes: list[Name] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_polygon(self) -> Self:
        vertices = self.polygon
        edges = zip(vertices, vertices[1:] + vertices[:1], strict=True)
        if sum(x * next_y - y * next_x for (x, y), (next_x, next_y) in edges) == 0:
            raise ValueError("zone polygon must enclose an area")
        return self


class ZoneTrackingConfig(Settings):
    enter_samples: int = Field(default=2, ge=1)
    exit_samples: int = Field(default=2, ge=1)
    lost_after_s: PositiveSeconds = 1.0


class CrowdConfig(Settings):
    min_people: int = Field(default=4, ge=1)
    min_duration_s: Seconds = 3.0
    end_after_s: Seconds = 1.0
    window_s: Seconds = 0.4


class FallConfig(Settings):
    keypoint_confidence: Fraction = 0.3
    upright_max_angle: float = Field(default=25, ge=0, le=90)
    upright_max_aspect: float = Field(default=0.8, gt=0)
    lying_min_angle: float = Field(default=45, ge=0, le=90)
    lying_min_aspect: float = Field(default=0.9, gt=0)
    lying_max_height: Fraction = 0.5
    max_transition_s: PositiveSeconds = 3.0
    min_drop: Fraction = 0.1
    min_lying_s: Seconds = 0.6
    min_lying_at_end_s: Seconds = 0.4
    recover_s: Seconds = 1.0
    reference_s: PositiveSeconds = 10.0
    lost_after_s: PositiveSeconds = 2.0
    edge_margin: float = Field(default=0.0, ge=0, lt=0.5)
    edge_max_transition_s: PositiveSeconds = 2.0
    repeat_s: Seconds = 3.0
    model: str | None = None
    trajectory_fallback: bool = False
    trajectory_model: Name | None = None
    model_threshold: Fraction = 0.5
    model_min_s: Seconds = 0.3
    max_stationary_transition_s: PositiveSeconds | None = None
    stationary_shift_ratio: Fraction = 0.05
    early_ankle_lift_ratio: Annotated[float, Field(gt=0, le=1)] | None = None
    min_early_ankle_lift_s: PositiveSeconds | None = None
    bottom_crop_release_px: float = Field(default=1.0, ge=1)
    min_arm_support_s: PositiveSeconds | None = None
    arm_support_floor_ratio: Fraction = 0.15
    continue_oblique_lying: bool = False
    allow_low_wide_lying: bool = False
    allow_lying_drop: bool = False
    allow_crop_recovery: bool = False
    allow_anchored_collapse: bool = False
    allow_early_confirmation: bool = False
    allow_occluded_descent: bool = False
    allow_rapid_descent: bool = False
    allow_lateral_descent: bool = False
    allow_phase_guards: bool = False
    require_lying_evidence: bool = False
    allow_partial_descent: bool = False
    occlusion_wait_s: float = Field(default=1.8, ge=1.0, le=1.8)

    @model_validator(mode="after")
    def check_ankle_lift(self) -> Self:
        if self.min_early_ankle_lift_s is not None and self.early_ankle_lift_ratio is None:
            raise ValueError("min_early_ankle_lift_s requires early_ankle_lift_ratio")
        return self


class StitchConfig(Settings):
    max_gap_s: Seconds = 1.0
    max_distance: float = Field(default=0.75, ge=0)
    max_size_ratio: float = Field(default=2.0, ge=1)
    labels: tuple[Name, ...] = ()


class ObjectsConditionConfig(Settings):
    classes: list[Name] = Field(min_length=1)
    zone: Name | None = None
    min_count: int = Field(default=1, ge=1)


class FallConditionConfig(Settings):
    zone: Name | None = None
    verified: bool | None = None


class ConditionConfig(Settings):
    objects: ObjectsConditionConfig | None = None
    fall: FallConditionConfig | None = None

    @model_validator(mode="after")
    def check_condition(self) -> Self:
        if (self.objects is None) == (self.fall is None):
            raise ValueError("rule condition must specify exactly one of objects or fall")
        return self


class RuleConfig(Settings):
    name: Name
    match: Literal["all", "any"] = "all"
    conditions: list[ConditionConfig] = Field(min_length=1)
    min_duration_s: Seconds = 0.0
    cooldown_s: Seconds = 0.0
    grace_s: Seconds = 0.0


class Config(Settings):
    models: ModelConfig = Field(default_factory=ModelConfig)
    detection: DetectionConfig = Field(default_factory=DetectionConfig)
    language: LanguageConfig = Field(default_factory=LanguageConfig)
    presence: PresenceConfig = Field(default_factory=PresenceConfig)
    zones: list[ZoneConfig] = Field(default_factory=list)
    zone_tracking: ZoneTrackingConfig = Field(default_factory=ZoneTrackingConfig)
    crowd: CrowdConfig = Field(default_factory=CrowdConfig)
    falls: FallConfig = Field(default_factory=FallConfig)
    stitching: StitchConfig = Field(default_factory=StitchConfig)
    rules: list[RuleConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_zones_and_rules(self) -> Self:
        if self.falls.trajectory_fallback and not self.falls.trajectory_model:
            raise ValueError("trajectory_fallback requires trajectory_model")
        if self.falls.trajectory_model is not None:
            if self.falls.model or (
                not self.falls.trajectory_fallback
                and (self.falls.allow_crop_recovery or self.falls.allow_anchored_collapse)
            ):
                raise ValueError(
                    "trajectory_model requires a standalone classifier or fallback without GRU"
                )
            if (
                not self.models.pose
                or not self.detection.uses_poses
                or self.detection.sample_fps != 5
            ):
                raise ValueError("trajectory_model requires pose inference at 5 fps")
        if self.falls.allow_lateral_descent and not self.falls.allow_occluded_descent:
            raise ValueError("lateral descent requires occluded descent")
        if self.falls.allow_rapid_descent and not self.falls.allow_occluded_descent:
            raise ValueError("rapid descent requires occluded descent")
        if self.falls.allow_occluded_descent and not self.falls.allow_crop_recovery:
            raise ValueError("occluded descent requires crop recovery")
        if self.falls.allow_crop_recovery or self.falls.allow_anchored_collapse:
            if self.falls.model is not None:
                raise ValueError(
                    "anchored collapse or crop recovery requires the heuristic fall detector"
                )
            if not self.models.pose or not self.detection.uses_poses:
                raise ValueError(
                    "anchored collapse or crop recovery requires enabled pose inference"
                )
        zones = {zone.name for zone in self.zones}
        if len(zones) != len(self.zones):
            raise ValueError("zone names must be unique")
        if len({rule.name for rule in self.rules}) != len(self.rules):
            raise ValueError("rule names must be unique")
        for rule in self.rules:
            for condition in rule.conditions:
                configured = condition.objects or condition.fall
                if configured and configured.zone is not None and configured.zone not in zones:
                    raise ValueError(
                        f"rule {rule.name!r} refers to unknown zone {configured.zone!r}"
                    )
        return self


def load_config(path: Path | str | None = None) -> Config:
    """Load a single YAML overlay over the analysis defaults."""
    if path is None:
        return Config()

    config_path = Path(path)
    try:
        values = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        return Config.model_validate({} if values is None else values)
    except (ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"{config_path}: {exc}") from exc
