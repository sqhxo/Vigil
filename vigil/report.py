"""Versioned JSON reports for analysis, historical demos, and event queries."""

from datetime import datetime
from math import isfinite
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from vigil.domain.models import Event, EventType

ReportTime = Annotated[float, Field(ge=0)]
Confidence = Annotated[float, Field(ge=0, le=1)]


class ReportModel(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)


class VideoOut(ReportModel):
    path: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    fps: float = Field(gt=0)
    frame_count: int = Field(ge=0)
    duration_s: ReportTime


class AnalysisOut(ReportModel):
    started_at: datetime
    elapsed_s: ReportTime
    device: str
    detector: str
    pose: str | None = None
    language_model: str | None = None
    fall_verifier: str | None = None
    detector_imgsz: int | None = Field(default=None, gt=0)
    sample_fps: float = Field(gt=0)
    samples: int = Field(ge=0)
    versions: dict[str, str] = Field(default_factory=dict)


class StatsOut(ReportModel):
    objects: dict[str, int] = Field(default_factory=dict)
    max_people: int = Field(default=0, ge=0)


class EventOut(ReportModel):
    id: int
    type: EventType
    t_start: ReportTime
    t_end: ReportTime
    label: str | None = None
    track_ids: list[int] = Field(default_factory=list)
    zone: str | None = None
    confidence: Confidence | None = None
    verified: bool | None = None
    details: dict[str, float] = Field(default_factory=dict)
    description: str = ""
    caption: str | None = None

    @model_validator(mode="after")
    def check_interval(self) -> Self:
        if self.t_end < self.t_start:
            raise ValueError("event end must be at or after its start")
        return self

    @classmethod
    def from_event(cls, event: Event, *, event_id: int, description: str) -> Self:
        return cls(
            id=event_id,
            type=event.type,
            t_start=event.t_start,
            t_end=event.t_end,
            label=event.label,
            track_ids=event.track_ids,
            zone=event.zone,
            confidence=event.confidence,
            verified=event.verified,
            details=event.details,
            description=description,
            caption=event.caption,
        )


class AlertOut(ReportModel):
    rule: str
    t_start: ReportTime
    t_triggered: ReportTime
    t_end: ReportTime
    track_ids: list[int] = Field(default_factory=list)
    description: str = ""

    @model_validator(mode="after")
    def check_interval(self) -> Self:
        if not self.t_start <= self.t_triggered <= self.t_end:
            raise ValueError("rule trigger must be between its start and end")
        return self


class CaptionOut(ReportModel):
    t: ReportTime
    text: str
    objects_not_detected: list[str] = Field(default_factory=list)


class TrackOut(ReportModel):
    id: int
    label: str
    # Each box stores its time, four source-pixel coordinates, and confidence.
    boxes: list[tuple[ReportTime, float, float, float, float, Confidence]]
    # Pose samples store their time followed by flattened (x, y, confidence) triples.
    keypoints: list[list[float]] | None = None


class SummarySentenceOut(ReportModel):
    text: str
    facts: list[str]


class RejectedSummarySentenceOut(SummarySentenceOut):
    problems: list[str]


class Report(ReportModel):
    schema_version: Literal[1] = 1
    video: VideoOut
    analysis: AnalysisOut
    summary: str | None = None
    summary_source: Literal["template", "llm"] | None = None
    summary_sentences: list[SummarySentenceOut] = Field(default_factory=list)
    summary_rejected: list[RejectedSummarySentenceOut] = Field(default_factory=list)
    stats: StatsOut = Field(default_factory=StatsOut)
    events: list[EventOut] = Field(default_factory=list)
    alerts: list[AlertOut] = Field(default_factory=list)
    captions: list[CaptionOut] = Field(default_factory=list)
    tracks: list[TrackOut] = Field(default_factory=list)

    def filter_events(
        self,
        *,
        event_type: EventType | None = None,
        label: str | None = None,
        zone: str | None = None,
        track_id: int | None = None,
        start: float | None = None,
        end: float | None = None,
    ) -> list[EventOut]:
        """Return matching events overlapping the inclusive interval in video seconds."""
        if any(value is not None and (not isfinite(value) or value < 0) for value in (start, end)):
            raise ValueError("filter times must be finite nonnegative video seconds")
        if start is not None and end is not None and start > end:
            raise ValueError("filter start must be at or before its end")
        return [
            event
            for event in self.events
            if (event_type is None or event.type == event_type)
            and (label is None or event.label == label)
            and (zone is None or event.zone == zone)
            and (track_id is None or track_id in event.track_ids)
            and (start is None or event.t_end >= start)
            and (end is None or event.t_start <= end)
        ]
