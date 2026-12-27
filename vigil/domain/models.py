"""Shared data exchanged by the perception and event logic."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

from vigil.domain.geometry import Box

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


class EventType(StrEnum):
    APPEARANCE = "appearance"
    ZONE = "zone"
    CROWD = "crowd"
    FALL = "fall"


@dataclass(frozen=True, slots=True)
class TrackedObject:
    track_id: int
    label: str
    confidence: float
    box: Box
    keypoints: NDArray[np.floating] | None = None


@dataclass(frozen=True, slots=True)
class Observation:
    """A sampled frame time in seconds and its optional (height, width)."""

    t: float
    objects: list[TrackedObject]
    shape: tuple[int, int] | None = None


@dataclass(slots=True)
class Event:
    """An event interval in video seconds whose end can advance until closure."""

    type: EventType
    t_start: float
    t_end: float
    label: str | None = None
    track_ids: list[int] = field(default_factory=list)
    zone: str | None = None
    confidence: float | None = None
    verified: bool | None = None
    id: int | None = None
    details: dict[str, float] = field(default_factory=dict)
    closed: bool = False
    caption: str | None = None
