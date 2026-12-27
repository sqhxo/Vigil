import pytest

from vigil.domain.models import EventType, Observation, TrackedObject
from vigil.domain.zones import Zone, ZoneParams, ZoneTracker

ZONE = Zone("door", ((0, 0), (100, 0), (100, 100), (0, 100)))


def at(track_id: int, x: float, label: str = "person") -> TrackedObject:
    return TrackedObject(track_id, label, 0.9, (x - 5, 40, x + 5, 60))


def feed(tracker: ZoneTracker, xs: list[float | None], label: str = "person") -> None:
    for i, x in enumerate(xs):
        objects = [] if x is None else [at(1, x, label)]
        tracker.update(Observation(i * 0.2, objects))


def test_enter_after_enough_samples_and_leave_after_exit_samples():
    tracker = ZoneTracker([ZONE], ZoneParams(enter_samples=2, exit_samples=2))
    feed(tracker, [150, 50, 50, 50, 150, 150, 150])
    [event] = tracker.events
    assert event.type is EventType.ZONE and event.zone == "door"
    assert (event.t_start, event.t_end) == pytest.approx((0.2, 0.6))
    assert event.closed
    assert tracker.members("door") == set()


def test_single_sample_inside_is_ignored():
    tracker = ZoneTracker([ZONE], ZoneParams(enter_samples=2))
    feed(tracker, [150, 50, 150, 150])
    assert tracker.events == []


def test_brief_exit_does_not_split_the_visit():
    tracker = ZoneTracker([ZONE], ZoneParams(enter_samples=2, exit_samples=3))
    feed(tracker, [50, 50, 150, 50, 50])
    assert len(tracker.events) == 1
    assert tracker.members("door") == {1}


def test_lost_track_leaves_the_zone():
    tracker = ZoneTracker([ZONE], ZoneParams(lost_after_s=0.5))
    feed(tracker, [50, 50, 50, None, None, None, None])
    assert tracker.events[0].closed
    assert tracker.members("door") == set()


def test_zone_label_filter():
    tracker = ZoneTracker([Zone("door", ZONE.polygon, frozenset({"car"}))], ZoneParams())
    feed(tracker, [50, 50, 50])
    assert tracker.events == []
