import pytest

from vigil.domain.models import EventType, Observation, TrackedObject
from vigil.domain.presence import PresenceParams, PresenceTracker


def obj(track_id: int, label: str = "person", x: float = 0) -> TrackedObject:
    return TrackedObject(track_id, label, 0.8, (x, 0, x + 40, 80))


def run(tracker: PresenceTracker, frames: list[tuple[float, list[TrackedObject]]]) -> None:
    for t, objects in frames:
        tracker.update(Observation(t, objects))
    tracker.close()


def test_short_tracks_do_not_appear():
    tracker = PresenceTracker(PresenceParams())
    run(tracker, [(2.0, [obj(1)]), (2.2, [obj(1)])])
    assert tracker.events == []


def test_appearance_spans_track_lifetime_and_closes_when_lost():
    tracker = PresenceTracker(PresenceParams(lost_after_s=1.0))
    frames = [(2 + i * 0.2, [obj(1, x=i * 5)]) for i in range(10)] + [(10.0, [])]
    for t, objects in frames:
        tracker.update(Observation(t, objects))
    [event] = tracker.events
    assert event.type is EventType.APPEARANCE
    assert (event.t_start, event.t_end) == pytest.approx((2.0, 3.8))
    assert event.closed


def test_label_is_majority_vote():
    tracker = PresenceTracker(PresenceParams())
    labels = ["car", "truck", "car", "car"]
    run(tracker, [(2 + i * 0.2, [obj(1, label, x=i * 20)]) for i, label in enumerate(labels)])
    assert tracker.events[0].label == "car"


def test_static_objects_are_background_but_people_are_not():
    tracker = PresenceTracker(PresenceParams())
    frames = [(i * 0.2, [obj(1, "chair"), obj(2, "person")]) for i in range(20)]
    frames += [(5 + i * 0.2, [obj(3, "car")]) for i in range(20)]
    run(tracker, frames)
    assert [event.label for event in tracker.events] == ["person"]


def test_moving_objects_are_not_background():
    tracker = PresenceTracker(PresenceParams())
    run(tracker, [(i * 0.2, [obj(1, "car", x=i * 10)]) for i in range(20)])
    assert [event.label for event in tracker.events] == ["car"]
