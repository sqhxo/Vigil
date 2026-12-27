from vigil.domain.models import Event, EventType
from vigil.domain.rules import FallCondition, ObjectsCondition, Rule, RuleEngine, Scene

CARS = ObjectsCondition(frozenset({"car", "truck"}), zone="parking")
TWO_PEOPLE = ObjectsCondition(frozenset({"person"}), min_count=2)


def scene(
    t: float,
    labels: dict[int, str],
    parking: set[int] | None = None,
    falls: list[Event] | None = None,
) -> Scene:
    return Scene(t, labels, {"parking": parking or set()}, falls or [])


def test_objects_in_zone_with_min_duration():
    engine = RuleEngine([Rule("car", (CARS,), min_duration_s=0.5)])
    assert engine.update(scene(0.0, {1: "car"}, {1})) == []
    assert engine.update(scene(0.2, {1: "car"}, {1})) == []
    [alert] = engine.update(scene(0.6, {1: "car"}, {1}))
    assert (alert.rule, alert.t_start, alert.t_triggered, alert.track_ids) == ("car", 0.0, 0.6, [1])


def test_object_outside_zone_does_not_match():
    engine = RuleEngine([Rule("car", (CARS,))])
    assert engine.update(scene(0.0, {1: "car"})) == []


def test_all_versus_any():
    both = RuleEngine([Rule("both", (CARS, TWO_PEOPLE), match_all=True)])
    either = RuleEngine([Rule("either", (CARS, TWO_PEOPLE), match_all=False)])
    view = scene(0.0, {1: "car", 2: "person"}, {1})
    assert both.update(view) == []
    [alert] = either.update(view)
    assert alert.track_ids == [1]
    assert len(both.update(scene(0.2, {1: "car", 2: "person", 3: "person"}, {1}))) == 1


def test_alert_holds_through_grace_and_respects_cooldown():
    engine = RuleEngine([Rule("people", (TWO_PEOPLE,), cooldown_s=5, grace_s=1)])
    two = {1: "person", 2: "person"}
    assert len(engine.update(scene(0.0, two))) == 1
    assert engine.update(scene(0.5, {})) == []
    assert engine.update(scene(1.0, two)) == []
    assert engine.update(scene(3.0, {})) == []
    assert engine.alerts[0].closed
    assert engine.update(scene(4.0, two)) == []
    assert len(engine.update(scene(7.0, two))) == 1


def test_fall_condition_with_zone():
    fall = Event(EventType.FALL, 1.0, 2.0, label="person", track_ids=[5])
    engine = RuleEngine([Rule("fall", (FallCondition("parking"),))])
    assert engine.update(scene(2.0, {5: "person"}, set(), [fall])) == []
    [alert] = engine.update(scene(2.2, {5: "person"}, {5}, [fall]))
    assert alert.track_ids == [5]
