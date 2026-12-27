import numpy as np

from vigil.config import Config
from vigil.gateways.yolo import NO_POSES, Detections, Poses, Tracker, with_people
from vigil.services.perception import (
    Perception,
    RawFrame,
    detector_input,
    replay,
    whole_people,
)

NAMES = {0: "person", 16: "dog", 56: "chair"}
SHAPE = (480, 640)
CHAIR = (300, 150, 380, 260, 0.8, 56)


def detections(*rows: tuple[float, ...]) -> Detections:
    return Detections(np.array(rows, dtype=np.float32).reshape(-1, 6), SHAPE)


def test_people_do_not_take_over_tracks_of_objects():
    tracker = Tracker(NAMES, track_buffer=10)
    chair = person = None
    for i in range(3):
        found = tracker(detections((100 + i, 100, 140 + i, 220, 0.9, 0), CHAIR))
        ids = {d.label: d.track_id for d in found}
        assert person in (None, ids["person"]) and chair in (None, ids["chair"])
        person, chair = ids["person"], ids["chair"]
    later = [tracker(detections((300, 150, 380, 260, 0.9, 0))) for _ in range(3)]
    assert all(d.track_id != chair for found in later for d in found)


def test_overlapping_duplicates_of_another_class_are_dropped():
    found = Tracker(NAMES, 10)(detections((10, 10, 50, 90, 0.9, 0), (11, 10, 51, 90, 0.5, 16)))
    assert [d.label for d in found] == ["person"]


def test_poses_are_requested_only_for_people_and_matched_by_overlap():
    calls = []
    keypoints = np.full((1, 17, 3), 0.5, np.float32)

    def poses() -> Poses:
        calls.append(1)
        return Poses(np.array([[101, 99, 141, 221, 0.8, 0]], np.float32), keypoints)

    config = Config()
    config.detection.sample_fps = 5.0
    config.detection.pose_match_iou = 0.5
    perception = Perception(NAMES, config)
    chair = perception(0.0, detections(CHAIR), poses)
    assert calls == [] and chair.objects[0].keypoints is None
    person_box = (100, 100, 140, 220, 0.9, 0)
    unconfirmed = perception(0.2, detections(person_box), poses)
    assert calls == [] and unconfirmed.objects == []
    seen = perception(0.4, detections(person_box), poses)
    [person] = [obj for obj in seen.objects if obj.label == "person"]
    assert calls == [1] and person.keypoints is not None
    assert np.array_equal(person.keypoints, keypoints[0])


def test_replay_is_deterministic():
    frames = [
        RawFrame(i * 0.2, detections((100 + 3 * i, 100, 140 + 3 * i, 220, 0.9, 0)), NO_POSES)
        for i in range(10)
    ]

    def run() -> list[tuple]:
        return [
            (o.t, obj.track_id, obj.box)
            for o in replay(frames, NAMES, Config())
            for obj in o.objects
        ]

    assert run() == run() and len(run()) == 10


def test_videos_at_the_crowd_input_take_the_crowd_thresholds():
    config = Config()
    plain = config.detection.model_copy(
        update={"crowd_track_high_thresh": None, "crowd_new_track_thresh": None}
    )
    assert plain.at_crowd_input() == plain
    config.detection.crowd_new_track_thresh = 0.5
    frames = [
        RawFrame(0.1 * i, detections((100, 100, 140, 220, 0.4, 0)), NO_POSES) for i in range(10)
    ]

    def reported(crowded: bool) -> int:
        return sum(len(o.objects) for o in replay(frames, NAMES, config, crowded))

    assert reported(False) > 0 and reported(True) == 0


def test_people_from_a_crowd_detector_replace_the_detector_people():
    main = detections((0, 0, 10, 20, 0.9, 0), CHAIR)
    crowd = detections((1, 1, 11, 22, 0.8, 0), (30, 0, 40, 20, 0.7, 0))
    merged = with_people(main, crowd, 0)
    assert merged.data[:, 5].tolist() == [56, 0, 0]
    assert np.array_equal(merged.data[1:], crowd.data)
    assert merged.shape == main.shape


def test_crowds_drop_parts_of_people_and_extend_people_hidden_below():
    behind = (100, 100, 130, 160, 0.8, 0)
    front = (90, 140, 150, 300, 0.9, 0)
    part = (95, 150, 145, 220, 0.6, 0)
    lying = (300, 200, 400, 240, 0.7, 0)
    found = whole_people(detections(behind, front, part, lying, CHAIR), [0], 0.9, 2.5)
    rows = [tuple(round(float(v), 1) for v in row) for row in found.data]
    assert rows == [
        (100.0, 100.0, 130.0, 175.0, 0.8, 0.0),
        (90.0, 140.0, 150.0, 300.0, 0.9, 0.0),
        (300.0, 200.0, 400.0, 240.0, 0.7, 0.0),
        tuple(float(v) for v in CHAIR),
    ]
    assert np.array_equal(whole_people(detections(behind), [0], 0.9, 2.5).data[0, :4], behind[:4])


def test_only_videos_at_the_crowd_input_make_people_whole():
    config = Config()
    config.detection.crowd_part_share = 0.9
    rows = detections((100, 100, 160, 300, 0.9, 0), (110, 120, 150, 200, 0.9, 0))
    for crowded, people in ((False, 2), (True, 1)):
        perception = Perception(NAMES, config, crowded)
        seen = [perception(0.1 * i, rows, lambda: NO_POSES) for i in range(5)][-1]
        assert len(seen.objects) == people


def probe(people: int, confidence: float = 0.9, label: int = 0, start: float = 0.0):
    rows = [(50 * i, 100, 50 * i + 30, 160, confidence, label) for i in range(people)]
    return [(start + 0.2 * i, detections(*rows)) for i in range(15)]


def test_videos_that_start_crowded_get_the_larger_input():
    config = Config()
    assert detector_input(probe(5), NAMES, config) == config.models.crowd_imgsz
    assert detector_input(probe(4), NAMES, config) == 640
    assert detector_input(probe(9, confidence=0.2), NAMES, config) == 640
    assert detector_input(probe(9, label=56), NAMES, config) == 640
    assert detector_input(probe(9, start=2.0), NAMES, config) == 640
    assert detector_input([], NAMES, config) == 640
    passing_by = probe(9)[:4] + probe(0)[4:]
    assert detector_input(passing_by, NAMES, config) == 640
    fixed = config.model_copy(deep=True)
    fixed.models.crowd_imgsz = 0
    assert detector_input(probe(9), NAMES, fixed) == 640
