from vigil.domain.models import TrackedObject
from vigil.domain.stitching import StitchParams, TrackStitcher


def person(track_id: int, x: float, size: float = 50) -> TrackedObject:
    return TrackedObject(track_id, "person", 0.9, (x, 100, x + size, 100 + 2 * size))


def ids(stitcher: TrackStitcher, t: float, *objects: TrackedObject) -> list[int]:
    return [obj.track_id for obj in stitcher.update(t, list(objects))]


def test_new_id_near_lost_track_continues_it():
    stitcher = TrackStitcher(StitchParams())
    assert ids(stitcher, 0.0, person(1, 0)) == [1]
    assert ids(stitcher, 0.2, person(1, 10)) == [1]
    assert ids(stitcher, 0.6, person(7, 40)) == [1]
    assert ids(stitcher, 0.8, person(7, 50)) == [1]


def test_far_or_late_or_other_class_is_not_stitched():
    stitcher = TrackStitcher(StitchParams())
    ids(stitcher, 0.0, person(1, 0))
    assert ids(stitcher, 0.4, person(2, 900)) == [2]
    car = TrackedObject(3, "car", 0.9, (0, 100, 50, 200))
    assert ids(stitcher, 0.6, car) == [3]
    assert ids(stitcher, 5.0, person(4, 0)) == [4]


def test_visible_track_is_not_taken_over():
    stitcher = TrackStitcher(StitchParams())
    ids(stitcher, 0.0, person(1, 0))
    assert ids(stitcher, 0.2, person(1, 0), person(2, 20)) == [1, 2]


def test_reacquired_raw_id_does_not_inherit_a_different_persons_fragment():
    stitcher = TrackStitcher(StitchParams(max_gap_s=1.0))
    assert ids(stitcher, 0.0, person(17, 0)) == [17]
    assert ids(stitcher, 1.2, person(37, 10)) == [37]
    assert ids(stitcher, 1.6, person(17, 10)) == [17]


def test_size_change_beyond_ratio_is_not_stitched():
    stitcher = TrackStitcher(StitchParams(max_size_ratio=2))
    ids(stitcher, 0.0, person(1, 0, size=20))
    assert ids(stitcher, 0.2, person(2, 0, size=100)) == [2]


def test_only_the_labels_named_are_stitched():
    stitcher = TrackStitcher(StitchParams(labels=("person",)))

    def car(track_id: int, x: float) -> TrackedObject:
        return TrackedObject(track_id, "car", 0.9, (x, 100, x + 50, 150))

    ids(stitcher, 0.0, person(1, 0), car(2, 300))
    assert ids(stitcher, 0.4, person(3, 10), car(4, 310)) == [1, 4]
