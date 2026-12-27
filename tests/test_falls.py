from dataclasses import replace

import numpy as np

from vigil.domain.falls import FallDetector, FallParams, Posture, features, posture
from vigil.domain.geometry import Box
from vigil.domain.models import Observation, TrackedObject


def body(box: Box, shoulders: tuple[float, float] | None, hips: tuple[float, float] | None):
    keypoints = None
    if shoulders and hips:
        keypoints = np.zeros((17, 3))
        keypoints[[5, 6]] = (*shoulders, 0.9)
        keypoints[[11, 12]] = (*hips, 0.9)
    return box, keypoints


STANDING = body((100, 100, 140, 260), (120, 140), (120, 190))
SITTING = body((100, 160, 150, 260), (125, 185), (125, 230))
LEANING = body((100, 150, 170, 260), (150, 200), (120, 230))
LYING = body((60, 220, 220, 260), (90, 240), (140, 245))
STANDING_BOX = body((100, 100, 140, 260), None, None)
LYING_BOX = body((60, 220, 220, 260), None, None)


def run(sequence: list[tuple[float, tuple]], params: FallParams | None = None) -> FallDetector:
    detector = FallDetector(params or FallParams())
    t = 0.0
    for duration, (box, keypoints) in sequence:
        end = t + duration
        while t < end - 1e-9:
            detector.update(Observation(t, [TrackedObject(1, "person", 0.9, box, keypoints)]))
            t = round(t + 0.2, 6)
    return detector


def test_postures():
    params = FallParams()
    assert posture(features(*STANDING, 0.3), 160, params) is Posture.UPRIGHT
    assert posture(features(*SITTING, 0.3), 160, params) is Posture.UPRIGHT
    assert posture(features(*LEANING, 0.3), 160, params) is Posture.UNCERTAIN
    assert posture(features(*LYING, 0.3), 160, params) is Posture.LYING
    assert posture(features(*LYING_BOX, 0.3), 160, params) is Posture.LYING


def test_fast_fall_is_detected_with_onset_at_last_upright_sample():
    detector = run([(2.2, STANDING), (2.0, LYING)])
    [event] = detector.events
    assert event.t_start == 2.0
    assert event.details["drop"] > 0.4
    assert detector.active() == [event]


def test_slow_lying_down_is_not_a_fall():
    slow = FallParams().max_transition_s + 0.4
    detector = run([(2.2, STANDING), (slow, LEANING), (2.0, LYING)])
    assert detector.events == []


def test_optional_stationary_limit_keeps_fast_or_lateral_falls():
    params = FallParams(max_stationary_transition_s=1.2)
    centered = body((40, 220, 200, 260), (70, 240), (120, 245))
    slow = [(2.2, STANDING), (1.4, LEANING)]
    assert len(run([*slow, (2.0, centered)]).events) == 1
    assert run([*slow, (2.0, centered)], params).events == []
    assert len(run([(2.2, STANDING), (2.0, centered)], params).events) == 1
    assert len(run([*slow, (2.0, LYING)], params).events) == 1


def test_optional_ankle_lift_filter_requires_reliable_landmarks_and_feet_rising_first():
    params = FallParams(early_ankle_lift_ratio=0.15)
    standing_box, standing_pose = body((100, 100, 140, 260), (120, 140), (120, 190))
    standing_pose[[15, 16]] = (120, 250, 0.9)
    bed_box, bed_pose = body((80, 130, 240, 230), (90, 155), (146, 164))
    bed_pose[[15, 16]] = (190, 220, 0.9)
    before = [(2.2, (standing_box, standing_pose))]
    assert len(run([*before, (2.0, (bed_box, bed_pose))]).events) == 1
    assert run([*before, (2.0, (bed_box, bed_pose))], params).events == []

    missing_ankle = bed_pose.copy()
    missing_ankle[15, 2] = 0.1
    assert len(run([*before, (2.0, (bed_box, missing_ankle))], params).events) == 1

    together = bed_pose.copy()
    together[[5, 6], 1] = 162
    assert len(run([*before, (2.0, (bed_box, together))], params).events) == 1


def test_sitting_down_is_not_a_fall():
    detector = run([(2.2, STANDING), (3.0, SITTING)])
    assert detector.events == []


def test_sustained_early_ankle_lift_survives_a_missing_sample():
    standing_box, standing_pose = body((100, 100, 140, 260), (120, 140), (120, 190))
    standing_pose[[15, 16]] = (120, 250, 0.9)
    stepping_box, stepping_pose = body((100, 120, 168, 240), (147, 155), (120, 186))
    stepping_pose[[15, 16]] = (125, 214, 0.9)
    lying_box, lying_pose = body((65, 210, 220, 260), (90, 230), (145, 245))
    lying_pose[[15, 16]] = (195, 220, 0.9)

    def alarm_count(steps: int, duration: float | None) -> int:
        detector = FallDetector(
            FallParams(early_ankle_lift_ratio=0.15, min_early_ankle_lift_s=duration)
        )
        sequence = [
            (standing_box, standing_pose),
            *[(stepping_box, stepping_pose)] * steps,
            None,
            *[(lying_box, lying_pose)] * 5,
        ]
        for i, sample in enumerate(sequence):
            objects = [] if sample is None else [TrackedObject(1, "person", 0.9, *sample)]
            detector.update(Observation(i * 0.2, objects))
        return len(detector.events)

    assert alarm_count(2, None) == 1
    assert alarm_count(2, 0.15) == 0
    assert alarm_count(1, 0.15) == 1


def test_optional_arm_support_requires_sustained_visible_evidence_at_confirmation():
    box, pose = body((60, 165, 220, 260), (90, 190), (140, 200))
    pose[9] = (85, 255, 0.9)
    supported = (box, pose)
    uncertain = pose.copy()
    uncertain[9, 2] = 0.2
    before = [(2.2, STANDING)]
    params = FallParams(min_arm_support_s=0.35)

    assert len(run([*before, (1.0, supported)]).events) == 1
    assert run([*before, (1.0, supported)], params).events == []
    assert len(run([*before, (1.0, (box, uncertain))], params).events) == 1
    interrupted = [*before, (0.4, supported), (0.2, (box, uncertain)), (0.4, supported)]
    assert len(run(interrupted, params).events) == 1


def test_oblique_lying_continues_only_after_a_supported_lying_sample():
    oblique = body((65, 175, 140, 260), (82, 199), (115, 224))
    params = FallParams(continue_oblique_lying=True)
    before = [(2.2, STANDING)]

    assert run([*before, (1.0, oblique)], params).events == []
    assert run([*before, (0.2, LYING), (1.0, oblique)]).events == []
    assert len(run([*before, (0.2, LYING), (1.0, oblique)], params).events) == 1


def test_low_wide_lying_requires_a_lateral_shift_and_a_large_descent():
    params = FallParams(allow_low_wide_lying=True)
    collapsed = body((110, 200, 220, 260), (155, 214), (175, 244))
    seated = body((70, 200, 180, 260), (115, 214), (135, 244))
    higher = body((110, 180, 220, 240), (155, 194), (175, 224))
    before = [(2.2, STANDING)]

    assert run([*before, (1.0, collapsed)]).events == []
    assert len(run([*before, (1.0, collapsed)], params).events) == 1
    assert run([*before, (1.0, seated)], params).events == []
    assert run([*before, (1.0, higher)], params).events == []


def test_additional_lying_evidence_requires_a_visible_confirmation_sample():
    params = FallParams(allow_low_wide_lying=True)
    collapsed = body((110, 200, 220, 260), (155, 214), (175, 244))
    detector = run([(2.2, STANDING), (0.2, collapsed)], params)

    for t in (2.4, 2.6, 2.8, 3.0):
        assert detector.update(Observation(t, [])) == []
    assert detector.close() == []


def test_lying_drop_requires_whole_box_descent_from_visible_resting_pose():
    resting = body((60, 170, 220, 220), (90, 190), (140, 195))
    lower = body((60, 220, 220, 270), None, None)
    stretched = body((60, 170, 220, 275), None, None)
    before = [(1.2, resting)]
    params = FallParams(allow_lying_drop=True)

    assert framed([*before, (1.0, lower)], FallParams()).events == []
    assert framed([*before, (1.0, stretched)], params).events == []
    [event] = framed([*before, (1.0, lower)], params).events
    assert event.t_start == 1.0
    assert event.details["confirm_t"] == 1.8


def test_short_dip_is_not_a_fall():
    detector = run([(2.2, STANDING), (0.6, LYING), (2.0, STANDING)])
    assert detector.events == []


def test_getting_up_closes_the_fall():
    detector = run([(2.2, STANDING), (2.0, LYING), (2.0, STANDING)])
    [event] = detector.events
    assert event.closed
    assert detector.active() == []


def test_box_only_fallback():
    detector = run([(2.2, STANDING_BOX), (2.0, LYING_BOX)])
    assert len(detector.events) == 1


def test_person_missed_while_lying_still_counts_as_lying():
    detector = FallDetector(FallParams())
    sequence = [STANDING] * 11 + [LYING] * 3
    for i, (box, keypoints) in enumerate(sequence):
        detector.update(Observation(i * 0.2, [TrackedObject(1, "person", 0.9, box, keypoints)]))
    assert detector.events == []
    for i in range(len(sequence), len(sequence) + 4):
        detector.update(Observation(i * 0.2, []))
    assert len(detector.events) == 1


def test_slow_drop_is_measured_over_the_whole_lying_phase():
    half = body((60, 160, 220, 200), (90, 180), (140, 185))
    detector = run([(2.2, STANDING), (0.4, half), (1.0, LYING)])
    assert len(detector.events) == 1


def test_fall_cut_short_by_the_end_of_the_video_counts_on_close():
    detector = run([(2.2, STANDING), (0.6, LYING)])
    assert detector.events == []
    assert len(detector.close()) == 1


def test_brief_lying_at_the_end_is_not_enough():
    detector = run([(2.2, STANDING), (0.2, LYING)])
    assert detector.close() == []


def test_lying_person_missed_until_the_end_counts_on_close():
    detector = FallDetector(FallParams())
    sequence = [STANDING] * 11 + [LYING]
    for i, (box, keypoints) in enumerate(sequence):
        detector.update(Observation(i * 0.2, [TrackedObject(1, "person", 0.9, box, keypoints)]))
    for i in range(len(sequence), len(sequence) + 2):
        detector.update(Observation(i * 0.2, []))
    assert len(detector.close()) == 1


def test_fall_towards_the_camera_measures_drop_from_the_top():
    collapsing = [
        body(
            (100, 100 + 40 * i, 140 + 20 * i, 260 + 40 * i),
            (120, 140 + 60 * i),
            (120, 190 + 60 * i),
        )
        for i in range(1, 5)
    ]
    sequence = [(2.2, STANDING), *((0.2, step) for step in collapsing), (1.2, LYING)]
    detector = run(sequence)
    [event] = detector.events
    assert event.t_start == 2.0


def test_lying_phases_explain_outcomes():
    slow = FallParams().max_transition_s + 0.4
    detector = run([(2.2, STANDING), (2.0, LYING), (2.0, STANDING), (slow, LEANING), (1.0, LYING)])
    detector.close()
    fall, slow = detector.phases
    assert (fall.track_id, fall.start, fall.fast, fall.fall is not None) == (1, 2.2, True, True)
    assert fall.drop > 0.4 and fall.end == 4.0
    assert (slow.fast, slow.fall) == (False, None)


def framed(sequence: list[tuple[float, tuple]], params: FallParams) -> FallDetector:
    """The detector over boxes in a 640 x 480 frame."""
    detector = FallDetector(params)
    t = 0.0
    for duration, (box, keypoints) in sequence:
        end = t + duration
        while t < end - 1e-9:
            person = TrackedObject(1, "person", 0.9, box, keypoints)
            detector.update(Observation(t, [person], (480, 640)))
            t = round(t + 0.2, 6)
    return detector


def walking_out() -> list[tuple[float, tuple]]:
    """A person walking down out of the frame over 3 s: its bottom cuts the box ever shorter."""
    steps = [(0.2, body((100, top, 140, 480), None, None)) for top in range(200, 461, 17)]
    return [(2.2, body((100, 200, 140, 480), None, None)), *steps, (1.0, steps[-1][1])]


def test_a_box_the_frame_cuts_counts_as_a_fall_only_if_it_came_down_fast():
    slow = FallParams(max_transition_s=3.0)
    assert len(framed(walking_out(), slow).events) == 1
    assert framed(walking_out(), replace(slow, edge_margin=0.01)).events == []
    close_up = [
        (2.2, body((100, 200, 140, 480), None, None)),
        (2.0, body((60, 440, 220, 480), None, None)),
    ]
    assert len(framed(close_up, replace(slow, edge_margin=0.01)).events) == 1


def test_a_fall_inside_the_frame_still_counts_with_an_edge_margin():
    detector = framed([(2.2, STANDING_BOX), (2.0, LYING_BOX)], FallParams(edge_margin=0.01))
    assert len(detector.events) == 1


def test_upright_person_leaving_the_bottom_edge_needs_lying_pose_evidence():
    upright = body((100, 320, 170, 480), (130, 350), (130, 408))
    cropped_box = (100, 435, 170, 480)
    cropped = body(cropped_box, None, None)
    lying = body(cropped_box, (115, 450), (150, 451))

    assert framed([(2.2, upright), (2.0, cropped)], FallParams()).events == []
    detector = framed([(2.2, upright), (2.0, cropped), (1.0, lying)], FallParams())
    [event] = detector.events
    assert event.details["lying_t"] == 4.2


def test_optional_bottom_crop_hysteresis_tolerates_box_jitter():
    upright = body((100, 320, 170, 480), (130, 350), (130, 408))
    clipped = body((100, 435, 170, 480), None, None)
    shifted = body((100, 440, 170, 478.2), None, None)
    sequence = [(2.2, upright), (0.6, clipped), (1.0, shifted)]
    assert len(framed(sequence, FallParams()).events) == 1
    assert framed(sequence, FallParams(bottom_crop_release_px=2.0)).events == []


def two_people(params: FallParams, apart: float, later: float) -> FallDetector:
    """Two people `apart` px apart fall, the second `later` s after the first."""
    detector = FallDetector(params)
    for i in range(60):
        t = round(0.2 * i, 6)
        people = []
        for track_id, shift, start in ((1, 0.0, 2.2), (2, apart, 2.2 + later)):
            (x1, y1, x2, y2), keypoints = STANDING_BOX if t < start else LYING_BOX
            box = (x1 + shift, y1, x2 + shift, y2)
            people.append(TrackedObject(track_id, "person", 0.9, box, keypoints))
        detector.update(Observation(t, people))
    return detector


def test_one_fall_raises_one_alarm_however_many_tracks_see_it():
    once = FallParams(repeat_s=3.0)
    assert len(two_people(FallParams(repeat_s=0.0), 0, 0).events) == 2
    assert len(two_people(once, 0, 0).events) == 1
    assert len(two_people(once, 20, 1.0).events) == 1
    assert len(two_people(once, 400, 0).events) == 2
    assert len(two_people(once, 0, 4.0).events) == 2


def test_clipped_box_without_pose_cannot_confirm_from_shrinking_height_alone():
    upright = body((100, 320, 170, 480), None, None)
    partial = body((100, 370, 170, 480), None, None)
    cropped = body((100, 435, 170, 480), None, None)
    lying = body((100, 435, 170, 480), (115, 450), (150, 451))
    params = FallParams(allow_phase_guards=True)
    sequence = [(2.2, upright), (0.2, partial), (1.0, cropped)]
    assert not framed(sequence, params).events
    assert len(framed([*sequence, (1.0, lying)], params).events) == 1
