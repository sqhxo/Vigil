from dataclasses import replace

import numpy as np

from vigil.domain.falls import FallDetector, FallParams
from vigil.domain.models import Observation, TrackedObject


def body(box, shoulder, hip, ankle=None, wrist=None):
    points = np.zeros((17, 3))
    points[[5, 6]] = (*shoulder, 0.9)
    points[[11, 12]] = (*hip, 0.9)
    if ankle is not None:
        points[[15, 16]] = (*ankle, 0.9)
    if wrist is not None:
        points[9] = (*wrist, 0.9)
    return box, points


def alarms(samples, params):
    detector = FallDetector(params)
    for index, person in enumerate(samples):
        people = [] if person is None else [TrackedObject(1, "person", 0.9, *person)]
        detector.update(Observation(round(index * 0.2, 6), people))
    detector.close()
    return [event.details["confirm_t"] for event in detector.events]


def test_sustained_bracing_carries_through_a_brief_loss_of_torso_landmarks():
    upright = body((100, 100, 140, 260), (120, 140), (120, 190))
    box = (60, 165, 220, 260)
    braced = body(box, (90, 190), (140, 200), wrist=(85, 255))
    params = FallParams(min_arm_support_s=0.35)
    guarded = replace(params, allow_phase_guards=True)
    history = [upright, braced, braced, braced]

    assert alarms([*history, (box, None)], params) == [0.8]
    assert alarms([*history, (box, None)], guarded) == []
    clearly_lying = body(box, (90, 198), (140, 200))
    assert alarms([*history, clearly_lying], guarded) == [0.8]


def test_ankle_lift_keeps_its_reference_across_a_lying_transition():
    upright = body((100, 100, 140, 260), (120, 140), (120, 190), (120, 250))
    lift_start = body((100, 100, 144, 245), (120, 142), (120, 192), (126, 235))
    lifted = body((100, 100, 220, 228), (120, 144), (123, 194), (190, 222))
    raised = body((100, 100, 222, 222), (120, 145), (125, 196), (190, 217))
    reclined = body((65, 155, 220, 245), (95, 175), (145, 190), (200, 230))
    params = FallParams(early_ankle_lift_ratio=0.15, min_early_ankle_lift_s=0.15)
    guarded = replace(params, allow_phase_guards=True)

    episode = [upright, lift_start, lifted, raised, None, *([reclined] * 5)]
    assert alarms(episode, params) == [1.6]
    assert alarms(episode, guarded) == []
    transient = [upright, lift_start, lifted, None, *([reclined] * 5)]
    assert alarms(transient, guarded) == alarms(transient, params) == [1.4]


def test_weak_box_only_change_requires_visibility_at_confirmation():
    upright = ((100, 100, 180, 200), None)
    squat = ((100, 115, 180, 200), None)
    params = FallParams()
    guarded = replace(params, allow_phase_guards=True)
    missing = [upright, squat, None, None, None]
    assert alarms(missing, params) == [0.8]
    assert alarms(missing, guarded) == []
    assert alarms([upright, squat, squat, squat, squat], guarded) == [0.8]
    strong_descent = ((100, 150, 180, 200), None)
    assert alarms([upright, strong_descent, None, None, None], guarded) == [0.8]


def test_guarded_box_loss_needs_widening_or_lateral_motion():
    upright = ((100, 100, 160, 260), None)
    cropped = ((104, 210, 156, 260), None)
    wider = ((80, 210, 180, 260), None)
    sideways = ((140, 210, 192, 260), None)
    params = FallParams(require_lying_evidence=True)
    for low, expected in [(cropped, []), (wider, [0.8]), (sideways, [0.8])]:
        samples = [upright, low, None, None, None]
        assert alarms(samples, FallParams()) == [0.8]
        assert alarms(samples, params) == expected


def test_compact_crouch_needs_more_than_a_horizontal_torso():
    upright = body((100, 100, 140, 260), (120, 140), (120, 190))
    crouch = body((95, 190, 145, 260), (110, 211), (130, 212))
    samples = [upright] + [crouch] * 5
    assert alarms(samples, FallParams()) == [0.8]
    assert alarms(samples, FallParams(require_lying_evidence=True)) == []


def test_guarded_bend_and_foot_lift_allow_a_clear_horizontal_pose():
    upright = body((100, 100, 140, 260), (120, 140), (120, 190), (120, 250))
    box = (65, 135, 195, 260)
    params = FallParams(require_lying_evidence=True, early_ankle_lift_ratio=0.15)
    for feet in ((120, 250), (150, 210)):
        bent = body(box, (95, 166), (135, 195), feet)
        horizontal = body(box, (95, 195), (145, 196), feet)
        samples = [upright] + [bent] * 5
        assert alarms(samples, FallParams()) == [0.8]
        assert alarms(samples, params) == []
        assert alarms([upright, bent] + [horizontal] * 4, params) == [0.8]


def test_guarded_profile_preserves_the_native_profile_as_an_option():
    from vigil.config import load_config

    original = load_config("configs/gpu-quality-stable.yaml")
    guarded = load_config("configs/gpu-quality-guarded.yaml")
    assert not original.falls.require_lying_evidence
    assert guarded.falls.require_lying_evidence
    assert guarded.falls.bottom_crop_release_px == 2.0
    assert guarded.models == original.models
    assert guarded.detection == original.detection


def test_slow_descent_after_sustained_support_is_not_retried_on_later_frames():
    upright = body((100, 100, 140, 260), (120, 140), (120, 190))
    braced = body((80, 110, 165, 260), (95, 150), (125, 195), wrist=(90, 255))
    prone = body((60, 170, 220, 260), (90, 200), (150, 203))
    params = FallParams(allow_phase_guards=True, min_arm_support_s=0.35)
    guarded = replace(params, require_lying_evidence=True)
    slow = [upright] + [braced] * 10 + [prone] * 8
    assert alarms(slow, params) == [2.8]
    assert alarms(slow, guarded) == []
    assert alarms([upright] + [braced] * 3 + [prone] * 5, guarded) == [1.4]
