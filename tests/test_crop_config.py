"""Reject crop profiles that cannot supply the required evidence."""

import pytest
from pydantic import ValidationError

from vigil.config import Config, load_config
from vigil.domain.falls import FallParams


@pytest.mark.parametrize(
    "settings",
    [
        {"models": {"pose": None}},
        {"detection": {"pose_match_iou": 2}},
        {"falls": {"model": "models/fall-gru.npz"}},
    ],
)
def test_crop_recovery_requires_heuristic_and_pose(settings):
    settings.setdefault("falls", {})["allow_crop_recovery"] = True
    with pytest.raises(ValidationError, match="crop recovery requires"):
        Config.model_validate(settings)


def test_crop_profile_only_enables_recovery():
    before = load_config("configs/gpu-quality-lying-drop.yaml").model_dump()
    after = load_config("configs/gpu-quality-crop.yaml").model_dump()
    before["falls"]["allow_crop_recovery"] = True
    assert before == after
    assert FallParams(**after["falls"]).allow_crop_recovery
    assert not Config().falls.allow_crop_recovery
