"""Readiness checks must not mistake blocked prerequisites or adapters for native inference."""

import importlib.metadata
import types
from unittest.mock import patch

from scripts import check_runtime


def test_missing_dependencies_block_inference_without_importing_models():
    with (
        patch.object(
            check_runtime.importlib.metadata,
            "version",
            side_effect=importlib.metadata.PackageNotFoundError("missing"),
        ),
        patch.object(check_runtime.importlib, "import_module") as importer,
    ):
        result = check_runtime.inspect_runtime(infer=True)
    assert result["ready"] is False
    assert result["inference"]["status"] == "blocked by prerequisites"
    importer.assert_not_called()


def test_adapter_without_native_version_is_not_a_valid_openvino_runtime():
    with (
        patch.object(check_runtime.importlib.metadata, "version", return_value="test"),
        patch.object(
            check_runtime.importlib, "import_module", return_value=types.SimpleNamespace()
        ),
    ):
        result = check_runtime.inspect_runtime()
    native = next(row for row in result["checks"] if row["name"] == "openvino")
    assert native["ok"] is False
    assert "get_version" in native["detail"]
    assert result["ready"] is False
