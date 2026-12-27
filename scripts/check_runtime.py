"""Check the supported CPU runtime and local exports without installing or downloading anything."""

import argparse
import importlib
import importlib.metadata
import json
import platform
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPENDENCIES = {
    "numpy": "numpy",
    "scipy": "scipy",
    "cv2": "opencv-python",
    "yaml": "pyyaml",
    "pydantic": "pydantic",
    "openvino": "openvino",
}


def inspect_runtime(infer: bool = False) -> dict:
    checks = [
        {
            "name": "python",
            "ok": sys.version_info[:2] == (3, 12),
            "detail": platform.python_version(),
        }
    ]
    for tool in ("ffmpeg", "ffprobe"):
        location = shutil.which(tool)
        checks.append({"name": tool, "ok": location is not None, "detail": location})
    for module, distribution in DEPENDENCIES.items():
        try:
            version = importlib.metadata.version(distribution)
            imported = importlib.import_module(module)
            if module == "openvino":
                # The verification adapter used previously is not a native runtime.
                version = str(imported.get_version())
            detail, ok = version, True
        except Exception as error:
            detail, ok = f"{type(error).__name__}: {error}", False
        checks.append({"name": distribution, "ok": ok, "detail": detail})
    for model in ("yolo26s", "yolo26n-pose"):
        base = ROOT / "models" / f"{model}_openvino_model"
        files = [base / f"{model}.xml", base / f"{model}.bin", base / "metadata.yaml"]
        complete = all(path.is_file() and path.stat().st_size > 0 for path in files)
        checks.append({"name": model, "ok": complete, "detail": str(base)})
    ready = all(item["ok"] for item in checks)
    inference = {"requested": infer, "status": "not requested"}
    if infer:
        inference["status"] = "blocked by prerequisites"
        if ready:
            try:
                import numpy as np

                sys.path.insert(0, str(ROOT))
                from vigil.gateways.yolo import Yolo

                models = []
                for name, pose in (("yolo26s", False), ("yolo26n-pose", True)):
                    model = Yolo(ROOT / "models", name, "cpu", pose=pose)
                    result = model(np.zeros((480, 640, 3), dtype=np.uint8), 640, 0.25)
                    values = result.boxes if pose else result.data
                    if not np.isfinite(values).all():
                        raise ValueError(f"nonfinite predictions from {name}")
                    if pose and not np.isfinite(result.keypoints).all():
                        raise ValueError(f"nonfinite keypoints from {name}")
                    models.append({"model": name, "runtime": model.runtime})
                inference.update(status="passed", models=models)
            except Exception as error:
                inference.update(status="failed", error=f"{type(error).__name__}: {error}")
    return {
        "executable": sys.executable,
        "checks": checks,
        "inference": inference,
        "ready": ready and (not infer or inference["status"] == "passed"),
        "scope": "Default CPU installation and local exports. Synthetic inference checks "
        "runtime execution, not detection quality. No downloads or installation.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--infer", action="store_true", help="Run each native export on one blank frame"
    )
    args = parser.parse_args()
    result = inspect_runtime(args.infer)
    print(json.dumps(result, indent=2))
    return 0 if result["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
