#!/usr/bin/env bash

set -euo pipefail
if [[ ${1:-} == --help || $# -gt 1 ]]; then
    echo "Usage: ./build.sh [Vigil-OpenVINO-models.zip]"
    echo "Requires uv, ffmpeg and ffprobe. Without an archive, missing weights are downloaded and exported."
    exit "$(( $# > 1 ))"
fi
archive=${1:-}
if [[ -n $archive && $archive != /* ]]; then archive="$PWD/$archive"; fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
for tool in uv ffmpeg ffprobe; do
    command -v "$tool" >/dev/null || { echo "Install $tool and retry." >&2; exit 1; }
done
if [[ -n $archive && ! -f $archive ]]; then echo "Missing archive: $archive" >&2; exit 1; fi
if [[ -z $archive && -f Vigil-OpenVINO-models.zip ]]; then archive=Vigil-OpenVINO-models.zip; fi

export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
uv sync --locked --python 3.12 --inexact
export PYTHONPATH="$PWD"
.venv/bin/python - "$archive" <<'PY'
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

weights = {
    "yolo26s": "646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b",
    "yolo26n-pose": "eb3bb8268828aeaf515cec23a4bfafd793944a86fe9af94ba7823609c14522a9",
}
archive_hash = "b1fd7844671135487e3b5a19c455cfe1a4a9836606fdd454a5e290b61f81c753"
models = Path("models")
models.mkdir(exist_ok=True)
archive = sys.argv[1]


def verify(path, expected):
    with open(path, "rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            sys.exit(f"SHA-256 mismatch for {path}. Check the file before retrying.")


def files(name):
    folder = Path(name + "_openvino_model")
    return [folder / f"{name}.xml", folder / f"{name}.bin", folder / "metadata.yaml"]


missing = []
for name in weights:
    folder = models / files(name)[0].parent
    if not folder.exists():
        missing.append(name)
    elif not all((models / p).is_file() and (models / p).stat().st_size for p in files(name)):
        sys.exit(f"Incomplete export in {folder}. Move it aside and retry.")

if not missing:
    print("Using existing OpenVINO models.")
    sys.exit(0)

with tempfile.TemporaryDirectory(dir=models) as tmp:
    stage = Path(tmp).resolve()
    if archive:
        verify(archive, archive_hash)
        with zipfile.ZipFile(archive) as source:
            for name in missing:
                for file in files(name):
                    source.extract(file.as_posix(), stage)
    else:
        for name in missing:
            pt = name + ".pt"
            target = stage / pt
            if (models / pt).is_file():
                shutil.copyfile(models / pt, target)
            else:
                print(f"Downloading {pt} from Ultralytics...", flush=True)
                url = f"https://github.com/ultralytics/assets/releases/download/v8.4.0/{pt}"
                try:
                    with urllib.request.urlopen(url, timeout=90) as src, target.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                except OSError as error:
                    sys.exit(f"{error}. Retry online or pass Vigil-OpenVINO-models.zip to build.sh.")
            verify(target, weights[name])

        # Keep the large Torch dependency group out of the default runtime.
        env = dict(os.environ, UV_PROJECT_ENVIRONMENT=str(stage / "export-env"),
                   YOLO_AUTOINSTALL="False", YOLO_OFFLINE="True")
        subprocess.run(["uv", "sync", "--locked", "--python", "3.12", "--group", "cpu"],
                       env=env, check=True)
        export = """
import sys
from ultralytics import YOLO
for model in sys.argv[1:]:
    YOLO(model).export(format="openvino", device="cpu", imgsz=640,
                       dynamic=True, nms=None, half=False)
"""
        subprocess.run([stage / "export-env/bin/python", "-c", export,
                        *(name + ".pt" for name in missing)], cwd=stage, env=env, check=True)

    for name in missing:
        for file in files(name):
            if not (stage / file).is_file() or not (stage / file).stat().st_size:
                sys.exit(f"Missing or empty model component: {file}")
    for name in missing:
        folder = files(name)[0].parent
        (stage / folder).rename(models / folder)
PY
.venv/bin/python scripts/check_runtime.py --infer
echo 'Ready. Run: uv run --locked vigil -c configs/cpu-stable.yaml analyze input.mp4 -o out/analysis --no-vlm'
