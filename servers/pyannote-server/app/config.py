from __future__ import annotations

import os
from pathlib import Path

from stt_common.paths import models_dir


def env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


PIPELINE_ID = env(
    "PYANNOTE_PIPELINE",
    "pyannote/speaker-diarization-community-1",
)

_raw_path = env("PYANNOTE_MODEL_PATH")
# Default: <repo>/models/pyannote/<repo-name>
MODEL_PATH = (
    Path(_raw_path)
    if _raw_path
    else models_dir("pyannote", PIPELINE_ID.split("/")[-1])
)

HF_TOKEN = env("HF_TOKEN") or env("HUGGINGFACE_TOKEN")
# cpu | cuda | cuda:0. Empty means "whatever this process's torch can see".
DEVICE = env("PYANNOTE_DEVICE").lower()
HOST = env("HOST", "0.0.0.0")
PORT = int(env("PORT", "9412") or "9412")
MODEL_ID = env("MODEL_ID", "pyannote-diarization")
# Weights stay out of memory until POST /v1/models/{id}/load unless this is set.
PRELOAD = env("PRELOAD", "false").lower() not in ("0", "false", "no", "off", "")
