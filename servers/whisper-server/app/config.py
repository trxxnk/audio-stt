from __future__ import annotations

import os
from pathlib import Path

from stt_common.paths import models_dir


def env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


# HF / Systran size id used for first-run download
MODEL_SIZE = env("WHISPER_MODEL_SIZE", "large-v3")

# Local directory with CTranslate2 files. Default: <repo>/models/whisper
_raw_path = env("WHISPER_MODEL_PATH")
MODEL_PATH = Path(_raw_path) if _raw_path else models_dir("whisper")

DEVICE = env("WHISPER_DEVICE", "auto")  # auto | cuda | cpu
COMPUTE_TYPE = env("WHISPER_COMPUTE_TYPE", "auto")  # auto | float16 | int8 | float32
BEAM_SIZE = int(env("WHISPER_BEAM_SIZE", "5") or "5")
DEFAULT_LANGUAGE = env("WHISPER_LANGUAGE", "ru")
HOST = env("HOST", "0.0.0.0")
PORT = int(env("PORT", "9410") or "9410")
MODEL_ID = env("MODEL_ID", "whisper-large-v3")
# Weights stay out of memory until POST /v1/models/{id}/load unless this is set.
PRELOAD = env("PRELOAD", "false").lower() not in ("0", "false", "no", "off", "")
