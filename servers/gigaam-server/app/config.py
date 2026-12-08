from __future__ import annotations

import os
from pathlib import Path

from stt_common.paths import models_dir


def env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


MODEL_NAME = env("GIGAAM_MODEL", "gigaam-v3-e2e-rnnt")

_raw_path = env("GIGAAM_MODEL_PATH")
MODEL_PATH = Path(_raw_path) if _raw_path else models_dir("gigaam")

GPU = env("GIGAAM_GPU", "auto")  # auto | on | off
HOST = env("HOST", "0.0.0.0")
PORT = int(env("PORT", "9411") or "9411")
MODEL_ID = env("MODEL_ID", "gigaam-v3-e2e-rnnt")
# Weights stay out of memory until POST /v1/models/{id}/load unless this is set.
PRELOAD = env("PRELOAD", "false").lower() not in ("0", "false", "no", "off", "")
SAMPLE_RATE = 16000
MAX_CHUNK_SEC = float(env("GIGAAM_MAX_CHUNK_SEC", "40") or "40")
MIN_CHUNK_SEC = 0.3
