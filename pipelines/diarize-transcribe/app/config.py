from __future__ import annotations

import os


def env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


HOST = env("HOST", "0.0.0.0")
PORT = int(env("PORT", "9413") or "9413")

PYANNOTE_URL = env("PYANNOTE_URL", "http://127.0.0.1:9412").rstrip("/")
WHISPER_URL = env("WHISPER_URL", "http://127.0.0.1:9410").rstrip("/")
GIGAAM_URL = env("GIGAAM_URL", "http://127.0.0.1:9411").rstrip("/")

# align = full-file ASR + overlap assign speakers
# crop   = diarize → crop turns → ASR per turn (better for GigaAM without words)
STRATEGY = env("PIPELINE_STRATEGY", "align")  # align | crop
HTTP_TIMEOUT = float(env("HTTP_TIMEOUT", "600") or "600")
