from __future__ import annotations

import os


def env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


HOST = env("HOST", "0.0.0.0")
PORT = int(env("PORT", "9400") or "9400")
VERSION = "0.1.0"
STRICT = env("STRICT", "true") not in ("0", "false", "no", "off")

WHISPER_URL = env("WHISPER_URL", "http://127.0.0.1:9410").rstrip("/")
GIGAAM_URL = env("GIGAAM_URL", "http://127.0.0.1:9411").rstrip("/")
PIPELINE_URL = env("PIPELINE_URL", "http://127.0.0.1:9413").rstrip("/")
HTTP_TIMEOUT = float(env("HTTP_TIMEOUT", "600") or "600")
