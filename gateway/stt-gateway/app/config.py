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
PYANNOTE_URL = env("PYANNOTE_URL", "http://127.0.0.1:9412").rstrip("/")
PIPELINE_URL = env("PIPELINE_URL", "http://127.0.0.1:9413").rstrip("/")
HTTP_TIMEOUT = float(env("HTTP_TIMEOUT", "600") or "600")
# Long enough for one glibc DNS timeout on a stopped sibling (RES_OPTIONS
# timeout:1) before the live server's lookup gets the resolver lock.
CATALOG_TIMEOUT = float(env("CATALOG_TIMEOUT", "4") or "4")
ACTION_TIMEOUT = float(env("ACTION_TIMEOUT", "30") or "30")
