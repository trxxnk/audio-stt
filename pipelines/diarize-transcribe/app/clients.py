from __future__ import annotations

from typing import Any

import httpx

from app import config
from stt_common.errors import ModelNotLoaded


def _raise_for_upstream(response: httpx.Response, who: str) -> None:
    if response.status_code < 400:
        return
    code = ""
    try:
        payload = response.json()
        err = payload.get("error") if isinstance(payload, dict) else None
        if isinstance(err, dict):
            code = str(err.get("code") or "")
    except Exception:  # noqa: BLE001
        pass
    if response.status_code == 409 and code == "model_not_loaded":
        raise ModelNotLoaded(f"{who} model is not loaded")
    raise RuntimeError(f"{who} {response.status_code}: {response.text[:400]}")


async def diarize(
    client: httpx.AsyncClient,
    raw: bytes,
    filename: str,
    content_type: str,
    *,
    speaker_count: str | int,
) -> dict[str, Any]:
    url = f"{config.PYANNOTE_URL}/v1/audio/diarize"
    files = {"file": (filename, raw, content_type or "application/octet-stream")}
    data = {"speaker_count": str(speaker_count)}
    r = await client.post(url, files=files, data=data)
    _raise_for_upstream(r, "pyannote")
    return r.json()


async def transcribe(
    client: httpx.AsyncClient,
    asr_base: str,
    raw: bytes,
    filename: str,
    content_type: str,
    *,
    language: str | None,
    response_format: str,
    timestamp_granularities: list[str],
    model: str | None = None,
) -> dict[str, Any]:
    url = f"{asr_base.rstrip('/')}/v1/audio/transcriptions"
    files = {"file": (filename, raw, content_type or "application/octet-stream")}
    data: dict[str, str] = {
        "response_format": response_format,
    }
    if language:
        data["language"] = language
    if model:
        data["model"] = model
    if timestamp_granularities:
        data["timestamp_granularities"] = ",".join(timestamp_granularities)
    r = await client.post(url, files=files, data=data)
    _raise_for_upstream(r, "asr")
    if response_format == "text":
        return {"text": r.text}
    return r.json()


def asr_url_for(asr: str) -> str:
    key = (asr or "whisper").strip().lower()
    if key in ("gigaam", "gigaam-v3", "gigaam-v3-e2e-rnnt"):
        return config.GIGAAM_URL
    return config.WHISPER_URL
