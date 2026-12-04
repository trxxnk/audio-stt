from __future__ import annotations

from typing import Any

import httpx

from app import config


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
    if r.status_code >= 400:
        raise RuntimeError(f"pyannote {r.status_code}: {r.text[:400]}")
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
    if r.status_code >= 400:
        raise RuntimeError(f"asr {r.status_code}: {r.text[:400]}")
    if response_format == "text":
        return {"text": r.text}
    return r.json()


def asr_url_for(asr: str) -> str:
    key = (asr or "whisper").strip().lower()
    if key in ("gigaam", "gigaam-v3", "gigaam-v3-e2e-rnnt"):
        return config.GIGAAM_URL
    return config.WHISPER_URL
