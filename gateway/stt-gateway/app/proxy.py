from __future__ import annotations

from typing import Any

import httpx
from fastapi.responses import PlainTextResponse, Response

from app import config
from stt_common.errors import api_error


def backend_url(model: dict[str, Any]) -> str:
    backend = model.get("backend")
    if backend == "whisper":
        return config.WHISPER_URL
    if backend == "gigaam":
        return config.GIGAAM_URL
    if backend == "pipeline":
        return config.PIPELINE_URL
    raise ValueError(f"unknown backend {backend}")


async def forward_transcription(
    model: dict[str, Any],
    raw: bytes,
    filename: str,
    content_type: str,
    fields: dict[str, Any],
) -> Response | dict[str, Any]:
    base = backend_url(model)
    url = f"{base}/v1/audio/transcriptions"
    data: dict[str, str] = {"model": model["id"]}

    for key in (
        "language",
        "prompt",
        "response_format",
        "vad_filter",
    ):
        val = fields.get(key)
        if val is None or val == "":
            continue
        data[key] = str(val) if not isinstance(val, bool) else ("true" if val else "false")

    if fields.get("temperature") is not None:
        data["temperature"] = str(fields["temperature"])

    grains = fields.get("timestamp_granularities") or []
    if grains:
        data["timestamp_granularities"] = ",".join(grains)

    if model.get("backend") == "pipeline":
        data["diarize"] = "true"
        data["asr"] = str(model.get("pipeline_asr") or "whisper")
        data["speaker_count"] = str(fields.get("speaker_count") or "auto")
        if model.get("default_strategy"):
            data["strategy"] = str(model["default_strategy"])

    files = {"file": (filename, raw, content_type or "application/octet-stream")}

    try:
        async with httpx.AsyncClient(timeout=config.HTTP_TIMEOUT) as client:
            r = await client.post(url, files=files, data=data)
    except httpx.RequestError as exc:
        return api_error(
            503,
            f"Backend unavailable ({base}): {exc}",
            code="backend_unavailable",
            err_type="server_error",
        )

    if r.status_code >= 400:
        # Pass through structured errors when possible
        try:
            payload = r.json()
            if isinstance(payload, dict) and "error" in payload:
                return Response(
                    content=r.content,
                    status_code=r.status_code,
                    media_type="application/json",
                )
        except Exception:  # noqa: BLE001
            pass
        return api_error(
            502,
            f"Upstream {r.status_code}: {r.text[:400]}",
            code="backend_unavailable",
            err_type="server_error",
        )

    fmt = fields.get("response_format") or "json"
    if fmt == "text":
        return PlainTextResponse(r.text, media_type="text/plain; charset=utf-8")

    try:
        return r.json()
    except Exception:  # noqa: BLE001
        return {"text": r.text, "model": model["id"]}


async def probe(url: str, timeout: float = 0.4) -> str:
    """Short on purpose: the hub drops /health probes after about 1.2 s.

    A stopped sibling must not hold this call until its own DNS timeout.
    """
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            r = await client.get(f"{url.rstrip('/')}/health")
            return "ok" if r.status_code < 400 else "error"
    except Exception:  # noqa: BLE001
        return "down"
