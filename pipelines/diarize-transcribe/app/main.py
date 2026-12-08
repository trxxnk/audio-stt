from __future__ import annotations

from typing import Any

import httpx
from fastapi import FastAPI, File, Form, UploadFile

from app import config
from app.pipeline import run_pipeline
from stt_common.errors import ModelNotLoaded, api_error
from stt_common.forms import parse_bool, parse_int_or_auto, parse_list

app = FastAPI(title="diarize-transcribe", version="0.1.0")


@app.get("/health")
async def health() -> dict[str, Any]:
    ups: dict[str, str] = {}
    async with httpx.AsyncClient(timeout=3.0) as client:
        for name, base in (
            ("pyannote", config.PYANNOTE_URL),
            ("whisper", config.WHISPER_URL),
            ("gigaam", config.GIGAAM_URL),
        ):
            try:
                r = await client.get(f"{base}/health")
                ups[name] = "ok" if r.status_code < 400 else "error"
            except Exception:  # noqa: BLE001
                ups[name] = "down"
    status = "ok" if ups.get("pyannote") == "ok" else "degraded"
    return {
        "status": status,
        "service": "diarize-transcribe",
        "strategy": config.STRATEGY,
        "upstreams": ups,
    }


@app.post("/v1/audio/transcriptions")
async def transcriptions(
    file: UploadFile = File(...),
    model: str | None = Form(None),
    asr: str | None = Form("whisper"),
    language: str | None = Form(None),
    response_format: str = Form("verbose_json"),
    timestamp_granularities: str | None = Form(None),
    diarize: str | None = Form("true"),
    speaker_count: str | None = Form("auto"),
    strategy: str | None = Form(None),
) -> Any:
    if not parse_bool(diarize, True):
        return api_error(
            400,
            "This pipeline requires diarize=true; use whisper/gigaam servers for plain ASR",
            code="invalid_parameter",
            param="diarize",
        )
    fmt = (response_format or "verbose_json").strip().lower()
    if fmt != "verbose_json":
        return api_error(
            400,
            "diarize pipeline requires response_format=verbose_json",
            code="invalid_parameter",
            param="response_format",
        )

    raw = await file.read()
    if not raw:
        return api_error(400, "Empty audio file", code="missing_parameter", param="file")

    grains = parse_list(timestamp_granularities)
    want_words = "word" in grains

    try:
        result = await run_pipeline(
            raw,
            file.filename or "audio.bin",
            file.content_type or "application/octet-stream",
            asr=asr or "whisper",
            language=language,
            speaker_count=parse_int_or_auto(speaker_count, "auto"),
            strategy=strategy,
            want_words=want_words,
        )
    except ModelNotLoaded:
        return api_error(
            409,
            "Model is not loaded",
            code="model_not_loaded",
            param="model",
        )
    except Exception as exc:  # noqa: BLE001
        return api_error(
            502,
            f"Pipeline failed: {exc}",
            code="backend_unavailable",
            err_type="server_error",
        )

    result["model"] = model or f"{asr or 'whisper'}+pyannote"
    return result


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host=config.HOST, port=config.PORT, reload=False)
