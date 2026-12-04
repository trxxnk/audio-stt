from __future__ import annotations

from typing import Any

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import PlainTextResponse

from app import config
from app.engine import engine
from stt_common.errors import api_error

app = FastAPI(title="gigaam-server", version="0.1.0")


@app.on_event("startup")
def _startup() -> None:
    engine.load()


@app.get("/health")
def health() -> dict[str, Any]:
    import os

    return {
        "status": "ok",
        "service": "gigaam-server",
        "runtime": os.getenv("RUNTIME", "auto"),
        "model_id": config.MODEL_ID,
        "model_path": engine.model_path,
        "providers": engine.providers,
    }


@app.post("/v1/audio/transcriptions")
async def transcriptions(
    file: UploadFile = File(...),
    model: str | None = Form(None),
    language: str | None = Form(None),
    response_format: str = Form("json"),
    timestamp_granularities: str | None = Form(None),
) -> Any:
    _ = language
    raw = await file.read()
    if not raw:
        return api_error(400, "Empty audio file", code="missing_parameter", param="file")

    fmt = (response_format or "json").strip().lower()
    if fmt not in ("json", "verbose_json", "text"):
        return api_error(
            400,
            f"Invalid response_format: {fmt}",
            code="invalid_parameter",
            param="response_format",
        )

    try:
        result = engine.transcribe(raw, file.filename or "audio.bin")
    except Exception as exc:  # noqa: BLE001
        return api_error(
            500,
            f"Transcription failed: {exc}",
            code="backend_unavailable",
            err_type="server_error",
        )

    if fmt == "text":
        return PlainTextResponse(result.text, media_type="text/plain; charset=utf-8")

    body: dict[str, Any] = {
        "text": result.text,
        "model": model or config.MODEL_ID,
        "usage": {"seconds": round(result.usage_seconds, 3)},
    }
    if fmt == "verbose_json":
        body.update(
            {
                "task": "transcribe",
                "language": result.language or "ru",
                "duration": result.duration,
                "segments": result.segments,
            }
        )
        _ = timestamp_granularities
    return body


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host=config.HOST, port=config.PORT, reload=False)
