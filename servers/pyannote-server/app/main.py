from __future__ import annotations

from typing import Any

from fastapi import FastAPI, File, Form, UploadFile

from app import config
from app.engine import engine
from stt_common.errors import api_error
from stt_common.forms import parse_int_or_auto

app = FastAPI(title="pyannote-server", version="0.1.0")


@app.on_event("startup")
def _startup() -> None:
    engine.load()


@app.get("/health")
def health() -> dict[str, Any]:
    import os

    return {
        "status": "ok",
        "service": "pyannote-server",
        "runtime": os.getenv("RUNTIME", "auto"),
        "model_id": config.MODEL_ID,
        "pipeline": config.PIPELINE_ID,
        "model_path": engine.model_path,
    }


@app.post("/v1/audio/diarize")
async def diarize(
    file: UploadFile = File(...),
    speaker_count: str | None = Form("auto"),
    model: str | None = Form(None),
) -> Any:
    raw = await file.read()
    if not raw:
        return api_error(400, "Empty audio file", code="missing_parameter", param="file")

    try:
        result = engine.diarize(
            raw,
            file.filename or "audio.bin",
            speaker_count=parse_int_or_auto(speaker_count, "auto"),
        )
    except Exception as exc:  # noqa: BLE001
        return api_error(
            500,
            f"Diarization failed: {exc}",
            code="backend_unavailable",
            err_type="server_error",
        )

    return {
        "model": model or config.MODEL_ID,
        "duration": result.duration,
        "speakers": result.speakers,
        "turns": result.turns,
        "usage": {"seconds": round(result.usage_seconds, 3)},
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host=config.HOST, port=config.PORT, reload=False)
