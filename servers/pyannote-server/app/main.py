from __future__ import annotations

# Before torch / pyannote. Python 3.11.0rc1 lacks sys.get_int_max_str_digits.
import app.compat  # noqa: F401

from typing import Any

from fastapi import FastAPI, File, Form, UploadFile

from app import config
from app.engine import engine
from stt_common.errors import ModelNotLoaded, api_error
from stt_common.forms import parse_int_or_auto
from stt_common.lifecycle import WeightSlot, cuda_reserved_mb, mount_lifecycle, unavailable_response

app = FastAPI(title="pyannote-server", version="0.1.0")
slot = WeightSlot(model_id=config.MODEL_ID, owned_by="pyannote-server", engine=engine)


@app.on_event("startup")
def _startup() -> None:
    if config.PRELOAD:
        slot.load_blocking()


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
        "device": engine.device,
        "vram_mb": cuda_reserved_mb(),
    }


mount_lifecycle(app, slot)


@app.post("/v1/audio/diarize")
async def diarize(
    file: UploadFile = File(...),
    speaker_count: str | None = Form("auto"),
    model: str | None = Form(None),
) -> Any:
    raw = await file.read()
    if not raw:
        return api_error(400, "Empty audio file", code="missing_parameter", param="file")

    blocked = unavailable_response(slot, model)
    if blocked is not None:
        return blocked

    try:
        result = engine.diarize(
            raw,
            file.filename or "audio.bin",
            speaker_count=parse_int_or_auto(speaker_count, "auto"),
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
