from __future__ import annotations

from typing import Any
from urllib.parse import unquote

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse

from app import config
from app.catalog import MODELS, get_model
from app.proxy import forward_transcription, probe
from app.validate import validate_request
from stt_common.errors import api_error

app = FastAPI(title="stt-gateway", version=config.VERSION)


@app.get("/health")
async def health() -> dict[str, Any]:
    ups = {
        "whisper": await probe(config.WHISPER_URL),
        "gigaam": await probe(config.GIGAAM_URL),
        "pipeline": await probe(config.PIPELINE_URL),
    }
    if all(v == "ok" for v in ups.values()):
        status = "ok"
    elif any(v == "ok" for v in ups.values()):
        status = "degraded"
    else:
        status = "error"
    return {"status": status, "version": config.VERSION, "upstreams": ups}


@app.get("/v1/models")
def list_models() -> dict[str, Any]:
    public = []
    for m in MODELS:
        item = {k: v for k, v in m.items() if k not in ("backend", "pipeline_asr", "default_strategy")}
        public.append(item)
    return {"object": "list", "data": public}


@app.get("/v1/models/{model_id:path}")
def get_one_model(model_id: str) -> Any:
    m = get_model(unquote(model_id))
    if m is None:
        return api_error(404, f"Model not found: {model_id}", code="model_not_found")
    return {k: v for k, v in m.items() if k not in ("backend", "pipeline_asr", "default_strategy")}


@app.post("/v1/audio/transcriptions")
async def transcriptions(
    file: UploadFile = File(...),
    model: str = Form(...),
    language: str | None = Form(None),
    prompt: str | None = Form(None),
    temperature: str | None = Form(None),
    response_format: str = Form("json"),
    timestamp_granularities: str | None = Form(None),
    diarize: str | None = Form(None),
    speaker_count: str | None = Form(None),
    vad_filter: str | None = Form(None),
    keyterms: str | None = Form(None),
) -> Any:
    m = get_model(model)
    if m is None:
        return api_error(404, f"Model not found: {model}", code="model_not_found", param="model")

    try:
        fields = validate_request(
            m,
            language=language,
            prompt=prompt,
            temperature=temperature,
            response_format=response_format,
            timestamp_granularities=timestamp_granularities,
            diarize=diarize,
            speaker_count=speaker_count,
            vad_filter=vad_filter,
            keyterms=keyterms,
        )
    except Exception as exc:  # noqa: BLE001
        # HTTPException from raise_api_error
        from fastapi import HTTPException

        if isinstance(exc, HTTPException):
            return JSONResponse(status_code=exc.status_code, content={"error": exc.detail})
        raise

    raw = await file.read()
    if not raw:
        return api_error(400, "Empty audio file", code="missing_parameter", param="file")

    # Pipeline models always diarize; plain models reject diarize via validate
    if m.get("backend") == "pipeline":
        fields["diarize"] = True
        fields["response_format"] = "verbose_json"

    return await forward_transcription(
        m,
        raw,
        file.filename or "audio.bin",
        file.content_type or "application/octet-stream",
        fields,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host=config.HOST, port=config.PORT, reload=False)
