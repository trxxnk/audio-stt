from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import unquote

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse

from app import config
from app.catalog import get_model
from app.lifecycle import build_public_models, perform, public_model_by_id, reconcile_orphans
from app.proxy import forward_transcription, probe
from app.validate import validate_request
from stt_common.errors import api_error


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    # Holds do not survive a restart. Anything still resident is an orphan.
    await reconcile_orphans()
    yield


app = FastAPI(title="stt-gateway", version=config.VERSION, lifespan=_lifespan)


@app.get("/health")
async def health() -> dict[str, Any]:
    names = ("whisper", "gigaam", "pipeline")
    urls = (config.WHISPER_URL, config.GIGAAM_URL, config.PIPELINE_URL)
    results = await asyncio.gather(*(probe(url) for url in urls))
    ups = dict(zip(names, results, strict=True))
    if all(v == "ok" for v in ups.values()):
        status = "ok"
    elif any(v == "ok" for v in ups.values()):
        status = "degraded"
    else:
        status = "error"
    return {"status": status, "version": config.VERSION, "upstreams": ups}


@app.post("/v1/models/{model_id:path}/load")
async def load_model(model_id: str) -> Any:
    return await perform(unquote(model_id), "load")


@app.post("/v1/models/{model_id:path}/unload")
async def unload_model(model_id: str) -> Any:
    return await perform(unquote(model_id), "unload")


@app.get("/v1/models")
async def list_models() -> dict[str, Any]:
    return {"object": "list", "data": await build_public_models()}


@app.get("/v1/models/{model_id:path}")
async def get_one_model(model_id: str) -> Any:
    found = await public_model_by_id(unquote(model_id))
    if found is None:
        return api_error(404, f"Model not found: {model_id}", code="model_not_found", param="model")
    return found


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


def _mount_ui() -> None:
    """HF-style stand on the same port. Colleagues open /ui without the hub."""
    import os

    if os.getenv("STT_UI", "1").lower() in ("0", "false", "no", "off"):
        return
    try:
        import tempfile

        import gradio as gr
        from demo.app import DEMO_CSS, MIC_HEAD, demo
    except ImportError:
        return
    gr.mount_gradio_app(
        app,
        demo,
        path="/ui",
        allowed_paths=[tempfile.gettempdir()],
        css=DEMO_CSS,
        head=MIC_HEAD,
    )


_mount_ui()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host=config.HOST, port=config.PORT, reload=False)
