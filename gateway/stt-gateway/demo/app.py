"""Minimal Gradio demo for stt-gateway (HF Spaces style).

Talks only to the gateway HTTP API — no direct model ports.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import gradio as gr
import httpx

GATEWAY_URL = os.getenv("STT_GATEWAY_URL", "http://127.0.0.1:9400").rstrip("/")
DEMO_PORT = int(os.getenv("STT_DEMO_PORT", "9420") or "9420")
TIMEOUT = float(os.getenv("STT_DEMO_TIMEOUT", "600") or "600")


def fetch_models() -> list[str]:
    try:
        with httpx.Client(timeout=5.0) as client:
            r = client.get(f"{GATEWAY_URL}/v1/models")
            r.raise_for_status()
            data = r.json().get("data") or []
            ids = [m["id"] for m in data if isinstance(m, dict) and m.get("id")]
            return ids or ["whisper-large-v3", "gigaam-v3-e2e-rnnt"]
    except Exception:  # noqa: BLE001
        return [
            "whisper-large-v3",
            "gigaam-v3-e2e-rnnt",
            "whisper-large-v3+pyannote",
            "gigaam-v3-e2e-rnnt+pyannote",
        ]


def _format_segments(payload: dict[str, Any]) -> str:
    segments = payload.get("segments") or []
    if not segments:
        return ""
    lines: list[str] = []
    for s in segments:
        spk = s.get("speaker")
        prefix = f"[{spk}] " if spk else ""
        start = float(s.get("start") or 0.0)
        end = float(s.get("end") or 0.0)
        text = (s.get("text") or "").strip()
        lines.append(f"{prefix}{start:6.2f}–{end:6.2f}  {text}")
    return "\n".join(lines)


def transcribe(
    audio_path: str | None,
    model: str,
    language: str,
    diarize: bool,
    speaker_count: str,
) -> tuple[str, str, str]:
    if not audio_path:
        return "", "", "Загрузите аудиофайл или запишите с микрофона."

    path = Path(audio_path)
    if not path.is_file():
        return "", "", f"Файл не найден: {audio_path}"

    is_diarize_model = "+pyannote" in (model or "")
    want_diarize = bool(diarize or is_diarize_model)
    response_format = "verbose_json" if want_diarize else "verbose_json"

    data: dict[str, str] = {
        "model": model,
        "response_format": response_format,
        "timestamp_granularities": "segment,word",
    }
    if language and language != "auto":
        data["language"] = language
    else:
        data["language"] = "auto"

    if want_diarize:
        data["diarize"] = "true"
        data["speaker_count"] = speaker_count or "auto"
        data["response_format"] = "verbose_json"

    try:
        with httpx.Client(timeout=TIMEOUT) as client:
            with path.open("rb") as f:
                files = {"file": (path.name, f, "application/octet-stream")}
                r = client.post(
                    f"{GATEWAY_URL}/v1/audio/transcriptions",
                    data=data,
                    files=files,
                )
    except httpx.RequestError as exc:
        return "", "", f"Gateway недоступен ({GATEWAY_URL}): {exc}"

    if r.status_code >= 400:
        try:
            err = r.json()
            return "", "", json.dumps(err, ensure_ascii=False, indent=2)
        except Exception:  # noqa: BLE001
            return "", "", f"HTTP {r.status_code}: {r.text[:800]}"

    try:
        payload = r.json()
    except Exception:  # noqa: BLE001
        return r.text, "", ""

    text = str(payload.get("text") or "")
    segments_md = _format_segments(payload)
    raw = json.dumps(payload, ensure_ascii=False, indent=2)
    return text, segments_md, raw


MODEL_CHOICES = fetch_models()

with gr.Blocks(title="audio-stt demo") as demo:
    gr.Markdown(
        f"""
# audio-stt demo
Простой стенд к **stt-gateway** (`{GATEWAY_URL}`).
Загрузите файл или запишите с микрофона → выберите модель → Transcribe.
"""
    )
    with gr.Row():
        with gr.Column():
            audio = gr.Audio(
                sources=["upload", "microphone"],
                type="filepath",
                label="Audio",
            )
            model = gr.Dropdown(
                choices=MODEL_CHOICES,
                value=MODEL_CHOICES[0],
                label="Model",
            )
            language = gr.Dropdown(
                choices=["ru", "en", "auto"],
                value="ru",
                label="Language",
            )
            with gr.Row():
                diarize = gr.Checkbox(
                    label="Diarize (для *+pyannote или вручную)",
                    value=False,
                )
                speaker_count = gr.Textbox(
                    value="auto",
                    label="speaker_count",
                    scale=1,
                )
            btn = gr.Button("Transcribe", variant="primary")
        with gr.Column():
            out_text = gr.Textbox(label="Text", lines=8)
            out_segments = gr.Textbox(label="Segments", lines=12)
            out_json = gr.Code(label="Raw JSON", language="json")

    btn.click(
        fn=transcribe,
        inputs=[audio, model, language, diarize, speaker_count],
        outputs=[out_text, out_segments, out_json],
    )


if __name__ == "__main__":
    demo.queue().launch(
        server_name="0.0.0.0",
        server_port=DEMO_PORT,
        share=False,
    )
