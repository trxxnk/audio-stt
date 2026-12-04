from __future__ import annotations

from typing import Any
from urllib.parse import unquote

MODELS: list[dict[str, Any]] = [
    {
        "id": "whisper-large-v3",
        "object": "model",
        "created": 0,
        "owned_by": "whisper-server",
        "name": "Whisper Large V3 (faster-whisper)",
        "description": "File ASR, Russian default, segment/word timestamps.",
        "backend": "whisper",
        "input_modalities": [{"type": "audio"}],
        "output_modalities": [
            {
                "type": "transcription",
                "supported_parameters": {
                    "language": {"type": "enum", "values": ["ru", "en", "auto"]},
                    "prompt": {"type": "boolean"},
                    "temperature": {"type": "range", "min": 0, "max": 1},
                    "response_format": {
                        "type": "enum",
                        "values": ["json", "verbose_json", "text"],
                    },
                    "timestamp_granularities": {
                        "type": "array",
                        "items": {"type": "enum", "values": ["word", "segment"]},
                    },
                    "vad_filter": {"type": "boolean"},
                },
            }
        ],
    },
    {
        "id": "gigaam-v3-e2e-rnnt",
        "object": "model",
        "created": 0,
        "owned_by": "gigaam-server",
        "name": "GigaAM v3 E2E RNNT (ONNX)",
        "description": "File ASR via onnx_asr, chunked ~40s, segment timestamps.",
        "backend": "gigaam",
        "input_modalities": [{"type": "audio"}],
        "output_modalities": [
            {
                "type": "transcription",
                "supported_parameters": {
                    "language": {"type": "enum", "values": ["ru"]},
                    "response_format": {
                        "type": "enum",
                        "values": ["json", "verbose_json", "text"],
                    },
                    "timestamp_granularities": {
                        "type": "array",
                        "items": {"type": "enum", "values": ["segment"]},
                    },
                },
            }
        ],
    },
    {
        "id": "whisper-large-v3+pyannote",
        "object": "model",
        "created": 0,
        "owned_by": "stt-gateway",
        "name": "Whisper + pyannote diarization",
        "description": "Pipeline: whisper ASR + pyannote speakers.",
        "backend": "pipeline",
        "pipeline_asr": "whisper",
        "input_modalities": [{"type": "audio"}],
        "output_modalities": [
            {
                "type": "transcription",
                "supported_parameters": {
                    "language": {"type": "enum", "values": ["ru", "en", "auto"]},
                    "response_format": {
                        "type": "enum",
                        "values": ["verbose_json"],
                    },
                    "timestamp_granularities": {
                        "type": "array",
                        "items": {"type": "enum", "values": ["segment", "word"]},
                    },
                    "diarize": {"type": "boolean"},
                    "speaker_count": {
                        "type": "enum_or_range",
                        "values": ["auto"],
                        "min": 1,
                        "max": 8,
                    },
                },
            }
        ],
    },
    {
        "id": "gigaam-v3-e2e-rnnt+pyannote",
        "object": "model",
        "created": 0,
        "owned_by": "stt-gateway",
        "name": "GigaAM + pyannote diarization",
        "description": "Pipeline: gigaam ASR + pyannote (crop strategy recommended).",
        "backend": "pipeline",
        "pipeline_asr": "gigaam",
        "default_strategy": "crop",
        "input_modalities": [{"type": "audio"}],
        "output_modalities": [
            {
                "type": "transcription",
                "supported_parameters": {
                    "language": {"type": "enum", "values": ["ru"]},
                    "response_format": {
                        "type": "enum",
                        "values": ["verbose_json"],
                    },
                    "timestamp_granularities": {
                        "type": "array",
                        "items": {"type": "enum", "values": ["segment"]},
                    },
                    "diarize": {"type": "boolean"},
                    "speaker_count": {
                        "type": "enum_or_range",
                        "values": ["auto"],
                        "min": 1,
                        "max": 8,
                    },
                },
            }
        ],
    },
]


def get_model(model_id: str) -> dict[str, Any] | None:
    mid = unquote(model_id or "").strip()
    for m in MODELS:
        if m["id"] == mid:
            return m
    return None


def supported_params(model: dict[str, Any]) -> dict[str, Any]:
    mods = model.get("output_modalities") or []
    for mod in mods:
        if mod.get("type") == "transcription":
            return dict(mod.get("supported_parameters") or {})
    return {}
