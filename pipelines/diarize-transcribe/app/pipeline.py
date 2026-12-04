from __future__ import annotations

import time
from typing import Any

import httpx

from app import align, clients, config
from stt_common.audio import SAMPLE_RATE, audio_to_wav_bytes, load_audio_16k_mono


async def run_pipeline(
    raw: bytes,
    filename: str,
    content_type: str,
    *,
    asr: str,
    language: str | None,
    speaker_count: str | int,
    strategy: str | None,
    want_words: bool,
) -> dict[str, Any]:
    strategy = (strategy or config.STRATEGY).strip().lower()
    asr_base = clients.asr_url_for(asr)
    t0 = time.perf_counter()

    async with httpx.AsyncClient(timeout=config.HTTP_TIMEOUT) as client:
        diar = await clients.diarize(
            client,
            raw,
            filename,
            content_type,
            speaker_count=speaker_count,
        )
        turns = list(diar.get("turns") or [])
        speakers = list(diar.get("speakers") or [])

        if strategy == "crop":
            result = await _crop_strategy(
                client,
                asr_base,
                raw,
                filename,
                language=language,
                turns=turns,
            )
        else:
            grains = ["segment"]
            if want_words:
                grains.append("word")
            asr_out = await clients.transcribe(
                client,
                asr_base,
                raw,
                filename,
                content_type,
                language=language,
                response_format="verbose_json",
                timestamp_granularities=grains,
            )
            segments = list(asr_out.get("segments") or [])
            words = list(asr_out.get("words") or [])
            segments, words = align.attach_speakers(segments, words, turns)
            result = {
                "text": asr_out.get("text") or "",
                "language": asr_out.get("language"),
                "duration": asr_out.get("duration") or diar.get("duration"),
                "segments": segments,
                "words": words if want_words else [],
            }

    elapsed = time.perf_counter() - t0
    return {
        "task": "transcribe",
        "text": result["text"],
        "language": result.get("language"),
        "duration": result.get("duration"),
        "segments": result.get("segments") or [],
        "words": result.get("words") or [],
        "speakers": speakers,
        "usage": {"seconds": round(elapsed, 3)},
        "pipeline": {
            "strategy": strategy,
            "asr": asr,
            "diarize_model": diar.get("model"),
        },
    }


async def _crop_strategy(
    client: httpx.AsyncClient,
    asr_base: str,
    raw: bytes,
    filename: str,
    *,
    language: str | None,
    turns: list[dict[str, Any]],
) -> dict[str, Any]:
    audio, duration = load_audio_16k_mono(raw, filename)
    segments: list[dict[str, Any]] = []
    parts: list[str] = []
    for i, turn in enumerate(turns):
        s = int(float(turn["start"]) * SAMPLE_RATE)
        e = int(float(turn["end"]) * SAMPLE_RATE)
        s = max(0, min(s, audio.shape[0]))
        e = max(s, min(e, audio.shape[0]))
        if e - s < int(0.2 * SAMPLE_RATE):
            continue
        chunk = audio[s:e]
        wav = audio_to_wav_bytes(chunk)
        out = await clients.transcribe(
            client,
            asr_base,
            wav,
            f"turn_{i}.wav",
            "audio/wav",
            language=language,
            response_format="json",
            timestamp_granularities=[],
        )
        text = str(out.get("text") or "").strip()
        if not text:
            continue
        parts.append(text)
        segments.append(
            {
                "id": len(segments),
                "start": float(turn["start"]),
                "end": float(turn["end"]),
                "text": text,
                "speaker": turn.get("speaker"),
            }
        )
    segments = align.merge_adjacent_same_speaker(segments)
    return {
        "text": " ".join(parts).strip(),
        "language": language or "ru",
        "duration": duration,
        "segments": segments,
        "words": [],
    }
