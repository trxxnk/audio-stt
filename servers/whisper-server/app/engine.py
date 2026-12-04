from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app import config
from stt_common.audio import SAMPLE_RATE, load_audio_16k_mono
from stt_common.paths import ensure_dir

_REQUIRED = ("model.bin", "config.json", "tokenizer.json")


@dataclass
class TranscribeResult:
    text: str
    language: str | None
    duration: float
    segments: list[dict[str, Any]]
    words: list[dict[str, Any]]
    usage_seconds: float


def _is_complete(path: Path) -> bool:
    return path.is_dir() and all((path / name).is_file() for name in _REQUIRED)


def ensure_whisper_weights(path: Path, model_size: str) -> Path:
    """Download CTranslate2 Whisper into path on first run if incomplete."""
    ensure_dir(path)
    if _is_complete(path):
        print(f"[*] Whisper weights found: {path}")
        return path

    from faster_whisper.utils import download_model

    print(f"[*] Downloading Whisper '{model_size}' → {path} (first run)...")
    t0 = time.perf_counter()
    downloaded = download_model(model_size, output_dir=str(path))
    out = Path(downloaded)
    if not _is_complete(out):
        # Some hub layouts nest files; accept returned path if it has model.bin
        if _is_complete(path):
            out = path
        else:
            raise SystemExit(
                f"[!] Download finished but model files missing in {path} / {out}. "
                f"Need: {', '.join(_REQUIRED)}"
            )
    print(f"[*] Download done in {time.perf_counter() - t0:.1f}s → {out}")
    return out if _is_complete(out) else path


def _pick_device_and_compute() -> tuple[str, str]:
    device = config.DEVICE
    compute = config.COMPUTE_TYPE

    cuda_ok = False
    if device in ("auto", "cuda"):
        try:
            import ctranslate2

            cuda_ok = ctranslate2.get_cuda_device_count() > 0
        except Exception:  # noqa: BLE001
            cuda_ok = False

    if device == "auto":
        device = "cuda" if cuda_ok else "cpu"
    elif device == "cuda" and not cuda_ok:
        print("[warn] WHISPER_DEVICE=cuda but CUDA unavailable; using cpu")
        device = "cpu"

    if compute == "auto":
        compute = "float16" if device == "cuda" else "int8"
    return device, compute


class WhisperEngine:
    def __init__(self) -> None:
        self._model = None
        self.device = "cpu"
        self.compute_type = "int8"
        self.model_path = str(config.MODEL_PATH)

    def load(self) -> None:
        from faster_whisper import WhisperModel

        path = ensure_whisper_weights(Path(config.MODEL_PATH), config.MODEL_SIZE)
        self.model_path = str(path)
        self.device, self.compute_type = _pick_device_and_compute()

        print(f"[*] Loading Whisper from {path} ({self.device}/{self.compute_type})")
        t0 = time.perf_counter()
        self._model = WhisperModel(
            str(path),
            device=self.device,
            compute_type=self.compute_type,
        )
        print(f"[*] Whisper ready in {time.perf_counter() - t0:.1f}s")

    def transcribe(
        self,
        raw: bytes,
        filename: str,
        *,
        language: str | None,
        temperature: float | None,
        vad_filter: bool,
        word_timestamps: bool,
    ) -> TranscribeResult:
        assert self._model is not None
        # Decode ourselves: PyAV 19 on some platforms rejects faster-whisper's
        # av.open(..., metadata_errors=...) kwarg.
        audio, duration = load_audio_16k_mono(raw, filename)
        lang = language or config.DEFAULT_LANGUAGE
        t0 = time.perf_counter()
        segments_iter, info = self._model.transcribe(
            audio,
            language=None if (not lang or lang == "auto") else lang,
            beam_size=config.BEAM_SIZE,
            vad_filter=vad_filter,
            temperature=0.0 if temperature is None else temperature,
            word_timestamps=word_timestamps,
        )
        segments: list[dict[str, Any]] = []
        words: list[dict[str, Any]] = []
        parts: list[str] = []
        for i, seg in enumerate(segments_iter):
            text = (seg.text or "").strip()
            parts.append(text)
            segments.append(
                {
                    "id": i,
                    "start": float(seg.start),
                    "end": float(seg.end),
                    "text": text,
                }
            )
            if word_timestamps and getattr(seg, "words", None):
                for w in seg.words:
                    words.append(
                        {
                            "word": (w.word or "").strip(),
                            "start": float(w.start),
                            "end": float(w.end),
                        }
                    )
        text = " ".join(p for p in parts if p).strip()
        detected = getattr(info, "language", lang)
        info_duration = float(getattr(info, "duration", 0.0) or 0.0)
        return TranscribeResult(
            text=text,
            language=detected,
            duration=info_duration or duration or (len(audio) / SAMPLE_RATE),
            segments=segments,
            words=words,
            usage_seconds=time.perf_counter() - t0,
        )


engine = WhisperEngine()
