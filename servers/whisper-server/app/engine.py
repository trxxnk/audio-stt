from __future__ import annotations

import gc
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app import config
from stt_common.audio import SAMPLE_RATE, load_audio_16k_mono
from stt_common.errors import ModelNotLoaded
from stt_common.lifecycle import empty_cuda_cache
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
    """Trust WHISPER_DEVICE. Counting CUDA devices here initializes the driver."""
    device = config.DEVICE
    compute = config.COMPUTE_TYPE
    if device == "auto":
        cuda_ok = False
        try:
            import ctranslate2

            cuda_ok = ctranslate2.get_cuda_device_count() > 0
        except Exception:  # noqa: BLE001
            cuda_ok = False
        device = "cuda" if cuda_ok else "cpu"
    if compute == "auto":
        compute = "float16" if str(device).startswith("cuda") else "int8"
    return device, compute


class WhisperEngine:
    def __init__(self) -> None:
        self._model = None
        self.infer_lock = threading.Lock()
        # Device is fixed for the life of the process (WHISPER_DEVICE / image).
        self.device, self.compute_type = _pick_device_and_compute()
        self.model_path = str(config.MODEL_PATH)

    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self._model is not None:
            return
        from faster_whisper import WhisperModel

        path = ensure_whisper_weights(Path(config.MODEL_PATH), config.MODEL_SIZE)
        self.model_path = str(path)

        print(f"[*] Loading Whisper from {path} ({self.device}/{self.compute_type})")
        t0 = time.perf_counter()
        self._model = WhisperModel(
            str(path),
            device=self.device,
            compute_type=self.compute_type,
        )
        print(f"[*] Whisper ready in {time.perf_counter() - t0:.1f}s")

    def release(self) -> None:
        """Drop the weight reference. Caller holds infer_lock."""
        self._model = None
        gc.collect()
        if str(self.device).startswith("cuda"):
            empty_cuda_cache()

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
        with self.infer_lock:
            if self._model is None:
                raise ModelNotLoaded(config.MODEL_ID)
            return self._transcribe_loaded(
                raw,
                filename,
                language=language,
                temperature=temperature,
                vad_filter=vad_filter,
                word_timestamps=word_timestamps,
            )

    def _transcribe_loaded(
        self,
        raw: bytes,
        filename: str,
        *,
        language: str | None,
        temperature: float | None,
        vad_filter: bool,
        word_timestamps: bool,
    ) -> TranscribeResult:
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
