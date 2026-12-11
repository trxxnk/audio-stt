from __future__ import annotations

import app.compat  # noqa: F401  # before any torch / pyannote import

import gc
import os
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app import config
from stt_common.audio import load_audio_16k_mono, write_wav_16k_mono
from stt_common.errors import ModelNotLoaded
from stt_common.lifecycle import empty_cuda_cache
from stt_common.paths import ensure_dir


@dataclass
class DiarizeResult:
    turns: list[dict[str, Any]]
    speakers: list[dict[str, Any]]
    duration: float
    usage_seconds: float


def _pipeline_ready(path: Path) -> bool:
    if not path.is_dir():
        return False
    # config.yaml is present in pyannote pipeline snapshots
    return (path / "config.yaml").is_file() or any(path.glob("*.bin")) or any(
        path.glob("**/pytorch_model.bin")
    )


def ensure_pyannote_weights(path: Path, repo_id: str, token: str | None) -> Path:
    ensure_dir(path)
    if _pipeline_ready(path):
        print(f"[*] pyannote weights found: {path}")
        return path

    if not token:
        raise SystemExit(
            "[!] HF_TOKEN / HUGGINGFACE_TOKEN required to download pyannote "
            f"({repo_id}). Accept the model license on Hugging Face, then set the token."
        )

    from huggingface_hub import snapshot_download

    print(f"[*] Downloading pyannote '{repo_id}' → {path} (first run)...")
    t0 = time.perf_counter()
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(path),
        token=token,
    )
    print(f"[*] Download done in {time.perf_counter() - t0:.1f}s → {path}")
    return path


def configured_device() -> str:
    """Container env wins. Torch is only the fallback when PYANNOTE_DEVICE is unset."""
    explicit = config.DEVICE
    if explicit == "cpu":
        return "cpu"
    if explicit == "cuda" or explicit.startswith("cuda:"):
        return "cuda" if explicit == "cuda" else explicit
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:  # noqa: BLE001
        pass
    return "cpu"


def annotation_from_pipeline(output: Any) -> Any:
    """pyannote.audio 4.x returns DiarizeOutput; older pipelines return Annotation.

    DiarizeOutput has no ``itertracks`` — the Annotation lives on
    ``speaker_diarization`` (or ``exclusive_speaker_diarization``).
    """
    if hasattr(output, "itertracks"):
        return output
    for name in ("speaker_diarization", "exclusive_speaker_diarization"):
        annotation = getattr(output, name, None)
        if annotation is not None and hasattr(annotation, "itertracks"):
            return annotation
    raise TypeError(
        f"Unexpected diarization output type: {type(output).__name__}"
    )


class PyannoteEngine:
    def __init__(self) -> None:
        self._pipeline = None
        self.infer_lock = threading.Lock()
        self.device = configured_device()
        self.model_path = str(config.MODEL_PATH)

    def is_loaded(self) -> bool:
        return self._pipeline is not None

    def load(self) -> None:
        if self._pipeline is not None:
            return
        from pyannote.audio import Pipeline

        path = ensure_pyannote_weights(
            Path(config.MODEL_PATH),
            config.PIPELINE_ID,
            config.HF_TOKEN or None,
        )
        self.model_path = str(path)

        print(f"[*] Loading pyannote pipeline from {path}")
        t0 = time.perf_counter()
        # Prefer local snapshot; fall back to hub id if local layout needs hub resolve
        try:
            self._pipeline = Pipeline.from_pretrained(
                str(path),
                token=config.HF_TOKEN or None,
            )
        except Exception as ex:  # noqa: BLE001
            print(f"[warn] local load failed ({ex}); trying hub id {config.PIPELINE_ID}")
            if not config.HF_TOKEN:
                raise
            self._pipeline = Pipeline.from_pretrained(
                config.PIPELINE_ID,
                token=config.HF_TOKEN,
                cache_dir=str(path.parent),
            )
        if str(self.device).startswith("cuda"):
            try:
                import torch

                self._pipeline.to(torch.device(self.device))
            except Exception as ex:  # noqa: BLE001
                print(f"[warn] CUDA move skipped: {ex}")
                self.device = "cpu"
        print(f"[*] pyannote ready in {time.perf_counter() - t0:.1f}s")

    def release(self) -> None:
        """Drop the pipeline reference. Caller holds infer_lock."""
        self._pipeline = None
        gc.collect()
        if str(self.device).startswith("cuda"):
            empty_cuda_cache()

    def diarize(
        self,
        raw: bytes,
        filename: str,
        *,
        speaker_count: str | int = "auto",
    ) -> DiarizeResult:
        with self.infer_lock:
            if self._pipeline is None:
                raise ModelNotLoaded(config.MODEL_ID)
            return self._diarize_loaded(raw, filename, speaker_count=speaker_count)

    def _diarize_loaded(
        self,
        raw: bytes,
        filename: str,
        *,
        speaker_count: str | int = "auto",
    ) -> DiarizeResult:
        audio, duration = load_audio_16k_mono(raw, filename)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            write_wav_16k_mono(tmp_path, audio)
            t0 = time.perf_counter()
            kwargs: dict[str, Any] = {}
            if isinstance(speaker_count, int):
                kwargs["num_speakers"] = speaker_count
            try:
                output = self._pipeline(tmp_path, **kwargs)
            except TypeError:
                output = self._pipeline(tmp_path)
            annotation = annotation_from_pipeline(output)

            turns: list[dict[str, Any]] = []
            for turn, _, speaker in annotation.itertracks(yield_label=True):
                turns.append(
                    {
                        "start": float(turn.start),
                        "end": float(turn.end),
                        "speaker": str(speaker),
                    }
                )
            turns.sort(key=lambda t: t["start"])
            speakers = sorted({t["speaker"] for t in turns})
            return DiarizeResult(
                turns=turns,
                speakers=[{"id": s, "label": None} for s in speakers],
                duration=duration,
                usage_seconds=time.perf_counter() - t0,
            )
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


engine = PyannoteEngine()
