from __future__ import annotations

import contextlib
import io
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app import config
from stt_common.audio import SAMPLE_RATE, load_audio_16k_mono
from stt_common.paths import ensure_dir


@dataclass
class TranscribeResult:
    text: str
    language: str | None
    duration: float
    segments: list[dict[str, Any]]
    usage_seconds: float


def split_audio(
    audio: np.ndarray,
    max_samples: int,
    *,
    search_sec: float = 5.0,
    min_tail_sec: float = 1.0,
    win_ms: float = 25.0,
) -> list[tuple[int, int]]:
    n = audio.shape[0]
    if n <= max_samples:
        return [(0, n)]
    win = int(SAMPLE_RATE * win_ms / 1000)
    search_start_off = max_samples - int(SAMPLE_RATE * search_sec)
    min_tail = int(SAMPLE_RATE * min_tail_sec)
    cuts: list[tuple[int, int]] = []
    start = 0
    while start < n:
        end = min(start + max_samples, n)
        if end < n:
            tail_start = max(start + search_start_off, start + min_tail)
            best_i, best_e = end, float("inf")
            for i in range(tail_start, end - win, win):
                e = float(np.mean(audio[i : i + win] ** 2))
                if e < best_e:
                    best_e, best_i = e, i
            end = best_i
        cuts.append((start, end))
        start = end
    return cuts


# onnx_asr model name → Hugging Face repo (see onnx_asr.resolver.model_repos)
_GIGAAM_HF_REPOS = {
    "gigaam-v3-e2e-rnnt": "istupakov/gigaam-v3-onnx",
    "gigaam-v3-e2e-ctc": "istupakov/gigaam-v3-onnx",
    "gigaam-v3-rnnt": "istupakov/gigaam-v3-onnx",
    "gigaam-v3-ctc": "istupakov/gigaam-v3-onnx",
}


def _looks_populated(path: Path) -> bool:
    if not path.is_dir():
        return False
    # onnx_asr stores onnx/config files; any .onnx means already fetched
    return any(path.rglob("*.onnx"))


def ensure_gigaam_weights(path: Path, model_name: str) -> Path:
    """Download into path. onnx_asr sets offline=True if path exists — so we
    must snapshot ourselves when the folder is empty/incomplete (e.g. only README).
    """
    ensure_dir(path)
    if _looks_populated(path):
        print(f"[*] GigaAM weights found: {path}")
        return path

    repo = _GIGAAM_HF_REPOS.get(model_name, model_name)
    from huggingface_hub import snapshot_download

    print(f"[*] Downloading GigaAM '{model_name}' ({repo}) → {path} (first run)...")
    t0 = time.perf_counter()
    snapshot_download(repo_id=repo, local_dir=str(path))
    print(f"[*] Download done in {time.perf_counter() - t0:.1f}s → {path}")
    if not _looks_populated(path):
        raise SystemExit(f"[!] GigaAM download finished but no .onnx under {path}")
    return path


class GigaamEngine:
    def __init__(self) -> None:
        self._model = None
        self.providers: list[str] = ["CPUExecutionProvider"]
        self.model_path = str(config.MODEL_PATH)

    def load(self) -> None:
        import onnxruntime as ort
        import onnx_asr

        path = ensure_gigaam_weights(Path(config.MODEL_PATH), config.MODEL_NAME)
        self.model_path = str(path)

        if config.GPU in ("auto", "on") and hasattr(ort, "preload_dlls"):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                try:
                    ort.preload_dlls()
                except Exception as ex:  # noqa: BLE001
                    print(f"[preload_dlls] {ex}")

        available = [p for p in ort.get_available_providers() if "Tensorrt" not in p]
        prefer_gpu = config.GPU in ("auto", "on")
        if prefer_gpu and "CUDAExecutionProvider" in available:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        if config.GPU == "on" and "CUDAExecutionProvider" not in providers:
            raise SystemExit("GIGAAM_GPU=on but CUDAExecutionProvider unavailable")

        t0 = time.perf_counter()
        try:
            self._model = onnx_asr.load_model(
                config.MODEL_NAME,
                path=path,
                providers=providers,
            )
            self.providers = providers
        except Exception as ex:
            if config.GPU == "auto" and "CUDAExecutionProvider" in providers:
                print(f"[warn] CUDA failed ({ex}); fallback CPU")
                providers = ["CPUExecutionProvider"]
                self._model = onnx_asr.load_model(
                    config.MODEL_NAME,
                    path=path,
                    providers=providers,
                )
                self.providers = providers
            else:
                raise
        print(
            f"[*] GigaAM ready in {time.perf_counter() - t0:.1f}s "
            f"providers={self.providers} path={path}"
        )

    def transcribe(self, raw: bytes, filename: str) -> TranscribeResult:
        assert self._model is not None
        audio, duration = load_audio_16k_mono(raw, filename)
        max_samples = int(SAMPLE_RATE * config.MAX_CHUNK_SEC)
        cuts = split_audio(audio, max_samples)
        min_len = int(config.MIN_CHUNK_SEC * SAMPLE_RATE)

        t0 = time.perf_counter()
        segments: list[dict[str, Any]] = []
        parts: list[str] = []
        for i, (s, e) in enumerate(cuts):
            seg = audio[s:e]
            start_sec = s / SAMPLE_RATE
            end_sec = e / SAMPLE_RATE
            text = ""
            if seg.shape[0] >= min_len:
                t = self._model.recognize(seg, sample_rate=SAMPLE_RATE)
                if isinstance(t, list):
                    t = " ".join(t)
                text = str(t).strip()
            if text:
                parts.append(text)
            segments.append(
                {
                    "id": i,
                    "start": start_sec,
                    "end": end_sec,
                    "text": text,
                }
            )

        return TranscribeResult(
            text=" ".join(parts).strip(),
            language="ru",
            duration=duration,
            segments=segments,
            usage_seconds=time.perf_counter() - t0,
        )


engine = GigaamEngine()
