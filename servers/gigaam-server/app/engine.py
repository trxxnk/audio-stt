from __future__ import annotations

import contextlib
import gc
import io
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app import config
from stt_common.audio import SAMPLE_RATE, load_audio_16k_mono
from stt_common.errors import ModelNotLoaded
from stt_common.lifecycle import empty_cuda_cache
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


# Attributes on an onnx_asr graph that own InferenceSession objects.
_ONNX_ATTRS = (
    "asr",
    "resampler",
    "_model",
    "_encoder",
    "_decoder",
    "_joiner",
    "_preprocessor",
    "preprocessor",
    "_preprocessors",
)


def _is_onnx_session(obj: Any) -> bool:
    return type(obj).__name__ == "InferenceSession"


def release_onnx_sessions(root: Any) -> None:
    """Drop InferenceSession objects the loaded onnx_asr model holds.

    onnxruntime has no public close(); clearing the references the engine
    already keeps is what frees the session.
    """
    if root is None:
        return
    _release_onnx_obj(root, set(), 0)


def _release_onnx_obj(obj: Any, seen: set[int], depth: int) -> None:
    if obj is None or depth > 6:
        return
    ident = id(obj)
    if ident in seen:
        return
    seen.add(ident)
    if _is_onnx_session(obj) or isinstance(obj, (str, bytes, int, float, bool)):
        return
    if isinstance(obj, dict):
        for key, value in list(obj.items()):
            if _is_onnx_session(value):
                obj[key] = None
            else:
                _release_onnx_obj(value, seen, depth + 1)
        return
    if isinstance(obj, (list, tuple)):
        for value in obj:
            _release_onnx_obj(value, seen, depth + 1)
        return
    for name in _ONNX_ATTRS:
        if not hasattr(obj, name):
            continue
        child = getattr(obj, name)
        if _is_onnx_session(child):
            try:
                setattr(obj, name, None)
            except Exception:  # noqa: BLE001
                pass
            continue
        _release_onnx_obj(child, seen, depth + 1)


def _preload_ort_dlls(ort: Any) -> None:
    if config.GPU not in ("auto", "on") or not hasattr(ort, "preload_dlls"):
        return
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            ort.preload_dlls()
        except Exception as ex:  # noqa: BLE001
            print(f"[preload_dlls] {ex}")


def select_providers() -> list[str]:
    """Same provider choice load() uses. Does not raise if CUDA is missing."""
    import onnxruntime as ort

    _preload_ort_dlls(ort)
    available = [p for p in ort.get_available_providers() if "Tensorrt" not in p]
    prefer_gpu = config.GPU in ("auto", "on")
    if prefer_gpu and "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def configured_device() -> str:
    """cuda when GIGAAM_GPU=on, cpu when off. auto follows the provider probe."""
    gpu = (config.GPU or "auto").strip().lower()
    if gpu == "on":
        return "cuda"
    if gpu == "off":
        return "cpu"
    try:
        providers = select_providers()
    except Exception:  # noqa: BLE001
        return "cpu"
    if any("CUDA" in p for p in providers):
        return "cuda"
    return "cpu"


def _device_for(providers: list[str]) -> str:
    if any("CUDA" in p for p in providers):
        return "cuda"
    return "cpu"


class GigaamEngine:
    def __init__(self) -> None:
        self._model = None
        self.infer_lock = threading.Lock()
        self.device = configured_device()
        self.providers: list[str] = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if self.device.startswith("cuda")
            else ["CPUExecutionProvider"]
        )
        self.model_path = str(config.MODEL_PATH)

    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self._model is not None:
            return
        import onnx_asr

        path = ensure_gigaam_weights(Path(config.MODEL_PATH), config.MODEL_NAME)
        self.model_path = str(path)
        providers = select_providers()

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
        self.device = _device_for(self.providers)
        print(
            f"[*] GigaAM ready in {time.perf_counter() - t0:.1f}s "
            f"providers={self.providers} path={path}"
        )

    def release(self) -> None:
        """Drop the onnx_asr model and its InferenceSession objects."""
        model = self._model
        self._model = None
        release_onnx_sessions(model)
        gc.collect()
        if str(self.device).startswith("cuda"):
            empty_cuda_cache()

    def transcribe(self, raw: bytes, filename: str) -> TranscribeResult:
        with self.infer_lock:
            if self._model is None:
                raise ModelNotLoaded(config.MODEL_ID)
            return self._transcribe_loaded(raw, filename)

    def _transcribe_loaded(self, raw: bytes, filename: str) -> TranscribeResult:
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
