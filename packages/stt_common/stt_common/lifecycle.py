"""In-process weight lifecycle for one model id.

Load and unload are serialized. Unload takes the same lock inference holds,
so weights are not dropped under an in-flight request. ``status.device`` is
the device the process was configured with; the HTTP body cannot change it.
"""

from __future__ import annotations

import gc
import threading
import time
from typing import Any
from urllib.parse import unquote

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from stt_common.errors import ModelNotLoaded, api_error

__all__ = [
    "ModelNotLoaded",
    "WeightSlot",
    "empty_cuda_cache",
    "mount_lifecycle",
    "unavailable_response",
]


def cuda_reserved_mb() -> float | None:
    """MiB this process still holds via torch.

    None until CUDA has been initialized. CTranslate2 and ONNX allocations
    are not in this pool; the hub leaves that remainder as system memory.
    """
    try:
        import torch
    except Exception:  # noqa: BLE001
        return None
    try:
        if not torch.cuda.is_initialized():
            return None
        total = 0
        for index in range(torch.cuda.device_count()):
            total += int(torch.cuda.memory_reserved(index))
    except Exception:  # noqa: BLE001
        return None
    if total <= 0:
        return 0.0
    return round(total / (1024 * 1024), 1)


def empty_cuda_cache() -> None:
    """Free cached CUDA blocks when this process actually has a GPU."""
    try:
        import torch
    except Exception:  # noqa: BLE001
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        return


class WeightSlot:
    """State machine for a single model kept inside one process."""

    def __init__(self, *, model_id: str, owned_by: str, engine: Any) -> None:
        self.model_id = model_id
        self.owned_by = owned_by
        self.engine = engine
        self._mu = threading.Lock()
        self._op = threading.Lock()
        loaded = bool(engine.is_loaded())
        self._state = "loaded" if loaded else "unloaded"
        self._started_at: float | None = None
        self._ready_at: float | None = time.time() if loaded else None
        self._error: str | None = None
        self._gen = 0

    def matches(self, model_id: str) -> bool:
        return unquote(model_id or "").strip() == self.model_id

    def status(self) -> dict[str, Any]:
        with self._mu:
            return {
                "value": self._state,
                "started_at": self._started_at,
                "ready_at": self._ready_at,
                "error": self._error,
                "device": self._device(),
            }

    def card(self) -> dict[str, Any]:
        return {
            "id": self.model_id,
            "object": "model",
            "owned_by": self.owned_by,
            "status": self.status(),
        }

    def load_blocking(self, timeout: float = 3600.0) -> None:
        """Used by PRELOAD=true. Waits until the background load settles."""
        code, _body = self.start_load()
        if code == 200:
            return
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self._mu:
                if self._state == "loaded":
                    return
                if self._state == "error":
                    raise RuntimeError(self._error or "load failed")
            time.sleep(0.05)
        raise TimeoutError(f"{self.model_id} load timed out")

    def start_load(self) -> tuple[int, dict[str, Any]]:
        with self._mu:
            if self._state == "loaded":
                return 200, {"model": self.model_id, "state": "loaded"}
            if self._state == "loading":
                return 409, {"error": {"code": "already_loading"}}
            self._gen += 1
            gen = self._gen
            self._state = "loading"
            self._started_at = time.time()
            self._error = None
            started = self._started_at
        threading.Thread(
            target=self._load_worker,
            args=(gen,),
            name=f"load-{self.model_id}",
            daemon=True,
        ).start()
        return 202, {"model": self.model_id, "state": "loading", "started_at": started}

    def start_unload(self) -> tuple[int, dict[str, Any]]:
        with self._mu:
            if self._state == "unloaded":
                return 200, {"model": self.model_id, "state": "unloaded"}
            if self._state == "unloading":
                return 202, {"model": self.model_id, "state": "unloading"}
            was_loading = self._state == "loading"
            infer_busy = self.engine.infer_lock.locked()
            self._gen += 1
            gen = self._gen
            self._state = "unloading"
            self._started_at = time.time()
            self._error = None

        if was_loading or infer_busy:
            self._spawn_unload(gen)
            return 202, {"model": self.model_id, "state": "unloading"}

        if self._unload_now(gen):
            return 200, {"model": self.model_id, "state": "unloaded"}

        with self._mu:
            if self._gen != gen or self._state != "unloading":
                if self._state == "unloaded":
                    return 200, {"model": self.model_id, "state": "unloaded"}
                return 202, {"model": self.model_id, "state": self._state}
        self._spawn_unload(gen)
        return 202, {"model": self.model_id, "state": "unloading"}

    def _device(self) -> str:
        device = getattr(self.engine, "device", None)
        text = "" if device is None else str(device).strip()
        return text or "cpu"

    def _load_worker(self, gen: int) -> None:
        with self._op:
            with self._mu:
                if gen != self._gen:
                    return
            try:
                self.engine.load()
            except BaseException as exc:  # noqa: BLE001
                if isinstance(exc, KeyboardInterrupt):
                    raise
                self._fail(gen, exc)
                return
            with self._mu:
                if gen != self._gen:
                    return
                self._state = "loaded"
                self._ready_at = time.time()
                self._started_at = None
                self._error = None

    def _spawn_unload(self, gen: int) -> None:
        threading.Thread(
            target=self._unload_worker,
            args=(gen,),
            name=f"unload-{self.model_id}",
            daemon=True,
        ).start()

    def _unload_worker(self, gen: int) -> None:
        # Operation lock first, inference lock second. Load never takes the
        # inference lock, so this cannot deadlock with engine.load().
        with self._op:
            with self.engine.infer_lock:
                self._finish_unload(gen)

    def _unload_now(self, gen: int) -> bool:
        if not self._op.acquire(blocking=False):
            return False
        try:
            if not self.engine.infer_lock.acquire(blocking=False):
                return False
            try:
                return self._finish_unload(gen)
            finally:
                self.engine.infer_lock.release()
        finally:
            self._op.release()

    def _finish_unload(self, gen: int) -> bool:
        with self._mu:
            if gen != self._gen:
                return False
        try:
            self.engine.release()
            gc.collect()
            if str(getattr(self.engine, "device", "")).startswith("cuda"):
                empty_cuda_cache()
        except BaseException as exc:  # noqa: BLE001
            if isinstance(exc, KeyboardInterrupt):
                raise
            self._fail(gen, exc)
            return False
        with self._mu:
            if gen != self._gen:
                return False
            self._state = "unloaded"
            self._ready_at = None
            self._started_at = None
            self._error = None
        return True

    def _fail(self, gen: int, exc: BaseException) -> None:
        message = str(exc).strip() or exc.__class__.__name__
        with self._mu:
            if gen != self._gen:
                return
            self._state = "error"
            self._error = message
            self._started_at = None


def unavailable_response(slot: WeightSlot, model: str | None) -> JSONResponse | None:
    """409 when weights are not resident. Does not load them."""
    if model is not None and str(model).strip() and not slot.matches(str(model)):
        return api_error(
            404,
            f"Model not found: {model}",
            code="model_not_found",
            param="model",
        )
    if not slot.engine.is_loaded():
        return api_error(
            409,
            "Model is not loaded",
            code="model_not_loaded",
            param="model",
        )
    return None


def mount_lifecycle(app: FastAPI, slot: WeightSlot) -> None:
    """GET /v1/models and POST load/unload. Body is ignored; device is fixed."""

    @app.post("/v1/models/{model_id:path}/load")
    def load_model(model_id: str) -> Any:
        if not slot.matches(model_id):
            return api_error(
                404,
                f"Model not found: {model_id}",
                code="model_not_found",
                param="model",
            )
        code, body = slot.start_load()
        if code == 409:
            return api_error(409, "Model is already loading", code="already_loading")
        return JSONResponse(status_code=code, content=body)

    @app.post("/v1/models/{model_id:path}/unload")
    def unload_model(model_id: str) -> Any:
        if not slot.matches(model_id):
            return api_error(
                404,
                f"Model not found: {model_id}",
                code="model_not_found",
                param="model",
            )
        code, body = slot.start_unload()
        return JSONResponse(status_code=code, content=body)

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        return {"object": "list", "data": [slot.card()]}

    @app.get("/v1/models/{model_id:path}")
    def get_model(model_id: str) -> Any:
        if not slot.matches(model_id):
            return api_error(
                404,
                f"Model not found: {model_id}",
                code="model_not_found",
                param="model",
            )
        return slot.card()
