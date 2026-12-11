"""Gateway side of the model lifecycle contract.

Hub talks only to this process and does not understand shared weights. Each
catalog row has a hold. Load adds that hold and starts only the weight piles
that are not already resident. Unload drops the hold and frees a pile only
when no remaining hold still needs it. A pile left in memory with no hold
is an orphan and is unloaded. diarize-transcribe has no weights and is never
a load target.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any
from urllib.parse import quote

import httpx
from fastapi.responses import JSONResponse

from app import config
from app.catalog import MODELS, get_model
from stt_common.errors import api_error

# Catalog fields that are routing hints, not part of the public model card.
_HIDDEN = ("backend", "pipeline_asr", "default_strategy")

# Composite id → component ids. Load/unload touch these, not the pipeline.
COMPOSITE_COMPONENTS: dict[str, list[str]] = {
    "whisper-large-v3+pyannote": ["whisper-large-v3", "pyannote-diarization"],
    "gigaam-v3-e2e-rnnt+pyannote": ["gigaam-v3-e2e-rnnt", "pyannote-diarization"],
}

# Weight-bearing ids the gateway can proxy. pyannote is a component, not a
# standalone catalog row.
_UPSTREAM_MODELS = (
    "whisper-large-v3",
    "gigaam-v3-e2e-rnnt",
    "pyannote-diarization",
)

# Catalog ids the hub has asked to keep loaded. Process-local: a gateway
# restart starts empty, and reconcile unloads weights no hold still needs.
# Do not invent holds just because a model server still has weights resident.
_holds: set[str] = set()

# Resident enough to occupy (or be about to occupy) memory. ``unloading`` is
# already on its way out; ``error`` / ``unloaded`` have nothing to free.
_RESIDENT = frozenset({"loaded", "loading"})

_gate_loop: asyncio.AbstractEventLoop | None = None
_gate: asyncio.Lock | None = None

# A stopped server has no Docker alias, so the lookup is forwarded to host DNS.
# glibc holds one resolver lock for the whole query; repeating it on every poll
# makes the server that is actually up time out too. Remember the miss briefly.
_DOWN_HOLD_SEC = 2.0
_down_until: dict[str, float] = {}


def _remember_down(base: str) -> None:
    _down_until[base] = time.monotonic() + _DOWN_HOLD_SEC


def _skip_down(base: str) -> bool:
    return time.monotonic() < _down_until.get(base, 0.0)


def upstream_url(model_id: str) -> str | None:
    if model_id == "whisper-large-v3":
        return config.WHISPER_URL
    if model_id == "gigaam-v3-e2e-rnnt":
        return config.GIGAAM_URL
    if model_id == "pyannote-diarization":
        return config.PYANNOTE_URL
    return None


def _exc_text(exc: BaseException) -> str:
    """httpx timeouts stringify to "" — keep the class and URL in the UI.

    ``ConnectTimeout.request`` raises if the client never attached a request.
    """
    text = str(exc).strip()
    if text:
        return text
    url = None
    try:
        request = exc.request  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        request = None
    if request is not None:
        url = getattr(request, "url", None)
    name = exc.__class__.__name__
    return f"{name} {url}" if url else name


_UNREACHABLE = (
    "errno -2",
    "errno -3",
    "errno -5",
    "name resolution",
    "name or service not known",
    "no address associated",
    "temporary failure",
    "nodename nor servname",
)


def _unreachable(text: str) -> bool:
    low = text.lower()
    if any(mark in low for mark in _UNREACHABLE):
        return True
    return text.startswith(("ConnectTimeout", "ConnectError"))


def _unavailable(model_id: str, exc: BaseException) -> str:
    text = _exc_text(exc)
    if _unreachable(text):
        return f"{model_id} unavailable: сервер не запущен"
    return f"{model_id} unavailable: {text}"


def down_status(message: str) -> dict[str, Any]:
    return {
        "value": "error",
        "started_at": None,
        "ready_at": None,
        "error": message,
        "device": None,
    }


def normalize_status(raw: Any, *, fallback: str) -> dict[str, Any]:
    if not isinstance(raw, dict) or not raw.get("value"):
        return down_status(fallback)
    device = raw.get("device")
    if device is not None:
        device = str(device)
    return {
        "value": str(raw.get("value")),
        "started_at": raw.get("started_at"),
        "ready_at": raw.get("ready_at"),
        "error": raw.get("error"),
        "device": device,
    }


def aggregate_status(
    parts: list[dict[str, Any]],
    *,
    require_all: bool = False,
) -> dict[str, Any]:
    """Roll component states into one.

    Default matches the contract: loaded when any component is loaded.
    Diarization passes ``require_all``: the pipeline is loaded only when ASR
    and pyannote are both loaded. One live ASR model must not paint the
    pipeline row as ready while the other server is down.

    ``started_at`` / ``ready_at`` follow the youngest (latest) component.
    """
    values = [str(part.get("value") or "error") for part in parts]
    if require_all:
        if values and all(value == "loaded" for value in values):
            value = "loaded"
        elif any(value == "loading" for value in values):
            value = "loading"
        elif any(value == "unloading" for value in values):
            value = "unloading"
        elif any(value == "error" for value in values):
            value = "error"
        else:
            value = "unloaded"
    elif any(value == "loaded" for value in values):
        value = "loaded"
    elif any(value == "loading" for value in values):
        value = "loading"
    elif any(value == "unloading" for value in values):
        value = "unloading"
    elif values and all(value == "error" for value in values):
        value = "error"
    else:
        value = "unloaded"

    def youngest(key: str) -> float | None:
        nums = [
            part.get(key)
            for part in parts
            if isinstance(part.get(key), (int, float))
        ]
        return max(nums) if nums else None

    if value == "error":
        messages = [str(part.get("error")) for part in parts if part.get("error")]
        error: str | None = "; ".join(messages) if messages else "model error"
    else:
        error = None

    known = [
        str(part.get("device"))
        for part in parts
        if isinstance(part.get("device"), str) and part.get("device")
    ]
    if value == "loaded":
        loaded_devices = [
            str(part.get("device"))
            for part in parts
            if part.get("value") == "loaded" and isinstance(part.get("device"), str) and part.get("device")
        ]
        device = loaded_devices[0] if loaded_devices else (known[0] if known else None)
    elif value == "error" and not known:
        device = None
    else:
        device = known[0] if known else None

    return {
        "value": value,
        "started_at": youngest("started_at") if value in ("loading", "unloading") else None,
        "ready_at": youngest("ready_at") if value == "loaded" else None,
        "error": error,
        "device": device,
    }


def public_model(
    model: dict[str, Any],
    status: dict[str, Any],
    components: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    item = {key: value for key, value in model.items() if key not in _HIDDEN}
    item["status"] = status
    if components is not None:
        item["components"] = components
    return item


def _lifecycle_lock() -> asyncio.Lock:
    """One lock per running loop.

    Unit tests call ``asyncio.run`` more than once. An ``asyncio.Lock`` is
    bound to the loop that first waited on it, so a lock created at import
    would raise on the next test.
    """
    global _gate, _gate_loop
    loop = asyncio.get_running_loop()
    if _gate is None or _gate_loop is not loop:
        _gate = asyncio.Lock()
        _gate_loop = loop
    return _gate


def holds() -> frozenset[str]:
    """Catalog ids currently retaining their weight piles."""
    return frozenset(_holds)


def piles_needed() -> set[str]:
    """Weight piles retained by at least one catalog hold."""
    needed: set[str] = set()
    for model_id in _holds:
        for pile in targets_for(model_id) or []:
            needed.add(pile)
    return needed


def _resident(status: dict[str, Any] | None) -> bool:
    return str((status or {}).get("value") or "") in _RESIDENT


def status_for_hold(model_id: str, parts: list[dict[str, Any]]) -> dict[str, Any]:
    """Catalog row status follows the hold, not stray process memory.

    No hold means ``unloaded``, even when another row keeps the same ASR
    weights loaded. A held composite is loaded only when every component is.
    Device is kept so the monitor can still show which container this row uses.
    """
    if model_id not in _holds:
        device = next(
            (
                str(part["device"])
                for part in parts
                if isinstance(part.get("device"), str) and part.get("device")
            ),
            None,
        )
        return {
            "value": "unloaded",
            "started_at": None,
            "ready_at": None,
            "error": None,
            "device": device,
        }
    if model_id in COMPOSITE_COMPONENTS:
        return aggregate_status(parts, require_all=True)
    return parts[0] if parts else down_status(f"{model_id} unavailable")


def targets_for(model_id: str) -> list[str] | None:
    """Component ids to load/unload, or None when the id is unknown.

    Pipeline models expand to their components. The diarize-transcribe
    process is not included.
    """
    if model_id in COMPOSITE_COMPONENTS:
        return list(COMPOSITE_COMPONENTS[model_id])
    model = get_model(model_id)
    if model is None:
        return None
    if model.get("backend") == "pipeline":
        return None
    if upstream_url(model_id) is None:
        return None
    return [model_id]


async def _read_upstream(client: httpx.AsyncClient, model_id: str) -> dict[str, Any]:
    base = upstream_url(model_id)
    if not base:
        return down_status(f"{model_id} unavailable: no upstream")
    if _skip_down(base):
        return down_status(f"{model_id} unavailable: сервер не запущен")
    url = f"{base}/v1/models"
    try:
        response = await client.get(url)
    except Exception as exc:  # noqa: BLE001
        _remember_down(base)
        return down_status(_unavailable(model_id, exc))
    _down_until.pop(base, None)
    if response.status_code >= 400:
        return down_status(f"{model_id} unavailable: HTTP {response.status_code}")
    try:
        payload = response.json()
    except Exception:  # noqa: BLE001
        return down_status(f"{model_id} unavailable: response is not JSON")
    items = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        return down_status(f"{model_id} unavailable: malformed catalog")
    for item in items:
        if isinstance(item, dict) and item.get("id") == model_id:
            return normalize_status(item.get("status"), fallback=f"{model_id} unavailable: missing status")
    return down_status(f"{model_id} unavailable: not in upstream catalog")


async def fetch_status_map() -> dict[str, dict[str, Any]]:
    async with httpx.AsyncClient(timeout=config.CATALOG_TIMEOUT) as client:
        rows = await asyncio.gather(*(_read_upstream(client, model_id) for model_id in _UPSTREAM_MODELS))
    return dict(zip(_UPSTREAM_MODELS, rows, strict=True))


def _render_public(statuses: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for model in MODELS:
        model_id = str(model["id"])
        component_ids = COMPOSITE_COMPONENTS.get(model_id)
        if component_ids:
            components = [{"id": cid, "status": statuses[cid]} for cid in component_ids]
            status = status_for_hold(model_id, [row["status"] for row in components])
            out.append(public_model(model, status, components))
            continue
        upstream = statuses.get(model_id) or down_status(f"{model_id} unavailable")
        out.append(public_model(model, status_for_hold(model_id, [upstream]), None))
    return out


async def _drop_orphans(
    statuses: dict[str, dict[str, Any]],
) -> list[tuple[str, int, dict[str, Any]]]:
    """Unload piles that are resident but no hold needs them.

    Statuses are the ones the caller already fetched. Unloaded and error
    piles are skipped, so a catalog poll does not touch a quiet upstream.
    """
    needed = piles_needed()
    issued: list[tuple[str, int, dict[str, Any]]] = []
    for pile in _UPSTREAM_MODELS:
        if pile in needed or not _resident(statuses.get(pile)):
            continue
        code, body = await proxy_action(pile, "unload")
        issued.append((pile, code, body))
        _note_unload(statuses, pile, code, body)
    return issued


def _note_unload(
    statuses: dict[str, dict[str, Any]],
    pile: str,
    code: int,
    body: dict[str, Any],
) -> None:
    """Reflect an unload we just accepted so this response is not stale.

    A failed unload leaves the previous status in place, and the next catalog
    build tries again.
    """
    prev = statuses.get(pile) or {}
    device = prev.get("device")
    if code == 200:
        statuses[pile] = {
            "value": "unloaded",
            "started_at": None,
            "ready_at": None,
            "error": None,
            "device": device,
        }
        return
    if code != 202:
        return
    started = body.get("started_at") if isinstance(body, dict) else None
    statuses[pile] = {
        "value": "unloading",
        "started_at": started if isinstance(started, (int, float)) else None,
        "ready_at": None,
        "error": None,
        "device": device,
    }


async def reconcile_orphans() -> list[str]:
    """Drop weight piles no catalog hold needs.

    Used on gateway startup (holds are empty, so every resident pile is an
    orphan) and whenever the public catalog is built.
    """
    async with _lifecycle_lock():
        statuses = await fetch_status_map()
        issued = await _drop_orphans(statuses)
    return [pile for pile, _code, _body in issued]


async def build_public_models() -> list[dict[str, Any]]:
    async with _lifecycle_lock():
        statuses = await fetch_status_map()
        await _drop_orphans(statuses)
        return _render_public(statuses)


async def public_model_by_id(model_id: str) -> dict[str, Any] | None:
    model = get_model(model_id)
    if model is None:
        return None
    for item in await build_public_models():
        if item.get("id") == model["id"]:
            return item
    return None


async def proxy_action(model_id: str, action: str) -> tuple[int, dict[str, Any]]:
    base = upstream_url(model_id)
    if not base:
        return 404, {"error": {"message": f"Model not found: {model_id}", "code": "model_not_found", "param": "model"}}
    url = f"{base}/v1/models/{quote(model_id, safe='')}/{action}"
    try:
        async with httpx.AsyncClient(timeout=config.ACTION_TIMEOUT) as client:
            # Empty body. Device is not a request parameter.
            response = await client.post(url)
    except Exception as exc:  # noqa: BLE001
        return 503, {
            "error": {
                "message": _unavailable(model_id, exc),
                "type": "server_error",
                "code": "backend_unavailable",
            }
        }
    try:
        body = response.json()
    except Exception:  # noqa: BLE001
        body = {
            "error": {
                "message": response.text[:400],
                "type": "server_error",
                "code": "backend_unavailable",
            }
        }
    if not isinstance(body, dict):
        body = {
            "error": {
                "message": "invalid upstream response",
                "type": "server_error",
                "code": "backend_unavailable",
            }
        }
    return response.status_code, body


def merge_action(model_id: str, action: str, results: list[tuple[int, dict[str, Any]]]) -> JSONResponse:
    codes = [code for code, _body in results]
    if any(code >= 500 or code == 0 for code in codes):
        messages = []
        for code, body in results:
            err = body.get("error") if isinstance(body, dict) else None
            if isinstance(err, dict) and err.get("message"):
                messages.append(str(err["message"]))
            elif code >= 500:
                messages.append(f"HTTP {code}")
        detail = "; ".join(messages) or "upstream unavailable"
        return api_error(503, detail, code="backend_unavailable", err_type="server_error")
    if any(code == 404 for code in codes):
        return api_error(404, f"Model not found: {model_id}", code="model_not_found", param="model")
    if any(code == 202 for code in codes):
        started = [
            body.get("started_at")
            for _code, body in results
            if isinstance(body, dict) and isinstance(body.get("started_at"), (int, float))
        ]
        payload: dict[str, Any] = {
            "model": model_id,
            "state": "loading" if action == "load" else "unloading",
        }
        if started:
            payload["started_at"] = max(started)
        return JSONResponse(status_code=202, content=payload)
    if any(code == 409 for code in codes):
        return api_error(409, "Model is already loading", code="already_loading")
    if codes and all(code == 200 for code in codes):
        state = "loaded" if action == "load" else "unloaded"
        return JSONResponse(status_code=200, content={"model": model_id, "state": state})
    return api_error(
        502,
        f"Unexpected upstream status: {codes}",
        code="backend_unavailable",
        err_type="server_error",
    )


def _loading_result(pile: str, status: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    body: dict[str, Any] = {"model": pile, "state": "loading"}
    started = status.get("started_at")
    if isinstance(started, (int, float)):
        body["started_at"] = started
    return 202, body


async def _load_missing(
    piles: list[str],
    statuses: dict[str, dict[str, Any]],
) -> list[tuple[int, dict[str, Any]]]:
    """Start load only for piles that are not already loaded or loading."""
    pending: list[str] = []
    results: list[tuple[int, dict[str, Any]]] = []
    for pile in piles:
        status = statuses.get(pile) or {}
        value = str(status.get("value") or "")
        if value == "loaded":
            results.append((200, {"model": pile, "state": "loaded"}))
        elif value == "loading":
            results.append(_loading_result(pile, status))
        else:
            pending.append(pile)
    if pending:
        loaded = await asyncio.gather(*(proxy_action(pile, "load") for pile in pending))
        results.extend(loaded)
    return results


def _satisfied(action: str, model_id: str) -> JSONResponse:
    state = "loaded" if action == "load" else "unloaded"
    return JSONResponse(status_code=200, content={"model": model_id, "state": state})


async def perform(model_id: str, action: str) -> JSONResponse:
    targets = targets_for(model_id)
    if not targets:
        return api_error(404, f"Model not found: {model_id}", code="model_not_found", param="model")
    async with _lifecycle_lock():
        if action == "load":
            _holds.add(model_id)
            statuses = await fetch_status_map()
            results = await _load_missing(targets, statuses)
            if not results:
                return _satisfied(action, model_id)
            return merge_action(model_id, action, results)
        if action == "unload":
            _holds.discard(model_id)
            statuses = await fetch_status_map()
            issued = await _drop_orphans(statuses)
            relevant = [(code, body) for pile, code, body in issued if pile in targets]
            if not relevant:
                return _satisfied(action, model_id)
            return merge_action(model_id, action, relevant)
        results = list(await asyncio.gather(*(proxy_action(target, action) for target in targets)))
        return merge_action(model_id, action, results)
