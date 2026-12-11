"""Reference-counted weight holds. No model servers and no Docker."""

from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager
from typing import Any, Iterator
from unittest.mock import patch

from app import lifecycle

_PILES = (
    "whisper-large-v3",
    "gigaam-v3-e2e-rnnt",
    "pyannote-diarization",
)

WHISPER = "whisper-large-v3"
GIGAAM = "gigaam-v3-e2e-rnnt"
PYANNOTE = "pyannote-diarization"
WHISPER_DIAR = "whisper-large-v3+pyannote"
GIGAAM_DIAR = "gigaam-v3-e2e-rnnt+pyannote"


def _status(value: str, *, device: str = "cuda") -> dict[str, Any]:
    return {
        "value": value,
        "started_at": 1.0 if value in ("loading", "unloading") else None,
        "ready_at": 3.0 if value == "loaded" else None,
        "error": "upstream failed" if value == "error" else None,
        "device": device,
    }


class _Upstream:
    def __init__(self) -> None:
        self.state = {pile: "unloaded" for pile in _PILES}
        self.calls: list[tuple[str, str]] = []
        self.fail_unload = False

    async def fetch(self) -> dict[str, dict[str, Any]]:
        return {pile: _status(self.state[pile]) for pile in _PILES}

    async def proxy(self, model_id: str, action: str) -> tuple[int, dict[str, Any]]:
        self.calls.append((model_id, action))
        if action == "unload" and self.fail_unload:
            return 503, {"error": {"message": f"{model_id} unavailable: refused"}}
        if action == "load":
            self.state[model_id] = "loaded"
            return 200, {"model": model_id, "state": "loaded"}
        self.state[model_id] = "unloaded"
        return 200, {"model": model_id, "state": "unloaded"}


@contextmanager
def _world() -> Iterator[_Upstream]:
    upstream = _Upstream()
    lifecycle._holds.clear()
    with (
        patch("app.lifecycle.fetch_status_map", upstream.fetch),
        patch("app.lifecycle.proxy_action", upstream.proxy),
    ):
        try:
            yield upstream
        finally:
            lifecycle._holds.clear()


def _body(response: Any) -> dict[str, Any]:
    return json.loads(response.body)


async def _catalog() -> dict[str, dict[str, Any]]:
    rows = await lifecycle.build_public_models()
    return {row["id"]: row for row in rows}


def test_load_composite_leaves_bare_asr_unloaded() -> None:
    async def run(up: _Upstream) -> None:
        response = await lifecycle.perform(WHISPER_DIAR, "load")
        assert response.status_code == 200
        assert _body(response)["state"] == "loaded"
        assert up.calls == [(WHISPER, "load"), (PYANNOTE, "load")]
        assert lifecycle.holds() == frozenset({WHISPER_DIAR})
        assert lifecycle.piles_needed() == {WHISPER, PYANNOTE}

        up.calls.clear()
        again = await lifecycle.perform(WHISPER_DIAR, "load")
        assert again.status_code == 200
        assert up.calls == []

        catalog = await _catalog()
        assert catalog[WHISPER]["status"]["value"] == "unloaded"
        assert catalog[WHISPER_DIAR]["status"]["value"] == "loaded"
        assert [part["status"]["value"] for part in catalog[WHISPER_DIAR]["components"]] == [
            "loaded",
            "loaded",
        ]

    with _world() as upstream:
        asyncio.run(run(upstream))


def test_load_bare_reuses_weights_already_held_by_composite() -> None:
    async def run(up: _Upstream) -> None:
        await lifecycle.perform(WHISPER_DIAR, "load")
        up.calls.clear()
        response = await lifecycle.perform(WHISPER, "load")
        assert response.status_code == 200
        assert _body(response)["state"] == "loaded"
        assert up.calls == []
        catalog = await _catalog()
        assert catalog[WHISPER]["status"]["value"] == "loaded"
        assert catalog[WHISPER_DIAR]["status"]["value"] == "loaded"

    with _world() as upstream:
        asyncio.run(run(upstream))


def test_unload_bare_while_composite_held_keeps_asr() -> None:
    async def run(up: _Upstream) -> None:
        await lifecycle.perform(WHISPER_DIAR, "load")
        await lifecycle.perform(WHISPER, "load")
        up.calls.clear()
        response = await lifecycle.perform(WHISPER, "unload")
        assert response.status_code == 200
        assert _body(response)["state"] == "unloaded"
        assert up.calls == []
        assert up.state[WHISPER] == "loaded"
        assert up.state[PYANNOTE] == "loaded"
        catalog = await _catalog()
        assert catalog[WHISPER]["status"]["value"] == "unloaded"
        assert catalog[WHISPER_DIAR]["status"]["value"] == "loaded"
        assert catalog[WHISPER_DIAR]["components"][0]["status"]["value"] == "loaded"

    with _world() as upstream:
        asyncio.run(run(upstream))


def test_unload_composite_while_bare_held_frees_only_pyannote() -> None:
    async def run(up: _Upstream) -> None:
        await lifecycle.perform(WHISPER_DIAR, "load")
        await lifecycle.perform(WHISPER, "load")
        up.calls.clear()
        response = await lifecycle.perform(WHISPER_DIAR, "unload")
        assert response.status_code == 200
        assert _body(response)["state"] == "unloaded"
        assert up.calls == [(PYANNOTE, "unload")]
        assert up.state[WHISPER] == "loaded"
        assert up.state[PYANNOTE] == "unloaded"
        catalog = await _catalog()
        assert catalog[WHISPER]["status"]["value"] == "loaded"
        assert catalog[WHISPER_DIAR]["status"]["value"] == "unloaded"
        assert catalog[WHISPER_DIAR]["components"][0]["status"]["value"] == "loaded"
        assert catalog[WHISPER_DIAR]["components"][1]["status"]["value"] == "unloaded"

    with _world() as upstream:
        asyncio.run(run(upstream))


def test_unload_composite_alone_frees_asr_and_pyannote() -> None:
    async def run(up: _Upstream) -> None:
        await lifecycle.perform(WHISPER_DIAR, "load")
        up.calls.clear()
        response = await lifecycle.perform(WHISPER_DIAR, "unload")
        assert response.status_code == 200
        assert up.calls == [(WHISPER, "unload"), (PYANNOTE, "unload")]
        assert up.state[WHISPER] == "unloaded"
        assert up.state[PYANNOTE] == "unloaded"
        assert lifecycle.holds() == frozenset()
        catalog = await _catalog()
        assert catalog[WHISPER]["status"]["value"] == "unloaded"
        assert catalog[WHISPER_DIAR]["status"]["value"] == "unloaded"

    with _world() as upstream:
        asyncio.run(run(upstream))


def test_two_composites_share_pyannote() -> None:
    async def run(up: _Upstream) -> None:
        await lifecycle.perform(WHISPER_DIAR, "load")
        await lifecycle.perform(GIGAAM_DIAR, "load")
        assert up.calls.count((PYANNOTE, "load")) == 1
        assert (GIGAAM, "load") in up.calls
        up.calls.clear()

        response = await lifecycle.perform(WHISPER_DIAR, "unload")
        assert response.status_code == 200
        assert up.calls == [(WHISPER, "unload")]
        assert up.state[PYANNOTE] == "loaded"
        assert up.state[GIGAAM] == "loaded"
        catalog = await _catalog()
        assert catalog[WHISPER_DIAR]["status"]["value"] == "unloaded"
        assert catalog[GIGAAM_DIAR]["status"]["value"] == "loaded"
        assert catalog[GIGAAM_DIAR]["components"][1]["status"]["value"] == "loaded"

        up.calls.clear()
        await lifecycle.perform(GIGAAM_DIAR, "unload")
        assert up.calls == [(GIGAAM, "unload"), (PYANNOTE, "unload")]
        assert lifecycle.holds() == frozenset()
        assert up.state[PYANNOTE] == "unloaded"

    with _world() as upstream:
        asyncio.run(run(upstream))


def test_orphan_pyannote_with_zero_holds_is_unloaded() -> None:
    async def run(up: _Upstream) -> None:
        up.state[PYANNOTE] = "loaded"
        catalog = await _catalog()
        assert up.calls == [(PYANNOTE, "unload")]
        assert lifecycle.holds() == frozenset()
        assert up.state[PYANNOTE] == "unloaded"
        assert catalog[WHISPER_DIAR]["components"][1]["status"]["value"] == "unloaded"
        assert catalog[WHISPER_DIAR]["status"]["value"] == "unloaded"
        up.calls.clear()
        await _catalog()
        assert up.calls == []

    with _world() as upstream:
        asyncio.run(run(upstream))


def test_restart_unloads_resident_weights_without_inventing_holds() -> None:
    async def run(up: _Upstream) -> None:
        for pile in _PILES:
            up.state[pile] = "loaded"
        dropped = await lifecycle.reconcile_orphans()
        assert dropped == list(_PILES)
        assert lifecycle.holds() == frozenset()
        assert all(up.state[pile] == "unloaded" for pile in _PILES)
        catalog = await _catalog()
        assert catalog[WHISPER]["status"]["value"] == "unloaded"
        assert catalog[GIGAAM]["status"]["value"] == "unloaded"
        assert lifecycle.holds() == frozenset()

    with _world() as upstream:
        asyncio.run(run(upstream))


def test_load_skips_a_component_that_is_already_loading() -> None:
    async def run(up: _Upstream) -> None:
        up.state[PYANNOTE] = "loading"
        response = await lifecycle.perform(WHISPER_DIAR, "load")
        assert response.status_code == 202
        assert _body(response)["state"] == "loading"
        assert up.calls == [(WHISPER, "load")]
        catalog = await _catalog()
        assert catalog[WHISPER]["status"]["value"] == "unloaded"
        assert catalog[WHISPER_DIAR]["status"]["value"] == "loading"
        assert catalog[WHISPER_DIAR]["components"][1]["status"]["value"] == "loading"

    with _world() as upstream:
        asyncio.run(run(upstream))


def test_held_composite_is_loaded_only_when_every_component_is() -> None:
    async def run(up: _Upstream) -> None:
        lifecycle._holds.add(WHISPER_DIAR)
        up.state[WHISPER] = "loaded"
        catalog = await _catalog()
        assert catalog[WHISPER_DIAR]["status"]["value"] == "unloaded"
        assert catalog[WHISPER]["status"]["value"] == "unloaded"
        assert catalog[WHISPER_DIAR]["components"][0]["status"]["value"] == "loaded"
        assert up.calls == []

        up.state[PYANNOTE] = "error"
        catalog = await _catalog()
        assert catalog[WHISPER_DIAR]["status"]["value"] == "error"
        assert "upstream failed" in catalog[WHISPER_DIAR]["status"]["error"]
        assert up.calls == []

    with _world() as upstream:
        asyncio.run(run(upstream))


def test_orphan_unload_is_retried_when_upstream_refuses() -> None:
    async def run(up: _Upstream) -> None:
        up.state[PYANNOTE] = "loaded"
        up.fail_unload = True
        catalog = await _catalog()
        assert up.calls == [(PYANNOTE, "unload")]
        assert up.state[PYANNOTE] == "loaded"
        assert catalog[WHISPER_DIAR]["components"][1]["status"]["value"] == "loaded"
        up.calls.clear()
        up.fail_unload = False
        catalog = await _catalog()
        assert up.calls == [(PYANNOTE, "unload")]
        assert catalog[WHISPER_DIAR]["components"][1]["status"]["value"] == "unloaded"

    with _world() as upstream:
        asyncio.run(run(upstream))


def load_tests(loader, tests, pattern):
    import sys

    import tests as tests_pkg

    return tests_pkg.load_function_tests(loader, tests, pattern, sys.modules[__name__])
