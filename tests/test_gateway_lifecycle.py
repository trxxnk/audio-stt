"""Gateway catalog status and load/unload proxy. No upstream processes."""

from __future__ import annotations

import asyncio
import sys
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from app import config
from app.lifecycle import (
    aggregate_status,
    down_status,
    merge_action,
    proxy_action,
    targets_for,
)
from app.main import app


def _status(value: str, *, device: str | None, started_at: float | None = None, ready_at: float | None = None, error: str | None = None) -> dict:
    return {
        "value": value,
        "started_at": started_at,
        "ready_at": ready_at,
        "error": error,
        "device": device,
    }


def test_aggregate_follows_contract() -> None:
    loaded = aggregate_status(
        [
            _status("loaded", device="cuda", ready_at=10),
            _status("unloaded", device="cuda"),
        ]
    )
    assert loaded["value"] == "loaded"
    assert loaded["device"] == "cuda"
    assert loaded["ready_at"] == 10
    assert loaded["error"] is None

    loading = aggregate_status(
        [
            _status("loading", device="cpu", started_at=5),
            _status("unloaded", device="cpu"),
        ]
    )
    assert loading["value"] == "loading"
    assert loading["started_at"] == 5
    assert loading["device"] == "cpu"

    youngest = aggregate_status(
        [
            _status("loading", device="cpu", started_at=5),
            _status("loading", device="cpu", started_at=9),
        ]
    )
    assert youngest["started_at"] == 9

    ready = aggregate_status(
        [
            _status("loaded", device="cuda", ready_at=4),
            _status("loaded", device="cuda", ready_at=8),
        ]
    )
    assert ready["value"] == "loaded"
    assert ready["ready_at"] == 8

    unloading = aggregate_status(
        [
            _status("unloading", device="cpu", started_at=3),
            _status("unloaded", device="cpu"),
        ]
    )
    assert unloading["value"] == "unloading"

    failed = aggregate_status(
        [
            down_status("whisper down"),
            down_status("pyannote down"),
        ]
    )
    assert failed["value"] == "error"
    assert failed["device"] is None
    assert "whisper down" in failed["error"]
    assert "pyannote down" in failed["error"]

    mixed = aggregate_status(
        [
            _status("loaded", device="cuda", ready_at=2),
            down_status("pyannote down"),
        ]
    )
    assert mixed["value"] == "loaded"
    assert mixed["device"] == "cuda"

    pipeline = aggregate_status(
        [
            _status("loaded", device="cuda", ready_at=2),
            down_status("pyannote down"),
        ],
        require_all=True,
    )
    assert pipeline["value"] == "error"
    assert "pyannote down" in pipeline["error"]


def test_targets_skip_pipeline() -> None:
    assert targets_for("whisper-large-v3+pyannote") == [
        "whisper-large-v3",
        "pyannote-diarization",
    ]
    assert targets_for("gigaam-v3-e2e-rnnt+pyannote") == [
        "gigaam-v3-e2e-rnnt",
        "pyannote-diarization",
    ]
    assert targets_for("whisper-large-v3") == ["whisper-large-v3"]
    assert targets_for("pyannote-diarization") is None
    assert targets_for("nope") is None
    urls = [config.WHISPER_URL, config.GIGAAM_URL, config.PYANNOTE_URL]
    assert config.PIPELINE_URL not in urls
    assert all(config.PIPELINE_URL not in url for url in urls)


def test_merge_action_codes() -> None:
    both_ok = merge_action(
        "whisper-large-v3+pyannote",
        "load",
        [(200, {"state": "loaded"}), (200, {"state": "loaded"})],
    )
    assert both_ok.status_code == 200
    assert both_ok.body
    import json

    assert json.loads(both_ok.body)["state"] == "loaded"

    started = merge_action(
        "whisper-large-v3+pyannote",
        "load",
        [
            (200, {"state": "loaded"}),
            (202, {"state": "loading", "started_at": 4}),
        ],
    )
    assert started.status_code == 202
    body = json.loads(started.body)
    assert body["state"] == "loading"
    assert body["started_at"] == 4

    busy = merge_action("whisper-large-v3", "load", [(409, {"error": {"code": "already_loading"}})])
    assert busy.status_code == 409
    assert json.loads(busy.body)["error"]["code"] == "already_loading"

    down = merge_action(
        "gigaam-v3-e2e-rnnt",
        "unload",
        [(503, {"error": {"message": "gigaam unavailable: refused"}})],
    )
    assert down.status_code == 503


def test_proxy_posts_empty_body() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = request.content
        return httpx.Response(202, json={"model": "whisper-large-v3", "state": "loading", "started_at": 1.5})

    transport = httpx.MockTransport(handler)
    real = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = transport
        return real(*args, **kwargs)

    with patch("app.lifecycle.httpx.AsyncClient", factory):
        code, body = asyncio.run(proxy_action("whisper-large-v3", "load"))
    assert code == 202
    assert body["state"] == "loading"
    assert seen["body"] == b""
    assert seen["url"].endswith("/v1/models/whisper-large-v3/load")
    assert "device" not in seen["url"]


def test_upstream_timeout_names_the_failure() -> None:
    from app import lifecycle
    from app.lifecycle import _read_upstream

    lifecycle._down_until.clear()
    calls = {"n": 0}

    class _Client:
        async def get(self, url: str):
            calls["n"] += 1
            raise httpx.ConnectTimeout("")

    try:
        status = asyncio.run(_read_upstream(_Client(), "whisper-large-v3"))  # type: ignore[arg-type]
        assert status["value"] == "error"
        assert status["error"].endswith("сервер не запущен")
        again = asyncio.run(_read_upstream(_Client(), "whisper-large-v3"))  # type: ignore[arg-type]
        assert again["error"].endswith("сервер не запущен")
        assert calls["n"] == 1
    finally:
        lifecycle._down_until.clear()


def test_upstream_down_status() -> None:
    from app.lifecycle import _read_upstream

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="down")

    transport = httpx.MockTransport(handler)

    async def run() -> dict:
        async with httpx.AsyncClient(transport=transport) as client:
            return await _read_upstream(client, "gigaam-v3-e2e-rnnt")

    status = asyncio.run(run())
    assert status["value"] == "error"
    assert status["device"] is None
    assert status["error"]


def test_catalog_fills_status_and_components() -> None:
    from app import lifecycle

    lifecycle._holds.clear()
    calls: list[tuple[str, str]] = []

    async def fake_map() -> dict:
        return {
            "whisper-large-v3": _status("loaded", device="cuda", ready_at=11),
            "gigaam-v3-e2e-rnnt": _status("unloaded", device="cpu"),
            "pyannote-diarization": down_status("pyannote-server unavailable: refused"),
        }

    async def fake_proxy(model_id: str, action: str) -> tuple[int, dict]:
        calls.append((model_id, action))
        return 200, {"model": model_id, "state": "unloaded"}

    with (
        patch("app.lifecycle.fetch_status_map", fake_map),
        patch("app.lifecycle.proxy_action", fake_proxy),
        TestClient(app) as client,
    ):
        payload = client.get("/v1/models").json()
    by_id = {row["id"]: row for row in payload["data"]}
    assert set(by_id) == {
        "whisper-large-v3",
        "gigaam-v3-e2e-rnnt",
        "whisper-large-v3+pyannote",
        "gigaam-v3-e2e-rnnt+pyannote",
    }
    whisper = by_id["whisper-large-v3"]
    assert whisper["owned_by"] == "whisper-server"
    assert whisper["name"]
    assert "backend" not in whisper
    # No hold: the row is unloaded even though whisper weights are resident.
    # Startup/catalog reconcile unloads that orphan.
    assert whisper["status"]["value"] == "unloaded"
    assert whisper["status"]["device"] == "cuda"
    assert "components" not in whisper
    assert lifecycle.holds() == frozenset()
    assert ("whisper-large-v3", "unload") in calls
    assert ("pyannote-diarization", "unload") not in calls
    assert ("gigaam-v3-e2e-rnnt", "unload") not in calls

    composite = by_id["whisper-large-v3+pyannote"]
    assert composite["owned_by"] == "stt-gateway"
    assert composite["status"]["value"] == "unloaded"
    assert composite["status"]["device"] == "cuda"
    assert [part["id"] for part in composite["components"]] == [
        "whisper-large-v3",
        "pyannote-diarization",
    ]
    assert composite["components"][0]["status"]["value"] == "unloaded"
    assert composite["components"][0]["status"]["device"] == "cuda"
    assert composite["components"][1]["status"]["value"] == "error"
    assert composite["components"][1]["status"]["device"] is None
    assert "input_modalities" in composite

    giga = by_id["gigaam-v3-e2e-rnnt+pyannote"]
    assert giga["status"]["value"] == "unloaded"
    assert giga["status"]["device"] == "cpu"
    assert giga["components"][1]["status"]["device"] is None


def test_load_proxies_components_not_pipeline() -> None:
    from app import lifecycle

    lifecycle._holds.clear()
    calls: list[tuple[str, str]] = []
    # Lifespan runs before the posts. Until ``go`` it must not see resident
    # weights, or startup reconcile would unload gigaam before the route does.
    phase = {"go": False}
    state = {
        "whisper-large-v3": "unloaded",
        "gigaam-v3-e2e-rnnt": "unloaded",
        "pyannote-diarization": "unloaded",
    }

    async def fake_map() -> dict:
        view = state if phase["go"] else {mid: "unloaded" for mid in state}
        return {
            mid: _status(value, device="cpu", ready_at=1 if value == "loaded" else None)
            for mid, value in view.items()
        }

    async def fake_proxy(model_id: str, action: str) -> tuple[int, dict]:
        calls.append((model_id, action))
        if action == "load" and model_id == "pyannote-diarization":
            state[model_id] = "loading"
            return 202, {"model": model_id, "state": "loading", "started_at": 7}
        state[model_id] = "loaded" if action == "load" else "unloaded"
        return 200, {"model": model_id, "state": state[model_id]}

    with (
        patch("app.lifecycle.fetch_status_map", fake_map),
        patch("app.lifecycle.proxy_action", fake_proxy),
        TestClient(app) as client,
    ):
        phase["go"] = True
        state["gigaam-v3-e2e-rnnt"] = "loaded"
        response = client.post("/v1/models/whisper-large-v3+pyannote/load", json={"device": "cpu"})
        plain = client.post("/v1/models/gigaam-v3-e2e-rnnt/unload")
        missing = client.post("/v1/models/diarize-transcribe/load")
    assert response.status_code == 202
    assert response.json()["state"] == "loading"
    assert response.json()["started_at"] == 7
    assert plain.status_code == 200
    assert plain.json()["state"] == "unloaded"
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "model_not_found"
    assert ("whisper-large-v3", "load") in calls
    assert ("pyannote-diarization", "load") in calls
    assert ("gigaam-v3-e2e-rnnt", "unload") in calls
    assert ("whisper-large-v3", "unload") not in calls
    assert ("pyannote-diarization", "unload") not in calls
    assert all("diarize" not in model_id for model_id, _action in calls)
    assert config.PIPELINE_URL.endswith(":9413")
    lifecycle._holds.clear()


def load_tests(loader, tests, pattern):
    import tests as tests_pkg

    return tests_pkg.load_function_tests(loader, tests, pattern, sys.modules[__name__])
