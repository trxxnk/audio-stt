"""Weight lifecycle with a fake engine. No model weights."""

from __future__ import annotations

import threading
import time

from fastapi import FastAPI
from fastapi.testclient import TestClient

from stt_common.lifecycle import WeightSlot, empty_cuda_cache, mount_lifecycle


class FakeEngine:
    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self.infer_lock = threading.Lock()
        self.loaded = False
        self.loads = 0
        self.releases = 0
        self.fail = False
        self.block = False
        self.gate = threading.Event()

    def is_loaded(self) -> bool:
        return self.loaded

    def load(self) -> None:
        self.loads += 1
        if self.block and not self.gate.wait(3):
            raise RuntimeError("load gate timed out")
        if self.fail:
            raise RuntimeError("disk full")
        self.loaded = True

    def release(self) -> None:
        self.releases += 1
        self.loaded = False


def _client(engine: FakeEngine, model_id: str = "whisper-large-v3") -> TestClient:
    app = FastAPI()
    mount_lifecycle(
        app,
        WeightSlot(model_id=model_id, owned_by="whisper-server", engine=engine),
    )
    return TestClient(app)


def _wait(client: TestClient, model_id: str, value: str) -> dict:
    deadline = time.time() + 3
    last = {}
    while time.time() < deadline:
        last = client.get("/v1/models").json()["data"][0]
        if last["status"]["value"] == value:
            return last
        time.sleep(0.02)
    raise AssertionError(f"wanted {value}, last={last}")


def test_unloaded_catalog_has_device() -> None:
    engine = FakeEngine("cpu")
    with _client(engine) as client:
        row = client.get("/v1/models").json()["data"][0]
    assert row["id"] == "whisper-large-v3"
    assert row["owned_by"] == "whisper-server"
    assert row["status"]["value"] == "unloaded"
    assert row["status"]["device"] == "cpu"
    assert row["status"]["started_at"] is None
    assert row["status"]["ready_at"] is None
    assert row["status"]["error"] is None
    assert "components" not in row


def test_load_is_async_idempotent_and_ignores_body_device() -> None:
    engine = FakeEngine("cpu")
    engine.block = True
    with _client(engine) as client:
        started = time.perf_counter()
        first = client.post("/v1/models/whisper-large-v3/load", json={"device": "cuda"})
        assert time.perf_counter() - started < 0.75
        assert first.status_code == 202
        assert first.json()["state"] == "loading"
        assert isinstance(first.json()["started_at"], float)
        assert client.get("/v1/models").json()["data"][0]["status"]["value"] == "loading"
        assert client.get("/v1/models").json()["data"][0]["status"]["device"] == "cpu"

        again = client.post("/v1/models/whisper-large-v3/load", content=b"")
        assert again.status_code == 409
        assert again.json()["error"]["code"] == "already_loading"
        deadline = time.time() + 2
        while engine.loads < 1 and time.time() < deadline:
            time.sleep(0.01)
        assert engine.loads == 1

        engine.gate.set()
        row = _wait(client, "whisper-large-v3", "loaded")
        assert row["status"]["device"] == "cpu"
        assert row["status"]["ready_at"] is not None
        assert row["status"]["started_at"] is None
        assert row["status"]["error"] is None

        done = client.post("/v1/models/whisper-large-v3/load", json={"device": "cuda:0"})
        assert done.status_code == 200
        assert done.json() == {"model": "whisper-large-v3", "state": "loaded"}
        assert engine.loads == 1
        assert client.get("/v1/models").json()["data"][0]["status"]["device"] == "cpu"


def test_unknown_model_and_slashed_id() -> None:
    engine = FakeEngine("cuda")
    with _client(engine) as client:
        missing = client.post("/v1/models/nope/load")
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "model_not_found"
        slashed = client.post("/v1/models/pyannote/speaker-diarization-community-1/unload")
        assert slashed.status_code == 404
        assert slashed.json()["error"]["code"] == "model_not_found"
        assert engine.loads == 0
        assert engine.releases == 0


def test_unload_waits_for_inference_lock_and_is_idempotent() -> None:
    # First torch import must happen on this thread; unload runs it again later.
    empty_cuda_cache()
    engine = FakeEngine("cuda:0")
    engine.loaded = True
    with _client(engine) as client:
        assert client.get("/v1/models").json()["data"][0]["status"]["value"] == "loaded"
        engine.infer_lock.acquire()
        try:
            started = time.perf_counter()
            waiting = client.post("/v1/models/whisper-large-v3/unload")
            assert time.perf_counter() - started < 0.75
            assert waiting.status_code == 202
            assert waiting.json()["state"] == "unloading"
            assert client.get("/v1/models").json()["data"][0]["status"]["value"] == "unloading"
            assert client.get("/v1/models").json()["data"][0]["status"]["device"] == "cuda:0"
            assert engine.releases == 0
        finally:
            engine.infer_lock.release()
        row = _wait(client, "whisper-large-v3", "unloaded")
        assert row["status"]["device"] == "cuda:0"
        assert row["status"]["ready_at"] is None
        assert engine.releases == 1
        assert engine.loaded is False
        second = client.post("/v1/models/whisper-large-v3/unload")
        assert second.status_code == 200
        assert second.json() == {"model": "whisper-large-v3", "state": "unloaded"}
        assert engine.releases == 1


def test_load_error_then_retry() -> None:
    engine = FakeEngine("cpu")
    engine.fail = True
    with _client(engine) as client:
        assert client.post("/v1/models/whisper-large-v3/load").status_code == 202
        row = _wait(client, "whisper-large-v3", "error")
        assert row["status"]["error"] == "disk full"
        assert row["status"]["device"] == "cpu"
        engine.fail = False
        assert client.post("/v1/models/whisper-large-v3/load").status_code == 202
        _wait(client, "whisper-large-v3", "loaded")
        assert engine.loads == 2


def test_unload_during_load_ends_unloaded() -> None:
    engine = FakeEngine("cpu")
    engine.block = True
    with _client(engine) as client:
        assert client.post("/v1/models/whisper-large-v3/load").status_code == 202
        waiting = client.post("/v1/models/whisper-large-v3/unload")
        assert waiting.status_code == 202
        engine.gate.set()
        row = _wait(client, "whisper-large-v3", "unloaded")
        assert row["status"]["device"] == "cpu"
        assert engine.loaded is False


def load_tests(loader, tests, pattern):
    import sys

    import tests as tests_pkg

    return tests_pkg.load_function_tests(loader, tests, pattern, sys.modules[__name__])
