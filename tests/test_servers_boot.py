"""Each model server boots unloaded and speaks the lifecycle contract.

The engine is replaced in a child process so no weights are touched.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMON = ROOT / "packages" / "stt_common"

SERVER_SCRIPT = textwrap.dedent(
    r"""
    import os
    import time
    import threading

    from fastapi.testclient import TestClient

    from app import config
    from app.engine import engine
    from app.main import app
    from stt_common.errors import ModelNotLoaded

    expected_id = os.environ["EXPECT_ID"]
    expected_owner = os.environ["EXPECT_OWNER"]
    endpoint = os.environ["INFER_PATH"]
    assert config.MODEL_ID == expected_id, config.MODEL_ID
    assert engine.device, "missing device"
    device = str(engine.device)

    if os.environ.get("CHECK_ONNX") == "1":
        from app.engine import release_onnx_sessions

        class InferenceSession:
            pass

        class Pre:
            def __init__(self):
                self._preprocessor = InferenceSession()

        class Asr:
            def __init__(self):
                self._encoder = InferenceSession()
                self._decoder = InferenceSession()
                self._joiner = InferenceSession()
                self._preprocessor = Pre()

        class Resampler:
            def __init__(self):
                self._preprocessors = {16000: InferenceSession()}

        class Model:
            def __init__(self):
                self.asr = Asr()
                self.resampler = Resampler()

        model = Model()
        release_onnx_sessions(model)
        assert model.asr._encoder is None
        assert model.asr._decoder is None
        assert model.asr._joiner is None
        assert model.asr._preprocessor._preprocessor is None
        assert model.resampler._preprocessors[16000] is None

    try:
        if type(engine).__name__ == "PyannoteEngine":
            engine.diarize(b"x", "a.wav", speaker_count="auto")
        elif type(engine).__name__ == "GigaamEngine":
            engine.transcribe(b"x", "a.wav")
        else:
            engine.transcribe(
                b"x",
                "a.wav",
                language=None,
                temperature=None,
                vad_filter=True,
                word_timestamps=False,
            )
        raise SystemExit("unloaded inference should raise")
    except ModelNotLoaded:
        pass

    loads = {"n": 0}
    releases = {"n": 0}
    gate = threading.Event()

    def mark(loaded: bool) -> None:
        token = object() if loaded else None
        if type(engine).__name__ == "PyannoteEngine":
            engine._pipeline = token
        else:
            engine._model = token

    def fake_load() -> None:
        loads["n"] += 1
        if not gate.wait(5):
            raise RuntimeError("load gate timed out")
        mark(True)

    def fake_release() -> None:
        releases["n"] += 1
        mark(False)

    engine.load = fake_load
    engine.release = fake_release

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        row = client.get("/v1/models").json()["data"][0]
        assert row["id"] == expected_id
        assert row["owned_by"] == expected_owner
        assert row["status"]["value"] == "unloaded"
        assert row["status"]["device"] == device

        infer = client.post(
            endpoint,
            data={"model": expected_id},
            files={"file": ("a.wav", b"abc", "audio/wav")},
        )
        assert infer.status_code == 409, infer.text
        assert infer.json()["error"]["code"] == "model_not_loaded"
        assert loads["n"] == 0

        other = "cpu" if device.startswith("cuda") else "cuda"
        started = time.perf_counter()
        first = client.post(f"/v1/models/{expected_id}/load", json={"device": other})
        assert time.perf_counter() - started < 0.75, time.perf_counter() - started
        assert first.status_code == 202, first.text
        assert client.get("/v1/models").json()["data"][0]["status"]["device"] == device
        again = client.post(f"/v1/models/{expected_id}/load", json={"device": other})
        assert again.status_code == 409, again.text
        assert again.json()["error"]["code"] == "already_loading"
        missing = client.post("/v1/models/nope/load")
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "model_not_found"
        slashed = client.post("/v1/models/pyannote/speaker-diarization-community-1/load")
        assert slashed.status_code == 404, slashed.text
        assert slashed.json()["error"]["code"] == "model_not_found"

        gate.set()
        deadline = time.time() + 3
        while time.time() < deadline:
            if client.get("/v1/models").json()["data"][0]["status"]["value"] == "loaded":
                break
            time.sleep(0.02)
        else:
            raise SystemExit("did not become loaded")
        assert loads["n"] == 1
        repeat = client.post(f"/v1/models/{expected_id}/load")
        assert repeat.status_code == 200, repeat.text
        assert loads["n"] == 1
        assert client.get("/v1/models").json()["data"][0]["status"]["device"] == device

        engine.infer_lock.acquire()
        try:
            t0 = time.perf_counter()
            waiting = client.post(f"/v1/models/{expected_id}/unload")
            assert time.perf_counter() - t0 < 0.75
            assert waiting.status_code == 202, waiting.text
            assert client.get("/v1/models").json()["data"][0]["status"]["value"] == "unloading"
            assert client.get("/v1/models").json()["data"][0]["status"]["device"] == device
        finally:
            engine.infer_lock.release()
        deadline = time.time() + 3
        while time.time() < deadline:
            if client.get("/v1/models").json()["data"][0]["status"]["value"] == "unloaded":
                break
            time.sleep(0.02)
        else:
            raise SystemExit("did not unload")
        assert releases["n"] == 1
        second = client.post(f"/v1/models/{expected_id}/unload")
        assert second.status_code == 200, second.text
        assert releases["n"] == 1
        assert client.get("/health").status_code == 200
        assert client.get("/v1/models").json()["data"][0]["status"]["device"] == device
    print("ok")
    """
)


def _run(server: str, extra: dict[str, str]) -> None:
    env = os.environ.copy()
    server_dir = ROOT / "servers" / server
    env["PYTHONPATH"] = os.pathsep.join([str(server_dir), str(COMMON)])
    env["PRELOAD"] = "false"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env.update(extra)
    proc = subprocess.run(
        [sys.executable, "-c", SERVER_SCRIPT],
        cwd=str(server_dir),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"{server} failed ({proc.returncode})\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def test_whisper_server_lifecycle() -> None:
    _run(
        "whisper-server",
        {
            "WHISPER_DEVICE": "cpu",
            "EXPECT_ID": "whisper-large-v3",
            "EXPECT_OWNER": "whisper-server",
            "INFER_PATH": "/v1/audio/transcriptions",
        },
    )


def test_gigaam_server_lifecycle() -> None:
    _run(
        "gigaam-server",
        {
            "GIGAAM_GPU": "on",
            "CHECK_ONNX": "1",
            "EXPECT_ID": "gigaam-v3-e2e-rnnt",
            "EXPECT_OWNER": "gigaam-server",
            "INFER_PATH": "/v1/audio/transcriptions",
        },
    )


def test_pyannote_server_lifecycle() -> None:
    _run(
        "pyannote-server",
        {
            "EXPECT_ID": "pyannote-diarization",
            "EXPECT_OWNER": "pyannote-server",
            "INFER_PATH": "/v1/audio/diarize",
        },
    )


def load_tests(loader, tests, pattern):
    import sys

    import tests as tests_pkg

    return tests_pkg.load_function_tests(loader, tests, pattern, sys.modules[__name__])
