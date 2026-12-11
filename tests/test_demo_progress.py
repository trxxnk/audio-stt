from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages" / "stt_common"))
sys.path.insert(0, str(ROOT / "gateway" / "stt-gateway"))

with patch.object(httpx.Client, "get", side_effect=httpx.ConnectError("offline")):
    from demo import app as demo_app  # noqa: E402


class DemoProgressTests(unittest.TestCase):
    def test_switch_unloads_other_family_and_reports_loading(self) -> None:
        target = "whisper-large-v3"
        other = "gigaam-v3-e2e-rnnt"
        items = [
            {"id": target, "status": {"value": "unloaded"}},
            {"id": other, "status": {"value": "loaded"}},
        ]
        progress = Mock()
        with (
            patch.object(demo_app, "_model_items", return_value=items),
            patch.object(demo_app, "_post_lifecycle") as post,
            patch.object(demo_app, "_wait_model") as wait,
        ):
            demo_app._switch_weights(target, progress)
        self.assertEqual(post.call_args_list, [call(other, "unload"), call(target, "load")])
        self.assertEqual(wait.call_args_list[0].kwargs["desc"], f"{other} выгружается")
        self.assertEqual(wait.call_args_list[1].kwargs["desc"], f"{target} загружается")
        progress.assert_called_once_with((92, 100), desc=f"{target} загружена", unit="steps")

    def test_wait_for_unheld_piles_before_continuing(self) -> None:
        model_id = "whisper-large-v3+pyannote"
        row = {"id": model_id, "status": {"value": "unloaded"}}
        progress = Mock()
        with (
            patch.object(demo_app, "_model_items", return_value=[row]),
            patch.object(demo_app, "_piles_busy", side_effect=[True, False]) as busy,
            patch.object(demo_app.time, "sleep"),
        ):
            demo_app._wait_model(
                model_id, loaded=False, progress=progress, desc="unloading",
                start=0, end=0.28, expected=8,
            )
        self.assertEqual(busy.call_count, 2)
        self.assertEqual(progress.call_count, 2)

    def test_transcription_resets_progress_and_returns_result(self) -> None:
        model_id = "whisper-large-v3"
        response = httpx.Response(200, json={"text": "Привет", "segments": []})
        progress = Mock()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audio.wav"
            path.write_bytes(b"audio")
            with (
                patch.object(demo_app, "_refresh"),
                patch.object(demo_app, "_switch_weights") as switch,
                patch.object(demo_app, "_post_transcription", return_value=response) as post,
                patch.object(demo_app, "_parameters_view", return_value="parameters"),
            ):
                result = demo_app.transcribe(
                    str(path), model_id, "ru", False, 0, "verbose_json",
                    ["segment"], True, "auto", progress,
                )
        switch.assert_called_once_with(model_id, progress)
        progress.assert_has_calls([call(None)])
        self.assertEqual(post.call_args.args[1]["model"], model_id)
        self.assertEqual(result[0], "Привет")
        self.assertTrue(result[3].startswith("done | "))

    def test_only_status_receives_progress(self) -> None:
        event = next(
            item for item in demo_app.demo.config["dependencies"]
            if item.get("api_name") == "transcribe"
        )
        self.assertEqual(event["show_progress_on"], [demo_app.out_status._id])


if __name__ == "__main__":
    unittest.main()
