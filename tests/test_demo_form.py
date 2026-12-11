from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages" / "stt_common"))
sys.path.insert(0, str(ROOT / "gateway" / "stt-gateway"))

from app.catalog import MODELS  # noqa: E402
from demo.form import (  # noqa: E402
    forms_from_catalog,
    is_resident,
    others_to_unload,
    render_parameters,
    state_word,
)


def _forms():
    return forms_from_catalog(MODELS)


def _row(model_id: str, value: str, components: list | None = None) -> dict:
    item: dict = {"id": model_id, "status": {"value": value}}
    if components is not None:
        item["components"] = components
    return item


def _pair(asr: str, asr_state: str, pyannote_state: str, aggregate: str) -> dict:
    return _row(
        f"{asr}+pyannote",
        aggregate,
        [
            {"id": asr, "status": {"value": asr_state}},
            {"id": "pyannote-diarization", "status": {"value": pyannote_state}},
        ],
    )


WHISPER = "whisper-large-v3"
GIGAAM = "gigaam-v3-e2e-rnnt"
WHISPER_DIA = "whisper-large-v3+pyannote"
GIGAAM_DIA = "gigaam-v3-e2e-rnnt+pyannote"


class DemoFormTests(unittest.TestCase):
    def test_each_model_exposes_its_catalog_fields(self) -> None:
        forms = _forms()
        whisper = forms[WHISPER]
        gigaam = forms[GIGAAM]
        whisper_dia = forms[WHISPER_DIA]
        gigaam_dia = forms[GIGAAM_DIA]

        self.assertEqual(
            [field.name for field in whisper.fields],
            ["language", "prompt", "temperature", "response_format", "timestamp_granularities", "vad_filter"],
        )
        self.assertEqual(whisper.field("language").values, ("ru", "en", "auto"))
        self.assertEqual(whisper.field("prompt").kind, "boolean")
        self.assertEqual((whisper.field("temperature").minimum, whisper.field("temperature").maximum), (0, 1))
        self.assertEqual(whisper.field("response_format").values, ("json", "verbose_json", "text"))
        self.assertEqual(whisper.field("timestamp_granularities").values, ("word", "segment"))
        self.assertEqual(whisper.field("vad_filter").kind, "boolean")
        self.assertIsNone(whisper.field("speaker_count"))
        self.assertIsNone(whisper.field("diarize"))

        self.assertEqual(
            [field.name for field in gigaam.fields],
            ["language", "response_format", "timestamp_granularities"],
        )
        self.assertEqual(gigaam.field("language").values, ("ru",))
        self.assertEqual(gigaam.field("timestamp_granularities").values, ("segment",))
        self.assertIsNone(gigaam.field("prompt"))
        self.assertIsNone(gigaam.field("vad_filter"))

        self.assertEqual(
            [field.name for field in whisper_dia.fields],
            ["language", "response_format", "timestamp_granularities", "speaker_count"],
        )
        self.assertEqual(whisper_dia.field("language").values, ("ru", "en", "auto"))
        self.assertEqual(whisper_dia.field("response_format").values, ("verbose_json",))
        self.assertEqual(whisper_dia.field("timestamp_granularities").values, ("segment", "word"))
        self.assertEqual(whisper_dia.field("speaker_count").values, ("auto",))
        self.assertEqual(
            (whisper_dia.field("speaker_count").minimum, whisper_dia.field("speaker_count").maximum),
            (1, 8),
        )
        self.assertIsNone(whisper_dia.field("diarize"))

        self.assertEqual(
            [field.name for field in gigaam_dia.fields],
            ["language", "response_format", "timestamp_granularities", "speaker_count"],
        )
        self.assertEqual(gigaam_dia.field("language").values, ("ru",))
        self.assertEqual(gigaam_dia.field("response_format").values, ("verbose_json",))
        self.assertEqual(gigaam_dia.field("timestamp_granularities").values, ("segment",))
        self.assertIsNone(gigaam_dia.field("diarize"))

    def test_render_parameters_lists_values_without_backend_marks(self) -> None:
        forms = _forms()
        whisper = render_parameters(forms[WHISPER], "loaded")
        gigaam = render_parameters(forms[GIGAAM], "unloaded")
        diarized = render_parameters(forms[WHISPER_DIA], "loading")

        self.assertTrue(whisper.startswith(f"**{WHISPER}** · загружена"))
        self.assertIn("`language` — ru, en, auto", whisper)
        self.assertIn("`temperature` — 0–1", whisper)
        self.assertIn("`timestamp_granularities` — word, segment", whisper)
        self.assertIn("`vad_filter`", whisper)
        self.assertNotIn("`temperature*`", whisper)
        self.assertNotIn("`response_format*`", whisper)
        self.assertNotIn("обработка бэкенда", whisper)
        self.assertNotIn("diarize", whisper)

        self.assertTrue(gigaam.startswith(f"**{GIGAAM}** · не загружена"))
        self.assertIn("`language` — ru", gigaam)
        self.assertNotIn("vad_filter", gigaam)
        self.assertNotIn("word", gigaam)
        self.assertNotIn("*", gigaam.replace("**", ""))

        self.assertTrue(diarized.startswith(f"**{WHISPER_DIA}** · загружается"))
        self.assertIn("`speaker_count` — auto, 1–8", diarized)
        self.assertIn("segment, word", diarized)
        self.assertNotIn("diarize", diarized)
        self.assertEqual(state_word("unloading"), "выгружается")
        self.assertEqual(state_word("error"), "ошибка")

    def test_others_to_unload_respects_families(self) -> None:
        bare_whisper = [
            _row(WHISPER, "loaded"),
            _row(GIGAAM, "unloaded"),
            _pair(WHISPER, "loaded", "unloaded", "unloaded"),
            _pair(GIGAAM, "unloaded", "unloaded", "unloaded"),
        ]
        # The composite row is not held. Its ASR component is loaded only
        # because the bare row is. That does not make the composite resident.
        self.assertTrue(is_resident(bare_whisper[2]))
        self.assertEqual(others_to_unload(bare_whisper, WHISPER_DIA), [])
        self.assertEqual(others_to_unload(bare_whisper, WHISPER), [])
        self.assertEqual(others_to_unload(bare_whisper, GIGAAM), [WHISPER])
        self.assertEqual(others_to_unload(bare_whisper, GIGAAM_DIA), [WHISPER])

        both_holds = [
            _row(WHISPER, "loaded"),
            _row(GIGAAM, "unloaded"),
            _pair(WHISPER, "loaded", "loaded", "loaded"),
            _pair(GIGAAM, "unloaded", "loaded", "unloaded"),
        ]
        # Composite → bare ASR of the same family: unload the composite only.
        self.assertEqual(others_to_unload(both_holds, WHISPER), [WHISPER_DIA])
        # Bare → its +pyannote: keep the bare row. The other composite is not
        # held; a loaded pyannote component is the shared pile.
        self.assertEqual(others_to_unload(both_holds, WHISPER_DIA), [])
        # Other family: composite first, then the bare ASR. GigaAM's composite
        # row is unloaded, so it is not in the list.
        self.assertEqual(others_to_unload(both_holds, GIGAAM), [WHISPER_DIA, WHISPER])
        self.assertEqual(others_to_unload(both_holds, GIGAAM_DIA), [WHISPER_DIA, WHISPER])

        gigaam_up = [
            _row(WHISPER, "unloaded"),
            _row(GIGAAM, "loaded"),
            _pair(WHISPER, "unloaded", "unloaded", "unloaded"),
            _pair(GIGAAM, "loaded", "unloaded", "unloaded"),
        ]
        self.assertEqual(others_to_unload(gigaam_up, GIGAAM_DIA), [])
        self.assertEqual(others_to_unload(gigaam_up, GIGAAM), [])
        self.assertEqual(others_to_unload(gigaam_up, WHISPER), [GIGAAM])

        loading = [
            _row(WHISPER, "loading"),
            _row(GIGAAM, "unloaded"),
        ]
        self.assertEqual(others_to_unload(loading, GIGAAM), [WHISPER])
        self.assertEqual(others_to_unload(loading, WHISPER), [])


if __name__ == "__main__":
    unittest.main()
