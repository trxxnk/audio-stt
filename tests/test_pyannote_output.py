"""Normalize pyannote.audio 4.x DiarizeOutput without loading weights."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "servers" / "pyannote-server"))

from app.engine import annotation_from_pipeline  # noqa: E402


class _Annotation:
    def itertracks(self, yield_label: bool = False):  # noqa: ARG002
        yield object(), None, "SPEAKER_00"


class _DiarizeOutput:
    def __init__(self) -> None:
        self.speaker_diarization = _Annotation()
        self.exclusive_speaker_diarization = _Annotation()


def test_annotation_passthrough() -> None:
    annotation = _Annotation()
    assert annotation_from_pipeline(annotation) is annotation


def test_diarize_output_unwraps_speaker_diarization() -> None:
    output = _DiarizeOutput()
    assert annotation_from_pipeline(output) is output.speaker_diarization


def test_unexpected_output_raises() -> None:
    try:
        annotation_from_pipeline(object())
    except TypeError as exc:
        assert "Unexpected diarization output" in str(exc)
    else:
        raise AssertionError("expected TypeError")


def load_tests(loader, tests, pattern):
    import tests as tests_pkg

    return tests_pkg.load_function_tests(loader, tests, pattern, sys.modules[__name__])
