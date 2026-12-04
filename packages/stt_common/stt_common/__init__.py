"""Shared helpers for audio-stt servers / gateway / pipelines."""

from stt_common.audio import load_audio_16k_mono, write_wav_16k_mono
from stt_common.errors import api_error, raise_api_error
from stt_common.forms import parse_bool, parse_float, parse_int_or_auto, parse_list
from stt_common.paths import ensure_dir, models_dir, repo_root

__all__ = [
    "api_error",
    "raise_api_error",
    "load_audio_16k_mono",
    "write_wav_16k_mono",
    "parse_bool",
    "parse_float",
    "parse_int_or_auto",
    "parse_list",
    "ensure_dir",
    "models_dir",
    "repo_root",
]
