from __future__ import annotations

import io
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000


def _ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def load_audio_16k_mono(raw: bytes, filename: str = "audio.bin") -> tuple[np.ndarray, float]:
    """Decode arbitrary audio/video bytes → float32 mono @ 16 kHz.

    Returns (samples in [-1, 1], duration_sec).
    Prefers ffmpeg; falls back to wave for PCM WAV.
    """
    suffix = Path(filename).suffix.lower() or ".bin"

    # Fast path: already 16k mono PCM WAV
    if suffix in (".wav", ".wave"):
        try:
            return _load_wav_bytes(raw)
        except Exception:
            pass

    if not _ffmpeg_available():
        if suffix in (".wav", ".wave"):
            return _load_wav_bytes(raw)
        raise RuntimeError(
            "ffmpeg not found; cannot decode non-WAV input. "
            "Install ffmpeg or send 16 kHz mono WAV."
        )

    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / f"in{suffix}"
        dst = Path(td) / "out.wav"
        src.write_bytes(raw)
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(src),
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-sample_fmt",
            "s16",
            str(dst),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not dst.is_file():
            raise RuntimeError(f"ffmpeg failed: {proc.stderr[-500:]}")
        return _load_wav_path(dst)


def _load_wav_bytes(raw: bytes) -> tuple[np.ndarray, float]:
    with wave.open(io.BytesIO(raw), "rb") as wf:
        return _from_wave(wf)


def _load_wav_path(path: Path) -> tuple[np.ndarray, float]:
    with wave.open(str(path), "rb") as wf:
        return _from_wave(wf)


def _from_wave(wf: wave.Wave_read) -> tuple[np.ndarray, float]:
    sr = wf.getframerate()
    ch = wf.getnchannels()
    sw = wf.getsampwidth()
    n = wf.getnframes()
    raw = wf.readframes(n)
    if sw != 2:
        raise ValueError(f"unsupported sample width {sw}; need 16-bit PCM")
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        audio = audio.reshape(-1, ch).mean(axis=1)
    if sr != SAMPLE_RATE:
        # Linear resample (no scipy dependency)
        duration = audio.shape[0] / sr
        target_n = int(round(duration * SAMPLE_RATE))
        if target_n <= 0:
            return np.zeros(0, dtype=np.float32), 0.0
        x_old = np.linspace(0.0, 1.0, num=audio.shape[0], endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=target_n, endpoint=False)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)
        sr = SAMPLE_RATE
    duration = float(audio.shape[0]) / SAMPLE_RATE
    return audio, duration


def write_wav_16k_mono(path: Path | str, audio: np.ndarray) -> None:
    path = Path(path)
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


def audio_to_wav_bytes(audio: np.ndarray) -> bytes:
    buf = io.BytesIO()
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()
