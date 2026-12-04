"""Smoke against a running stt-gateway (expects real backends up)."""
from __future__ import annotations

import io
import struct
import sys
import urllib.error
import urllib.request
import wave


def tiny_wav(seconds: float = 0.5, sr: int = 16000) -> bytes:
    n = int(sr * seconds)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack("<" + "h" * n, *([0] * n)))
    return buf.getvalue()


def post_multipart(url: str, fields: dict[str, str], file_bytes: bytes, filename: str) -> tuple[int, str]:
    boundary = "----sttboundary7MA4YWxk"
    body = b""
    for k, v in fields.items():
        body += f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
    body += (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n"
        f"Content-Type: audio/wav\r\n\r\n"
    ).encode()
    body += file_bytes + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")


def main() -> int:
    base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:9400"
    wav = tiny_wav()
    print("GET /health")
    print(urllib.request.urlopen(f"{base}/health", timeout=5).read().decode())
    print("POST whisper-large-v3")
    code, text = post_multipart(
        f"{base}/v1/audio/transcriptions",
        {"model": "whisper-large-v3", "response_format": "json"},
        wav,
        "t.wav",
    )
    print(code, text[:500])
    return 0 if code == 200 else 1


if __name__ == "__main__":
    raise SystemExit(main())
