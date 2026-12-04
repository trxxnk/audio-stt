from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path

WAV = Path(r"D:\mycode\audio-stt\.logs\sapi_test.wav")


def post(url: str, fields: dict[str, str]) -> tuple[int, str]:
    raw = WAV.read_bytes()
    boundary = "----sttw7"
    body = b""
    for k, v in fields.items():
        body += (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n"
        ).encode()
    body += (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
        f"filename=\"{WAV.name}\"\r\nContent-Type: audio/wav\r\n\r\n"
    ).encode()
    body += raw + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")


def main() -> None:
    print("health", urllib.request.urlopen("http://127.0.0.1:9410/health", timeout=5).read().decode())
    print("=== direct json ===")
    code, text = post(
        "http://127.0.0.1:9410/v1/audio/transcriptions",
        {
            "model": "whisper-large-v3",
            "response_format": "json",
            "language": "ru",
        },
    )
    print(code, text[:1200])
    print("=== direct verbose + words ===")
    code2, text2 = post(
        "http://127.0.0.1:9410/v1/audio/transcriptions",
        {
            "model": "whisper-large-v3",
            "response_format": "verbose_json",
            "language": "ru",
            "timestamp_granularities": "segment,word",
        },
    )
    print(code2, text2[:1500])
    print("=== gateway ===")
    code3, text3 = post(
        "http://127.0.0.1:9400/v1/audio/transcriptions",
        {
            "model": "whisper-large-v3",
            "response_format": "json",
            "language": "ru",
        },
    )
    print(code3, text3[:1200])
    for label, payload in (("direct", text), ("gateway", text3)):
        try:
            data = json.loads(payload)
            print(label, "text=", repr(data.get("text")))
        except Exception:
            pass


if __name__ == "__main__":
    main()
