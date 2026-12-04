from __future__ import annotations

import urllib.request
from pathlib import Path

WAV = Path(r"D:\mycode\audio-stt\.logs\sapi_test.wav")
URL = "http://127.0.0.1:9411/v1/audio/transcriptions"
GATEWAY = "http://127.0.0.1:9400/v1/audio/transcriptions"


def post(url: str, model: str) -> str:
    raw = WAV.read_bytes()
    boundary = "----sttb7"
    fields = {"model": model, "response_format": "verbose_json"}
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
    with urllib.request.urlopen(req, timeout=180) as resp:
        return resp.read().decode("utf-8", errors="replace")


def main() -> None:
    print("wav bytes", WAV.stat().st_size)
    print("=== direct ===")
    print(post(URL, "gigaam-v3-e2e-rnnt")[:1500])
    print("=== gateway ===")
    print(post(GATEWAY, "gigaam-v3-e2e-rnnt")[:1500])


if __name__ == "__main__":
    main()
