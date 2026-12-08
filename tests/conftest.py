"""Put the shared package and the gateway on sys.path for unit tests."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "packages" / "stt_common", ROOT / "gateway" / "stt-gateway"):
    entry = str(path)
    if entry not in sys.path:
        sys.path.insert(0, entry)
