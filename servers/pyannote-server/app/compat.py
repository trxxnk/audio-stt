"""CPython 3.11.0rc1 is missing the int-digit limit API added in 3.11 final.

pyannote / lightning call ``sys.get_int_max_str_digits`` during import.
Install the polyfill before those imports.
"""

from __future__ import annotations

import sys

if not hasattr(sys, "get_int_max_str_digits"):

    def _get_int_max_str_digits() -> int:
        return 4300  # CPython 3.11 default

    def _set_int_max_str_digits(maxdigits: int) -> None:
        # Name must match CPython. torch._dynamo rejects a different signature.
        return None

    sys.get_int_max_str_digits = _get_int_max_str_digits  # type: ignore[attr-defined]
    sys.set_int_max_str_digits = _set_int_max_str_digits  # type: ignore[attr-defined]
