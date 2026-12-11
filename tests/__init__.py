"""Put gateway and stt_common on sys.path.

Pytest loads ``conftest.py`` and does this too. ``python -m unittest`` does not,
and it only collects ``TestCase`` classes, so function-style tests opt in via
``load_tests``.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "packages" / "stt_common", ROOT / "gateway" / "stt-gateway"):
    entry = str(path)
    if entry not in sys.path:
        sys.path.insert(0, entry)


class _FunctionCase(unittest.FunctionTestCase):
    def id(self) -> str:
        fn = self._testFunc
        return f"{fn.__module__}.{fn.__name__}"

    def __str__(self) -> str:
        fn = self._testFunc
        return f"{fn.__name__} ({fn.__module__})"


def load_function_tests(loader, standard_tests, pattern, module):  # noqa: ARG001
    """Collect ``test_*`` functions for ``python -m unittest``."""
    import fnmatch

    suite = unittest.TestSuite()
    names = [
        name
        for name, fn in vars(module).items()
        if name.startswith("test_")
        and callable(fn)
        and getattr(fn, "__module__", None) == module.__name__
    ]
    for name in sorted(names):
        if pattern and not str(pattern).endswith(".py") and not fnmatch.fnmatch(name, pattern):
            continue
        suite.addTest(_FunctionCase(getattr(module, name)))
    return suite
