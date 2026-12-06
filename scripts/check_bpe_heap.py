"""Run course BPE tests and parity checks against the compact indexed-heap trainer."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    import pytest

    from cs336_basics.bpe_compact_heap import train_bpe
    from tests import adapters

    adapters.train_bpe = train_bpe
    os.chdir(ROOT)
    return pytest.main([
        "-p", "no:cacheprovider",
        "tests/test_train_bpe.py", "tests/test_bpe_indexed_heap.py",
        *sys.argv[1:],
    ])


if __name__ == "__main__":
    raise SystemExit(main())
