"""Run the existing course BPE tests against the separate list-based trainer."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    import pytest

    from cs336_basics.bpe_low_memory import train_bpe
    from tests import adapters

    # Only this process uses the new trainer. The adapter file remains unchanged.
    adapters.train_bpe = train_bpe
    os.chdir(ROOT)
    return pytest.main([
        "-p", "no:cacheprovider",
        "tests/test_train_bpe.py", "tests/test_train_bpe_low_memory.py",
        *sys.argv[1:],
    ])


if __name__ == "__main__":
    raise SystemExit(main())
