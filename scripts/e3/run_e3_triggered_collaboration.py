#!/usr/bin/env python3
"""CLI entry point for E3 triggered collaboration."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from e3.runner import main

if __name__ == "__main__":
    raise SystemExit(main())
