"""Launcher kept so `cd RCE && python main.py …` command lines keep working.

The package entry point is `rce.main:cli` (console script `rce`,
or `python -m rce.main`). This file only puts `src/` on the path.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

# pylint: disable=wrong-import-position  # the sys.path line above must run first
from rce.main import cli  # noqa: E402

if __name__ == "__main__":
    cli()
