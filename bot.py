from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from hay_v2_bot import main as v2_main

if __name__ == "__main__":
    v2_main.main()
