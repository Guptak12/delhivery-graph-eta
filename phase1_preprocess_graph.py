"""
Compatibility entrypoint for Phase 1.

The production code now lives under `src/delhivery_eta/`. This file remains so
older IDE tabs or commands still work:

python phase1_preprocess_graph.py --input data/raw/delivery_data.csv
"""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from scripts.run_phase1 import main


if __name__ == "__main__":
    main()
