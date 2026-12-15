"""Filesystem locations for raw and converted data.

Data lives outside the repository (default ``~/data/liftcast``) and is never committed.
Override the root with the ``LIFTCAST_DATA`` environment variable.
"""

from __future__ import annotations

import os
from pathlib import Path

DATA_ROOT = Path(os.environ.get("LIFTCAST_DATA", Path.home() / "data" / "liftcast"))
RAW = DATA_ROOT / "raw"
PARQUET = DATA_ROOT / "parquet"
REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
