from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Phase1Config:
    input_path: Path = Path("data/raw/delivery_data.csv")
    interim_dir: Path = Path("data/interim")
    processed_dir: Path = Path("data/processed")
    graph_dir: Path = Path("artifacts/graphs")
    min_trips_per_edge: int = 3
