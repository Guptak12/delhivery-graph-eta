from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import pandas as pd


def ensure_dir(path: str | Path) -> Path:
    output_path = Path(path)
    output_path.mkdir(parents=True, exist_ok=True)
    return output_path


def write_table(table: pd.DataFrame, path_without_suffix: str | Path) -> Path:
    path_without_suffix = Path(path_without_suffix)
    ensure_dir(path_without_suffix.parent)

    try:
        output_path = path_without_suffix.with_suffix(".parquet")
        table.to_parquet(output_path, index=False)
    except (ImportError, ModuleNotFoundError):
        output_path = path_without_suffix.with_suffix(".csv")
        table.to_csv(output_path, index=False)

    return output_path


def write_pickle(obj: Any, output_path: str | Path) -> Path:
    output_path = Path(output_path)
    ensure_dir(output_path.parent)

    with output_path.open("wb") as file:
        pickle.dump(obj, file)

    return output_path
