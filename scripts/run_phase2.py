from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))


REQUIRED_PACKAGES = {
    "pandas": "pandas",
    "networkx": "networkx",
    "matplotlib": "matplotlib",
    "pyarrow": "pyarrow",
}


def check_dependencies() -> None:
    missing_packages = []
    for import_name, package_name in REQUIRED_PACKAGES.items():
        try:
            __import__(import_name)
        except ModuleNotFoundError:
            missing_packages.append(package_name)

    if missing_packages:
        raise SystemExit(
            "Missing required Python package(s): "
            f"{', '.join(sorted(missing_packages))}\n\n"
            "Install dependencies with:\n"
            "python -m pip install -r requirements.txt"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--trip-path",
        default="data/processed/trip_corridor_level.parquet",
        help="Path to Phase 1 trip/corridor table.",
    )
    parser.add_argument(
        "--strata-path",
        default="data/processed/corridor_strata_weights.parquet",
        help="Path to Phase 1 corridor strata table.",
    )
    parser.add_argument(
        "--graph-path",
        default="artifacts/graphs/delhivery_corridor_graph.pkl",
        help="Path to Phase 1 NetworkX graph pickle.",
    )
    parser.add_argument(
        "--metrics-dir",
        default="artifacts/metrics",
        help="Directory for audit metric tables.",
    )
    parser.add_argument(
        "--figures-dir",
        default="reports/figures",
        help="Directory for generated plots.",
    )
    parser.add_argument(
        "--delay-threshold",
        type=float,
        default=1.20,
        help="Actual/OSRM ratio above which a corridor is chronically delayed.",
    )
    return parser.parse_args()


def main() -> None:
    check_dependencies()

    from delhivery_eta.pipelines.phase2 import run_phase2

    args = parse_args()
    run_phase2(
        trip_path=Path(args.trip_path),
        strata_path=Path(args.strata_path),
        graph_path=Path(args.graph_path),
        metrics_dir=Path(args.metrics_dir),
        figures_dir=Path(args.figures_dir),
        delay_threshold=args.delay_threshold,
    )


if __name__ == "__main__":
    main()
