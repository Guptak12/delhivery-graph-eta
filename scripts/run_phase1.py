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
    "numpy": "numpy",
    "networkx": "networkx",
}


def check_dependencies() -> None:
    missing_packages = []
    for import_name, package_name in REQUIRED_PACKAGES.items():
        try:
            __import__(import_name)
        except ModuleNotFoundError:
            missing_packages.append(package_name)

    if missing_packages:
        packages = ", ".join(sorted(missing_packages))
        raise SystemExit(
            "Missing required Python package(s): "
            f"{packages}\n\n"
            "Install project dependencies with:\n"
            "python -m pip install -r requirements.txt\n\n"
            "If you are using VS Code, make sure the selected Python interpreter "
            "is the same environment where you installed these packages."
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="data/raw/delivery_data.csv",
        help="Path to the raw Delhivery delivery CSV.",
    )
    parser.add_argument(
        "--interim-dir",
        default="data/interim",
        help="Directory for cleaned segment-level tables.",
    )
    parser.add_argument(
        "--processed-dir",
        default="data/processed",
        help="Directory for trip/corridor-level feature tables.",
    )
    parser.add_argument(
        "--graph-dir",
        default="artifacts/graphs",
        help="Directory for serialized NetworkX graphs.",
    )
    parser.add_argument(
        "--min-trips-per-edge",
        type=int,
        default=3,
        help="Minimum trips required to keep a graph edge.",
    )
    return parser.parse_args()


def main() -> None:
    check_dependencies()

    from delhivery_eta.config import Phase1Config
    from delhivery_eta.pipelines.phase1 import run_phase1

    args = parse_args()
    config = Phase1Config(
        input_path=Path(args.input),
        interim_dir=Path(args.interim_dir),
        processed_dir=Path(args.processed_dir),
        graph_dir=Path(args.graph_dir),
        min_trips_per_edge=args.min_trips_per_edge,
    )
    run_phase1(config)


if __name__ == "__main__":
    main()
