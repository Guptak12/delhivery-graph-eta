from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))


REQUIRED_PACKAGES = {
    "joblib": "joblib",
    "networkx": "networkx",
    "numpy": "numpy",
    "pandas": "pandas",
    "pyarrow": "pyarrow",
    "sklearn": "scikit-learn",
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
        "--graph-path",
        default="artifacts/graphs/delhivery_corridor_graph.pkl",
        help="Path to Phase 1 NetworkX graph pickle.",
    )
    parser.add_argument(
        "--metrics-dir",
        default="artifacts/metrics",
        help="Directory for benchmark metrics and holdout predictions.",
    )
    parser.add_argument(
        "--model-dir",
        default="artifacts/models",
        help="Directory for trained ETA model artifacts.",
    )
    parser.add_argument(
        "--embedding-dim",
        type=int,
        default=16,
        help="Number of graph embedding dimensions per facility.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducible model training.",
    )
    return parser.parse_args()


def main() -> None:
    check_dependencies()

    from delhivery_eta.pipelines.phase3 import run_phase3

    args = parse_args()
    run_phase3(
        trip_path=Path(args.trip_path),
        graph_path=Path(args.graph_path),
        metrics_dir=Path(args.metrics_dir),
        model_dir=Path(args.model_dir),
        embedding_dim=args.embedding_dim,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()
