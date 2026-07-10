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
        "--metrics-dir",
        default="artifacts/metrics",
        help="Directory for decision outputs.",
    )
    parser.add_argument(
        "--model-dir",
        default="artifacts/models",
        help="Directory for the route-type ETA decision model.",
    )
    parser.add_argument("--embedding-dim", type=int, default=16)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--ftl-fixed-cost", type=float, default=2500.0)
    parser.add_argument("--ftl-cost-per-km", type=float, default=32.0)
    parser.add_argument("--carting-fixed-cost", type=float, default=450.0)
    parser.add_argument("--carting-cost-per-km", type=float, default=42.0)
    parser.add_argument("--carting-handling-cost", type=float, default=250.0)
    parser.add_argument("--value-of-time-per-minute", type=float, default=15.0)
    parser.add_argument("--late-penalty-per-minute", type=float, default=35.0)
    parser.add_argument("--sla-multiplier", type=float, default=1.20)
    return parser.parse_args()


def main() -> None:
    check_dependencies()

    from delhivery_eta.decision import RouteCostAssumptions
    from delhivery_eta.pipelines.phase4 import run_phase4

    args = parse_args()
    assumptions = RouteCostAssumptions(
        ftl_fixed_cost=args.ftl_fixed_cost,
        ftl_cost_per_km=args.ftl_cost_per_km,
        carting_fixed_cost=args.carting_fixed_cost,
        carting_cost_per_km=args.carting_cost_per_km,
        carting_handling_cost=args.carting_handling_cost,
        value_of_time_per_minute=args.value_of_time_per_minute,
        late_penalty_per_minute=args.late_penalty_per_minute,
        sla_multiplier=args.sla_multiplier,
    )
    run_phase4(
        trip_path=Path(args.trip_path),
        metrics_dir=Path(args.metrics_dir),
        model_dir=Path(args.model_dir),
        embedding_dim=args.embedding_dim,
        random_state=args.random_state,
        assumptions=assumptions,
    )


if __name__ == "__main__":
    main()
