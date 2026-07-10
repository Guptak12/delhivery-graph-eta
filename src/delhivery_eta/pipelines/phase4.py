from __future__ import annotations

from pathlib import Path

import pandas as pd

from delhivery_eta.decision import (
    RouteCostAssumptions,
    run_route_type_decision_framework,
)
from delhivery_eta.io import write_table


def run_phase4(
    trip_path: Path,
    metrics_dir: Path,
    model_dir: Path,
    embedding_dim: int = 16,
    random_state: int = 42,
    assumptions: RouteCostAssumptions | None = None,
) -> None:
    trip_df = pd.read_parquet(trip_path)
    decisions, rules = run_route_type_decision_framework(
        trip_df,
        model_dir=model_dir,
        embedding_dim=embedding_dim,
        random_state=random_state,
        assumptions=assumptions,
    )

    decisions_path = write_table(decisions, metrics_dir / "phase4_route_type_decisions")
    rules_path = write_table(rules, metrics_dir / "phase4_decision_rules")

    print("Phase 4 complete")
    print(f"Route-type decisions: {decisions_path}")
    print(f"Decision rules: {rules_path}")
    print(f"Models written to: {model_dir}")

    print("\nRecommendation mix")
    print(
        decisions["recommended_route_type"]
        .value_counts(normalize=True)
        .mul(100)
        .rename("share_pct")
        .to_string()
    )

    print("\nTop 10 decision rules")
    print(
        rules[
            [
                "distance_band",
                "time_of_day",
                "source_graph_position",
                "shipments",
                "primary_decision",
                "ftl_recommendation_share",
                "avg_eta_minutes_saved_by_ftl",
                "avg_incremental_cost_of_ftl",
                "avg_generalized_savings",
            ]
        ]
        .head(10)
        .to_string(index=False)
    )
