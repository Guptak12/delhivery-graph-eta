from __future__ import annotations

from pathlib import Path

import pandas as pd

from delhivery_eta.audit import load_graph
from delhivery_eta.io import write_table
from delhivery_eta.modeling import train_and_evaluate_eta_models


def run_phase3(
    trip_path: Path,
    graph_path: Path,
    metrics_dir: Path,
    model_dir: Path,
    embedding_dim: int = 16,
    random_state: int = 42,
) -> None:
    trip_df = pd.read_parquet(trip_path)
    graph = load_graph(graph_path)

    metrics, predictions = train_and_evaluate_eta_models(
        trip_df=trip_df,
        graph=graph,
        model_dir=model_dir,
        embedding_dim=embedding_dim,
        random_state=random_state,
    )

    metrics_path = write_table(metrics, metrics_dir / "phase3_eta_benchmark")
    predictions_path = write_table(predictions, metrics_dir / "phase3_eta_predictions")

    print("Phase 3 complete")
    print(f"Benchmark metrics: {metrics_path}")
    print(f"Holdout predictions: {predictions_path}")
    print(f"Models written to: {model_dir}")
    print("\nETA model benchmark")
    print(
        metrics[
            [
                "model",
                "mae_minutes",
                "within_15pct",
                "mean_absolute_pct_error",
                "mae_improvement_vs_baseline_pct",
            ]
        ].to_string(index=False)
    )
