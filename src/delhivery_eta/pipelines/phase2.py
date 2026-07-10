from __future__ import annotations

from pathlib import Path

import pandas as pd

from delhivery_eta.audit import (
    compute_hub_metrics,
    identify_delayed_corridors,
    load_graph,
)
from delhivery_eta.io import write_table
from delhivery_eta.visualization import (
    plot_network_bottlenecks,
    plot_top_corridors,
    plot_top_hubs,
)


def run_phase2(
    trip_path: Path,
    strata_path: Path,
    graph_path: Path,
    metrics_dir: Path,
    figures_dir: Path,
    delay_threshold: float = 1.20,
) -> None:
    graph = load_graph(graph_path)
    trip_df = pd.read_parquet(trip_path)
    strata_df = pd.read_parquet(strata_path)

    hub_metrics = compute_hub_metrics(graph, trip_df)
    delayed_corridors = identify_delayed_corridors(
        strata_df,
        trip_df,
        delay_threshold=delay_threshold,
    )

    hub_metrics_path = write_table(hub_metrics, metrics_dir / "hub_bottleneck_metrics")
    corridors_path = write_table(
        delayed_corridors,
        metrics_dir / "delayed_corridor_audit",
    )

    network_plot_path = plot_network_bottlenecks(
        graph,
        hub_metrics,
        delayed_corridors,
        figures_dir / "network_bottlenecks.png",
    )
    corridor_plot_path = plot_top_corridors(
        delayed_corridors,
        figures_dir / "top_delayed_corridors.png",
    )
    hub_plot_path = plot_top_hubs(
        hub_metrics,
        figures_dir / "top_chokepoint_hubs.png",
    )

    print("Phase 2 complete")
    print(f"Hub metrics: {len(hub_metrics):,} rows -> {hub_metrics_path}")
    print(f"Delayed corridors: {len(delayed_corridors):,} rows -> {corridors_path}")
    print(f"Network plot -> {network_plot_path}")
    print(f"Corridor plot -> {corridor_plot_path}")
    print(f"Hub plot -> {hub_plot_path}")

    if not hub_metrics.empty:
        print("\nTop 5 chokepoint hubs")
        print(
            hub_metrics[
                [
                    "facility",
                    "chokepoint_score",
                    "betweenness_centrality",
                    "sla_breach_contribution_pct",
                ]
            ]
            .head(5)
            .to_string(index=False)
        )

    if not delayed_corridors.empty:
        print("\nTop 5 delayed corridors")
        print(
            delayed_corridors[
                [
                    "corridor_id",
                    "corridor_delay_ratio",
                    "sla_breach_contribution_pct",
                    "total_positive_delay_minutes",
                ]
            ]
            .head(5)
            .to_string(index=False)
        )
