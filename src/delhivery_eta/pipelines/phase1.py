from __future__ import annotations

from pathlib import Path

from delhivery_eta.config import Phase1Config
from delhivery_eta.graph import build_directed_corridor_graph
from delhivery_eta.io import write_pickle, write_table
from delhivery_eta.preprocessing import (
    build_corridor_strata_weights,
    build_trip_corridor_level,
    clean_delivery_data,
)


def run_phase1(config: Phase1Config) -> None:
    clean_df = clean_delivery_data(config.input_path)
    trip_df = build_trip_corridor_level(clean_df)
    strata_weights = build_corridor_strata_weights(trip_df)
    graph = build_directed_corridor_graph(
        trip_df,
        strata_weights,
        min_trips_per_edge=config.min_trips_per_edge,
    )

    clean_path = write_table(clean_df, config.interim_dir / "clean_segments")
    trip_path = write_table(trip_df, config.processed_dir / "trip_corridor_level")
    strata_path = write_table(
        strata_weights,
        config.processed_dir / "corridor_strata_weights",
    )
    graph_path = write_pickle(
        graph,
        Path(config.graph_dir) / "delhivery_corridor_graph.pkl",
    )

    print("Phase 1 complete")
    print(f"Clean segment rows: {len(clean_df):,} -> {clean_path}")
    print(f"Trip/corridor rows: {len(trip_df):,} -> {trip_path}")
    print(f"Corridor strata rows: {len(strata_weights):,} -> {strata_path}")
    print(f"Graph nodes: {graph.number_of_nodes():,}")
    print(f"Graph edges: {graph.number_of_edges():,} -> {graph_path}")
