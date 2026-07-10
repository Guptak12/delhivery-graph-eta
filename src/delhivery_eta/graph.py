from __future__ import annotations

import json

import networkx as nx
import pandas as pd


def build_directed_corridor_graph(
    trip_df: pd.DataFrame,
    strata_weights: pd.DataFrame,
    min_trips_per_edge: int = 3,
) -> nx.DiGraph:
    graph = nx.DiGraph()

    facility_rows = pd.concat(
        [
            trip_df[["source_center", "source_name"]].rename(
                columns={"source_center": "center", "source_name": "name"}
            ),
            trip_df[["destination_center", "destination_name"]].rename(
                columns={"destination_center": "center", "destination_name": "name"}
            ),
        ],
        ignore_index=True,
    ).dropna(subset=["center"])

    for center, node_df in facility_rows.groupby("center", observed=True):
        non_null_names = node_df["name"].dropna()
        graph.add_node(
            center,
            facility_name=non_null_names.mode().iloc[0]
            if not non_null_names.empty
            else center,
            trip_volume=int(len(node_df)),
        )

    edge_base = (
        trip_df.groupby(
            ["source_center", "destination_center"],
            dropna=False,
            observed=True,
        )
        .agg(
            trip_count=("trip_uuid", "nunique"),
            median_delay_ratio=("delay_ratio_winsorized", "median"),
            mean_delay_ratio=("delay_ratio_winsorized", "mean"),
            median_actual_time=("actual_time", "median"),
            median_osrm_time=("osrm_time", "median"),
            median_osrm_distance=("osrm_distance", "median"),
            total_delay_minutes=("delay_minutes", "sum"),
            delayed_trip_share=("is_chronically_delayed", "mean"),
        )
        .reset_index()
    )
    edge_base = edge_base[edge_base["trip_count"] >= min_trips_per_edge].copy()

    filtered_strata = strata_weights[
        strata_weights["trip_count"] >= min_trips_per_edge
    ].copy()

    for row in edge_base.itertuples(index=False):
        strata_for_edge = filtered_strata[
            (filtered_strata["source_center"] == row.source_center)
            & (filtered_strata["destination_center"] == row.destination_center)
        ]

        delay_ratio_by_stratum = {
            f"{item.route_type}|{item.time_of_day}": float(item.median_delay_ratio)
            for item in strata_for_edge.itertuples(index=False)
        }

        graph.add_edge(
            row.source_center,
            row.destination_center,
            weight=float(row.median_delay_ratio),
            median_delay_ratio=float(row.median_delay_ratio),
            mean_delay_ratio=float(row.mean_delay_ratio),
            trip_count=int(row.trip_count),
            median_actual_time=float(row.median_actual_time),
            median_osrm_time=float(row.median_osrm_time),
            median_osrm_distance=float(row.median_osrm_distance),
            total_delay_minutes=float(row.total_delay_minutes),
            delayed_trip_share=float(row.delayed_trip_share),
            delay_ratio_by_stratum=json.dumps(delay_ratio_by_stratum),
        )

    return graph
