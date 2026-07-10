from __future__ import annotations

import pickle
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd


def load_graph(graph_path: str | Path) -> nx.DiGraph:
    with Path(graph_path).open("rb") as file:
        graph = pickle.load(file)

    if not isinstance(graph, nx.DiGraph):
        raise TypeError(f"Expected a networkx.DiGraph, got {type(graph)!r}")

    return graph


def compute_hub_metrics(graph: nx.DiGraph, trip_df: pd.DataFrame) -> pd.DataFrame:
    if graph.number_of_nodes() == 0:
        return pd.DataFrame()

    betweenness = nx.betweenness_centrality(
        graph,
        weight="median_osrm_time",
        normalized=True,
    )
    undirected_graph = graph.to_undirected()
    clustering = nx.clustering(undirected_graph, weight="weight")

    incoming_delay = (
        trip_df.assign(positive_delay_minutes=trip_df["delay_minutes"].clip(lower=0))
        .groupby("destination_center", observed=True)
        .agg(
            incoming_trips=("trip_uuid", "nunique"),
            incoming_delay_minutes=("positive_delay_minutes", "sum"),
            incoming_late_trips=("is_chronically_delayed", "sum"),
        )
        .rename_axis("facility")
    )
    outgoing_delay = (
        trip_df.assign(positive_delay_minutes=trip_df["delay_minutes"].clip(lower=0))
        .groupby("source_center", observed=True)
        .agg(
            outgoing_trips=("trip_uuid", "nunique"),
            outgoing_delay_minutes=("positive_delay_minutes", "sum"),
            outgoing_late_trips=("is_chronically_delayed", "sum"),
        )
        .rename_axis("facility")
    )

    node_rows = []
    for node, attrs in graph.nodes(data=True):
        node_rows.append(
            {
                "facility": node,
                "facility_name": attrs.get("facility_name", node),
                "betweenness_centrality": betweenness.get(node, 0.0),
                "in_degree": graph.in_degree(node),
                "out_degree": graph.out_degree(node),
                "weighted_in_degree": graph.in_degree(node, weight="trip_count"),
                "weighted_out_degree": graph.out_degree(node, weight="trip_count"),
                "clustering_coefficient": clustering.get(node, 0.0),
                "graph_trip_volume": attrs.get("trip_volume", 0),
            }
        )

    hub_df = pd.DataFrame(node_rows).set_index("facility")
    hub_df = hub_df.join(incoming_delay, how="left").join(outgoing_delay, how="left")
    hub_df = hub_df.fillna(
        {
            "incoming_trips": 0,
            "incoming_delay_minutes": 0,
            "incoming_late_trips": 0,
            "outgoing_trips": 0,
            "outgoing_delay_minutes": 0,
            "outgoing_late_trips": 0,
        }
    )

    hub_df["total_trips_touched"] = (
        hub_df["incoming_trips"] + hub_df["outgoing_trips"]
    )
    hub_df["sla_breach_trips_touched"] = (
        hub_df["incoming_late_trips"] + hub_df["outgoing_late_trips"]
    )
    hub_df["sla_breach_contribution_minutes"] = (
        hub_df["incoming_delay_minutes"] + hub_df["outgoing_delay_minutes"]
    )
    total_delay = hub_df["sla_breach_contribution_minutes"].sum()
    hub_df["sla_breach_contribution_pct"] = np.where(
        total_delay > 0,
        hub_df["sla_breach_contribution_minutes"] / total_delay,
        0,
    )

    score_columns = [
        "betweenness_centrality",
        "weighted_in_degree",
        "weighted_out_degree",
        "sla_breach_contribution_minutes",
    ]
    for column in score_columns:
        max_value = hub_df[column].max()
        hub_df[f"{column}_score"] = (
            hub_df[column] / max_value if max_value and max_value > 0 else 0
        )

    hub_df["chokepoint_score"] = (
        0.35 * hub_df["betweenness_centrality_score"]
        + 0.20 * hub_df["weighted_in_degree_score"]
        + 0.20 * hub_df["weighted_out_degree_score"]
        + 0.25 * hub_df["sla_breach_contribution_minutes_score"]
    )

    return (
        hub_df.reset_index()
        .sort_values(
            ["chokepoint_score", "sla_breach_contribution_minutes"],
            ascending=[False, False],
        )
        .reset_index(drop=True)
    )


def identify_delayed_corridors(
    strata_df: pd.DataFrame,
    trip_df: pd.DataFrame,
    delay_threshold: float = 1.20,
) -> pd.DataFrame:
    corridor_base = (
        trip_df.assign(positive_delay_minutes=trip_df["delay_minutes"].clip(lower=0))
        .groupby(["source_center", "destination_center"], observed=True)
        .agg(
            total_trips=("trip_uuid", "nunique"),
            total_actual_time=("actual_time", "sum"),
            total_osrm_time=("osrm_time", "sum"),
            total_positive_delay_minutes=("positive_delay_minutes", "sum"),
            sla_breach_trips=("is_chronically_delayed", "sum"),
        )
        .reset_index()
    )
    corridor_base["corridor_delay_ratio"] = (
        corridor_base["total_actual_time"] / corridor_base["total_osrm_time"].clip(lower=1e-6)
    )

    strata_summary = (
        strata_df.groupby(["source_center", "destination_center"], observed=True)
        .agg(
            worst_route_type=("route_type", lambda x: x.mode().iloc[0] if not x.mode().empty else "unknown"),
            worst_time_of_day=("time_of_day", lambda x: x.mode().iloc[0] if not x.mode().empty else "unknown"),
            max_strata_delay_ratio=("median_delay_ratio", "max"),
            mean_delayed_trip_share=("delayed_trip_share", "mean"),
        )
        .reset_index()
    )

    corridors = corridor_base.merge(
        strata_summary,
        on=["source_center", "destination_center"],
        how="left",
    )
    total_positive_delay = corridors["total_positive_delay_minutes"].sum()
    corridors["sla_breach_contribution_pct"] = np.where(
        total_positive_delay > 0,
        corridors["total_positive_delay_minutes"] / total_positive_delay,
        0,
    )
    corridors["corridor_id"] = (
        corridors["source_center"].astype(str)
        + " -> "
        + corridors["destination_center"].astype(str)
    )
    corridors["is_chronically_delayed_corridor"] = (
        corridors["corridor_delay_ratio"] > delay_threshold
    )

    return (
        corridors[corridors["is_chronically_delayed_corridor"]]
        .sort_values(
            ["sla_breach_contribution_pct", "total_positive_delay_minutes"],
            ascending=[False, False],
        )
        .reset_index(drop=True)
    )
