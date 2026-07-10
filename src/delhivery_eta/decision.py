from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import networkx as nx
import numpy as np
import pandas as pd

from delhivery_eta.graph import build_directed_corridor_graph
from delhivery_eta.io import ensure_dir
from delhivery_eta.modeling import (
    BASELINE_CATEGORICAL_FEATURES,
    add_graph_features,
    graph_numeric_features,
    make_regression_pipeline,
    split_train_test,
)
from delhivery_eta.preprocessing import build_corridor_strata_weights


ROUTE_TYPES = ["FTL", "Carting"]


@dataclass(frozen=True)
class RouteCostAssumptions:
    ftl_fixed_cost: float = 2500.0
    ftl_cost_per_km: float = 32.0
    carting_fixed_cost: float = 450.0
    carting_cost_per_km: float = 42.0
    carting_handling_cost: float = 250.0
    value_of_time_per_minute: float = 15.0
    late_penalty_per_minute: float = 35.0
    sla_multiplier: float = 1.20


def estimate_route_cost(
    route_type: pd.Series,
    distance_km: pd.Series,
    assumptions: RouteCostAssumptions,
) -> pd.Series:
    distance = distance_km.fillna(0).clip(lower=0)
    route = route_type.astype("string").str.lower()
    ftl_cost = assumptions.ftl_fixed_cost + assumptions.ftl_cost_per_km * distance
    carting_cost = (
        assumptions.carting_fixed_cost
        + assumptions.carting_handling_cost
        + assumptions.carting_cost_per_km * distance
    )
    return pd.Series(
        np.where(route.eq("ftl"), ftl_cost, carting_cost),
        index=route_type.index,
        dtype="float64",
    )


def train_route_type_eta_model(
    trip_df: pd.DataFrame,
    model_dir: str | Path,
    embedding_dim: int = 16,
    random_state: int = 42,
) -> tuple[object, nx.DiGraph, pd.DataFrame]:
    model_dir = ensure_dir(model_dir)
    train_df, test_df = split_train_test(trip_df)
    train_strata = build_corridor_strata_weights(train_df)
    train_graph = build_directed_corridor_graph(
        train_df,
        train_strata,
        min_trips_per_edge=1,
    )

    train_features = add_graph_features(
        train_df,
        train_graph,
        embedding_dim=embedding_dim,
        hub_metric_trip_df=train_df,
    )
    model = make_regression_pipeline(
        graph_numeric_features(embedding_dim),
        BASELINE_CATEGORICAL_FEATURES,
        random_state=random_state,
    )
    model.fit(train_features, train_features["actual_time"])
    joblib.dump(model, Path(model_dir) / "route_type_eta_decision_model.joblib")
    return model, train_graph, test_df


def build_route_type_counterfactuals(trip_df: pd.DataFrame) -> pd.DataFrame:
    candidates = []
    for route_type in ROUTE_TYPES:
        scenario = trip_df.copy()
        scenario["candidate_route_type"] = route_type
        scenario["observed_route_type"] = scenario["route_type"]
        scenario["route_type"] = route_type
        candidates.append(scenario)

    return pd.concat(candidates, ignore_index=True)


def score_route_type_candidates(
    candidate_df: pd.DataFrame,
    eta_model: object,
    graph: nx.DiGraph,
    train_df: pd.DataFrame,
    assumptions: RouteCostAssumptions,
    embedding_dim: int = 16,
) -> pd.DataFrame:
    feature_df = add_graph_features(
        candidate_df,
        graph,
        embedding_dim=embedding_dim,
        hub_metric_trip_df=train_df,
    )
    feature_df["predicted_eta_minutes"] = eta_model.predict(feature_df)
    distance = feature_df["actual_distance_to_destination"].fillna(feature_df["osrm_distance"])
    feature_df["estimated_transport_cost"] = estimate_route_cost(
        feature_df["candidate_route_type"],
        distance,
        assumptions,
    )
    feature_df["sla_target_minutes"] = feature_df["osrm_time"] * assumptions.sla_multiplier
    feature_df["predicted_late_minutes"] = (
        feature_df["predicted_eta_minutes"] - feature_df["sla_target_minutes"]
    ).clip(lower=0)
    feature_df["generalized_cost"] = (
        feature_df["estimated_transport_cost"]
        + assumptions.value_of_time_per_minute * feature_df["predicted_eta_minutes"]
        + assumptions.late_penalty_per_minute * feature_df["predicted_late_minutes"]
    )
    return feature_df


def build_route_type_decisions(candidate_scores: pd.DataFrame) -> pd.DataFrame:
    key_cols = [
        "trip_uuid",
        "source_center",
        "destination_center",
        "observed_route_type",
        "time_of_day",
        "day_of_week",
        "is_weekend",
        "osrm_time",
        "osrm_distance",
        "actual_distance_to_destination",
    ]
    source_context_cols = [
        "source_betweenness_centrality",
        "source_weighted_out_degree",
        "source_sla_breach_contribution_pct",
        "source_chokepoint_score",
    ]
    pivot = candidate_scores.pivot_table(
        index=key_cols + source_context_cols,
        columns="candidate_route_type",
        values=[
            "predicted_eta_minutes",
            "estimated_transport_cost",
            "predicted_late_minutes",
            "generalized_cost",
        ],
        aggfunc="first",
    )
    pivot.columns = [f"{metric}_{route_type}" for metric, route_type in pivot.columns]
    decisions = pivot.reset_index()

    decisions["recommended_route_type"] = np.where(
        decisions["generalized_cost_FTL"] <= decisions["generalized_cost_Carting"],
        "FTL",
        "Carting",
    )
    decisions["eta_minutes_saved_by_ftl"] = (
        decisions["predicted_eta_minutes_Carting"] - decisions["predicted_eta_minutes_FTL"]
    )
    decisions["incremental_cost_of_ftl"] = (
        decisions["estimated_transport_cost_FTL"] - decisions["estimated_transport_cost_Carting"]
    )
    decisions["generalized_savings_vs_observed"] = np.where(
        decisions["observed_route_type"].astype("string").str.lower().eq("ftl"),
        decisions["generalized_cost_FTL"],
        decisions["generalized_cost_Carting"],
    ) - np.where(
        decisions["recommended_route_type"].eq("FTL"),
        decisions["generalized_cost_FTL"],
        decisions["generalized_cost_Carting"],
    )
    decisions["recommend_route_change"] = (
        decisions["recommended_route_type"] != decisions["observed_route_type"]
    )
    decisions["distance_band"] = pd.cut(
        decisions["osrm_distance"],
        bins=[-0.01, 25, 75, 150, 300, np.inf],
        labels=["0-25km", "25-75km", "75-150km", "150-300km", "300km+"],
    ).astype("string")
    decisions["source_graph_position"] = pd.qcut(
        decisions["source_chokepoint_score"].rank(method="first"),
        q=4,
        labels=["low", "medium", "high", "critical"],
    ).astype("string")

    return decisions.sort_values(
        ["generalized_savings_vs_observed", "eta_minutes_saved_by_ftl"],
        ascending=[False, False],
    ).reset_index(drop=True)


def summarize_decision_rules(decisions: pd.DataFrame) -> pd.DataFrame:
    rules = (
        decisions.groupby(
            ["distance_band", "time_of_day", "source_graph_position"],
            dropna=False,
            observed=True,
        )
        .agg(
            shipments=("trip_uuid", "nunique"),
            ftl_recommendation_share=(
                "recommended_route_type",
                lambda value: float((value == "FTL").mean()),
            ),
            avg_eta_minutes_saved_by_ftl=("eta_minutes_saved_by_ftl", "mean"),
            avg_incremental_cost_of_ftl=("incremental_cost_of_ftl", "mean"),
            avg_generalized_savings=("generalized_savings_vs_observed", "mean"),
            route_change_share=("recommend_route_change", "mean"),
        )
        .reset_index()
    )
    rules["primary_decision"] = np.where(
        rules["ftl_recommendation_share"] >= 0.60,
        "Prefer FTL",
        np.where(rules["ftl_recommendation_share"] <= 0.40, "Prefer Carting", "Review case-by-case"),
    )
    return rules.sort_values(
        ["avg_generalized_savings", "shipments"],
        ascending=[False, False],
    ).reset_index(drop=True)


def run_route_type_decision_framework(
    trip_df: pd.DataFrame,
    model_dir: str | Path,
    embedding_dim: int = 16,
    random_state: int = 42,
    assumptions: RouteCostAssumptions | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    assumptions = assumptions or RouteCostAssumptions()
    eta_model, train_graph, test_df = train_route_type_eta_model(
        trip_df,
        model_dir=model_dir,
        embedding_dim=embedding_dim,
        random_state=random_state,
    )
    train_df, _ = split_train_test(trip_df)
    candidates = build_route_type_counterfactuals(test_df)
    candidate_scores = score_route_type_candidates(
        candidates,
        eta_model=eta_model,
        graph=train_graph,
        train_df=train_df,
        assumptions=assumptions,
        embedding_dim=embedding_dim,
    )
    decisions = build_route_type_decisions(candidate_scores)
    rules = summarize_decision_rules(decisions)
    return decisions, rules
