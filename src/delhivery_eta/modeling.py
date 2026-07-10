from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from delhivery_eta.audit import compute_hub_metrics
from delhivery_eta.graph import build_directed_corridor_graph
from delhivery_eta.io import ensure_dir
from delhivery_eta.preprocessing import build_corridor_strata_weights


BASELINE_NUMERIC_FEATURES = [
    "osrm_time",
    "osrm_distance",
    "actual_distance_to_destination",
    "segment_count",
    "start_scan_to_end_scan",
    "cutoff_factor",
    "is_cutoff",
    "is_weekend",
]

BASELINE_CATEGORICAL_FEATURES = [
    "route_type",
    "time_of_day",
    "day_of_week",
]

GRAPH_EDGE_FEATURES = [
    "edge_median_delay_ratio",
    "edge_mean_delay_ratio",
    "edge_trip_count",
    "edge_median_actual_time",
    "edge_median_osrm_time",
    "edge_median_osrm_distance",
    "edge_delayed_trip_share",
    "edge_strata_delay_ratio",
]

HUB_FEATURES = [
    "betweenness_centrality",
    "in_degree",
    "out_degree",
    "weighted_in_degree",
    "weighted_out_degree",
    "clustering_coefficient",
    "graph_trip_volume",
    "sla_breach_contribution_pct",
    "chokepoint_score",
]


def split_train_test(trip_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    data_values = trip_df["data"].astype("string").str.lower()
    train_df = trip_df[data_values.eq("training")].copy()
    test_df = trip_df[data_values.eq("test")].copy()

    if train_df.empty or test_df.empty:
        ordered = trip_df.sort_values("od_start_time", kind="mergesort")
        split_index = int(len(ordered) * 0.8)
        train_df = ordered.iloc[:split_index].copy()
        test_df = ordered.iloc[split_index:].copy()

    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def make_regression_pipeline(
    numeric_features: list[str],
    categorical_features: list[str],
    random_state: int = 42,
    n_estimators: int = 500,
    min_samples_leaf: int = 2,
    max_features: float | str = 0.7,
) -> Pipeline:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        n_jobs=-1,
        random_state=random_state,
    )
    return Pipeline(steps=[("preprocess", preprocessor), ("model", model)])


def build_node_embeddings(
    graph: nx.DiGraph,
    embedding_dim: int = 16,
    random_state: int = 42,
) -> pd.DataFrame:
    nodes = sorted(graph.nodes())
    if not nodes:
        return pd.DataFrame(columns=["facility"])

    adjacency = nx.to_numpy_array(graph, nodelist=nodes, weight="trip_count")
    adjacency = np.log1p(adjacency + adjacency.T)

    max_components = max(1, min(embedding_dim, len(nodes) - 1, adjacency.shape[1] - 1))
    if len(nodes) == 1:
        embeddings = np.zeros((1, embedding_dim))
    else:
        svd = TruncatedSVD(n_components=max_components, random_state=random_state)
        embeddings = svd.fit_transform(adjacency)
        if max_components < embedding_dim:
            padding = np.zeros((len(nodes), embedding_dim - max_components))
            embeddings = np.hstack([embeddings, padding])

    columns = [f"node_emb_{idx:02d}" for idx in range(embedding_dim)]
    return pd.DataFrame(embeddings, columns=columns).assign(facility=nodes)


def _edge_attrs_for_row(graph: nx.DiGraph, row: pd.Series) -> dict[str, float]:
    attrs: dict[str, Any] = graph.get_edge_data(row["source_center"], row["destination_center"], default={})
    strata_ratio = np.nan
    encoded = attrs.get("delay_ratio_by_stratum")
    if encoded:
        try:
            strata = json.loads(encoded)
            strata_ratio = strata.get(f"{row['route_type']}|{row['time_of_day']}", np.nan)
        except (json.JSONDecodeError, TypeError):
            strata_ratio = np.nan

    return {
        "edge_median_delay_ratio": attrs.get("median_delay_ratio", np.nan),
        "edge_mean_delay_ratio": attrs.get("mean_delay_ratio", np.nan),
        "edge_trip_count": attrs.get("trip_count", np.nan),
        "edge_median_actual_time": attrs.get("median_actual_time", np.nan),
        "edge_median_osrm_time": attrs.get("median_osrm_time", np.nan),
        "edge_median_osrm_distance": attrs.get("median_osrm_distance", np.nan),
        "edge_delayed_trip_share": attrs.get("delayed_trip_share", np.nan),
        "edge_strata_delay_ratio": strata_ratio,
    }


def add_graph_features(
    trip_df: pd.DataFrame,
    graph: nx.DiGraph,
    embedding_dim: int = 16,
    hub_metric_trip_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    graph_df = trip_df.copy()
    embeddings = build_node_embeddings(graph, embedding_dim=embedding_dim)
    emb_cols = [column for column in embeddings.columns if column.startswith("node_emb_")]

    source_embeddings = embeddings.rename(
        columns={"facility": "source_center", **{col: f"source_{col}" for col in emb_cols}}
    )
    destination_embeddings = embeddings.rename(
        columns={"facility": "destination_center", **{col: f"destination_{col}" for col in emb_cols}}
    )

    graph_df = graph_df.merge(source_embeddings, on="source_center", how="left")
    graph_df = graph_df.merge(destination_embeddings, on="destination_center", how="left")

    hub_metrics = compute_hub_metrics(
        graph,
        hub_metric_trip_df if hub_metric_trip_df is not None else trip_df,
    )
    hub_feature_cols = ["facility", *HUB_FEATURES]
    source_hubs = hub_metrics[hub_feature_cols].rename(
        columns={"facility": "source_center", **{col: f"source_{col}" for col in HUB_FEATURES}}
    )
    destination_hubs = hub_metrics[hub_feature_cols].rename(
        columns={"facility": "destination_center", **{col: f"destination_{col}" for col in HUB_FEATURES}}
    )
    graph_df = graph_df.merge(source_hubs, on="source_center", how="left")
    graph_df = graph_df.merge(destination_hubs, on="destination_center", how="left")

    edge_features = graph_df.apply(lambda row: _edge_attrs_for_row(graph, row), axis=1, result_type="expand")
    graph_df = pd.concat([graph_df, edge_features], axis=1)

    for col in emb_cols:
        source_col = f"source_{col}"
        dest_col = f"destination_{col}"
        graph_df[f"emb_absdiff_{col}"] = (graph_df[source_col] - graph_df[dest_col]).abs()

    return graph_df


def graph_numeric_features(embedding_dim: int = 16) -> list[str]:
    embedding_features = []
    for idx in range(embedding_dim):
        col = f"node_emb_{idx:02d}"
        embedding_features.extend(
            [
                f"source_{col}",
                f"destination_{col}",
                f"emb_absdiff_{col}",
            ]
        )

    hub_features = []
    for prefix in ["source", "destination"]:
        hub_features.extend([f"{prefix}_{col}" for col in HUB_FEATURES])

    return BASELINE_NUMERIC_FEATURES + GRAPH_EDGE_FEATURES + hub_features + embedding_features


def evaluate_predictions(
    y_true: pd.Series,
    y_pred: np.ndarray,
    model_name: str,
) -> dict[str, float | str]:
    y_true_array = y_true.to_numpy(dtype=float)
    absolute_percentage_error = np.abs(y_pred - y_true_array) / np.clip(y_true_array, 1e-6, None)
    return {
        "model": model_name,
        "mae_minutes": float(mean_absolute_error(y_true_array, y_pred)),
        "within_15pct": float(np.mean(absolute_percentage_error <= 0.15)),
        "mean_absolute_pct_error": float(np.mean(absolute_percentage_error)),
        "prediction_count": int(len(y_true_array)),
    }


def train_and_evaluate_eta_models(
    trip_df: pd.DataFrame,
    graph: nx.DiGraph,
    model_dir: str | Path,
    embedding_dim: int = 16,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    model_dir = ensure_dir(model_dir)
    train_df, test_df = split_train_test(trip_df)
    train_strata = build_corridor_strata_weights(train_df)
    train_graph = build_directed_corridor_graph(
        train_df,
        train_strata,
        min_trips_per_edge=1,
    )

    baseline = make_regression_pipeline(
        BASELINE_NUMERIC_FEATURES,
        BASELINE_CATEGORICAL_FEATURES,
        random_state=random_state,
    )
    baseline.fit(train_df, train_df["actual_time"])
    baseline_predictions = baseline.predict(test_df)

    graph_train_df = add_graph_features(
        train_df,
        train_graph,
        embedding_dim=embedding_dim,
        hub_metric_trip_df=train_df,
    )
    graph_test_df = add_graph_features(
        test_df,
        train_graph,
        embedding_dim=embedding_dim,
        hub_metric_trip_df=train_df,
    )
    graph_features = graph_numeric_features(embedding_dim)
    graph_model = make_regression_pipeline(
        graph_features,
        BASELINE_CATEGORICAL_FEATURES,
        random_state=random_state,
    )
    graph_model.fit(graph_train_df, graph_train_df["actual_time"])
    graph_predictions = graph_model.predict(graph_test_df)

    metrics = pd.DataFrame(
        [
            evaluate_predictions(test_df["actual_time"], baseline_predictions, "baseline_random_forest"),
            evaluate_predictions(graph_test_df["actual_time"], graph_predictions, "graph_enhanced_random_forest"),
        ]
    )
    baseline_mae = metrics.loc[metrics["model"].eq("baseline_random_forest"), "mae_minutes"].iloc[0]
    graph_mae = metrics.loc[metrics["model"].eq("graph_enhanced_random_forest"), "mae_minutes"].iloc[0]
    metrics["mae_improvement_vs_baseline_pct"] = np.where(
        metrics["model"].eq("graph_enhanced_random_forest") & (baseline_mae > 0),
        (baseline_mae - graph_mae) / baseline_mae,
        0.0,
    )

    predictions = graph_test_df[
        [
            "trip_uuid",
            "source_center",
            "destination_center",
            "route_type",
            "time_of_day",
            "actual_time",
            "osrm_time",
        ]
    ].copy()
    predictions["baseline_prediction"] = baseline_predictions
    predictions["graph_prediction"] = graph_predictions
    predictions["baseline_abs_error"] = (predictions["baseline_prediction"] - predictions["actual_time"]).abs()
    predictions["graph_abs_error"] = (predictions["graph_prediction"] - predictions["actual_time"]).abs()

    joblib.dump(baseline, Path(model_dir) / "baseline_eta_random_forest.joblib")
    joblib.dump(graph_model, Path(model_dir) / "graph_enhanced_eta_random_forest.joblib")

    return metrics, predictions
