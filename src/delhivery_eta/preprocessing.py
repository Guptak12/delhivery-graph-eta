from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


EPSILON = 1e-6
TIME_BINS = [-1, 5, 11, 16, 20, 23]
TIME_LABELS = ["late_night", "morning", "afternoon", "evening", "night"]


EXPECTED_COLUMNS = {
    "data",
    "trip_creation_time",
    "route_schedule_uuid",
    "route_type",
    "trip_uuid",
    "source_center",
    "source_name",
    "destination_center",
    "destination_name",
    "od_start_time",
    "od_end_time",
    "start_scan_to_end_scan",
    "is_cutoff",
    "cutoff_factor",
    "cutoff_timestamp",
    "actual_distance_to_destination",
    "actual_time",
    "osrm_time",
    "osrm_distance",
    "factor",
    "segment_actual_time",
    "segment_osrm_time",
    "segment_osrm_distance",
    "segment_factor",
}


def validate_columns(df: pd.DataFrame) -> None:
    missing = sorted(EXPECTED_COLUMNS.difference(df.columns))
    if missing:
        raise ValueError(f"Input file is missing required columns: {missing}")


def safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denominator = denominator.replace(0, np.nan)
    return numerator / denominator.clip(lower=EPSILON)


def parse_datetimes(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    for column in columns:
        df[column] = pd.to_datetime(df[column], errors="coerce", utc=False)
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    reference_time = df["od_start_time"].fillna(df["trip_creation_time"])
    df["start_hour"] = reference_time.dt.hour
    df["day_of_week"] = reference_time.dt.day_name()
    df["is_weekend"] = reference_time.dt.dayofweek.isin([5, 6]).astype("int8")
    df["time_of_day"] = pd.cut(
        df["start_hour"],
        bins=TIME_BINS,
        labels=TIME_LABELS,
        ordered=True,
    ).astype("string")
    return df


def clean_delivery_data(input_path: str | Path) -> pd.DataFrame:
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(
            f"Could not find input file: {input_path}. "
            "Place delivery_data.csv in data/raw/ or pass --input with the correct path."
        )

    df = pd.read_csv(input_path)
    validate_columns(df)

    df = df.drop_duplicates().copy()

    df = parse_datetimes(
        df,
        ["trip_creation_time", "od_start_time", "od_end_time", "cutoff_timestamp"],
    )

    id_columns = [
        "data",
        "route_schedule_uuid",
        "route_type",
        "trip_uuid",
        "source_center",
        "source_name",
        "destination_center",
        "destination_name",
    ]
    for column in id_columns:
        df[column] = (
            df[column]
            .astype("string")
            .str.strip()
            .replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
        )

    numeric_columns = [
        "start_scan_to_end_scan",
        "cutoff_factor",
        "actual_distance_to_destination",
        "actual_time",
        "osrm_time",
        "osrm_distance",
        "factor",
        "segment_actual_time",
        "segment_osrm_time",
        "segment_osrm_distance",
        "segment_factor",
    ]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["is_cutoff"] = (
        df["is_cutoff"]
        .astype("string")
        .str.lower()
        .map(
            {
                "true": 1,
                "1": 1,
                "1.0": 1,
                "yes": 1,
                "y": 1,
                "false": 0,
                "0": 0,
                "0.0": 0,
                "no": 0,
                "n": 0,
            }
        )
        .fillna(0)
        .astype("int8")
    )

    df = df.dropna(
        subset=["trip_uuid", "source_center", "destination_center", "route_type"]
    )
    df = df[df["source_center"] != df["destination_center"]].copy()

    df["segment_actual_time"] = df["segment_actual_time"].fillna(df["actual_time"])
    df["segment_osrm_time"] = df["segment_osrm_time"].fillna(df["osrm_time"])
    df["segment_osrm_distance"] = df["segment_osrm_distance"].fillna(
        df["osrm_distance"]
    )

    valid_measure_mask = (
        df["segment_actual_time"].gt(0)
        & df["segment_osrm_time"].gt(0)
        & df["segment_osrm_distance"].ge(0)
    )
    df = df[valid_measure_mask].copy()

    df = add_time_features(df)
    df["segment_delay_ratio"] = safe_ratio(
        df["segment_actual_time"],
        df["segment_osrm_time"],
    )

    lower, upper = df["segment_delay_ratio"].quantile([0.01, 0.99])
    df["segment_delay_ratio_winsorized"] = df["segment_delay_ratio"].clip(lower, upper)

    return df.reset_index(drop=True)


def build_trip_corridor_level(clean_df: pd.DataFrame) -> pd.DataFrame:
    group_keys = [
        "data",
        "trip_uuid",
        "route_schedule_uuid",
        "route_type",
        "source_center",
        "source_name",
        "destination_center",
        "destination_name",
        "time_of_day",
        "day_of_week",
        "is_weekend",
    ]

    trip_df = (
        clean_df.groupby(group_keys, dropna=False, observed=True)
        .agg(
            trip_creation_time=("trip_creation_time", "min"),
            od_start_time=("od_start_time", "min"),
            od_end_time=("od_end_time", "max"),
            segment_count=("segment_actual_time", "size"),
            actual_time=("segment_actual_time", "sum"),
            osrm_time=("segment_osrm_time", "sum"),
            osrm_distance=("segment_osrm_distance", "sum"),
            actual_distance_to_destination=("actual_distance_to_destination", "max"),
            start_scan_to_end_scan=("start_scan_to_end_scan", "max"),
            cutoff_factor=("cutoff_factor", "max"),
            is_cutoff=("is_cutoff", "max"),
        )
        .reset_index()
    )

    trip_df["actual_distance_to_destination"] = trip_df[
        "actual_distance_to_destination"
    ].fillna(trip_df["osrm_distance"])
    trip_df["delay_ratio"] = safe_ratio(trip_df["actual_time"], trip_df["osrm_time"])
    trip_df["delay_minutes"] = trip_df["actual_time"] - trip_df["osrm_time"]
    trip_df["is_chronically_delayed"] = (trip_df["delay_ratio"] > 1.20).astype("int8")

    lower, upper = trip_df["delay_ratio"].quantile([0.01, 0.99])
    trip_df["delay_ratio_winsorized"] = trip_df["delay_ratio"].clip(lower, upper)

    return trip_df.reset_index(drop=True)


def build_corridor_strata_weights(trip_df: pd.DataFrame) -> pd.DataFrame:
    strata = (
        trip_df.groupby(
            ["source_center", "destination_center", "route_type", "time_of_day"],
            dropna=False,
            observed=True,
        )
        .agg(
            trip_count=("trip_uuid", "nunique"),
            median_delay_ratio=("delay_ratio_winsorized", "median"),
            mean_delay_ratio=("delay_ratio_winsorized", "mean"),
            p75_delay_ratio=("delay_ratio_winsorized", lambda x: x.quantile(0.75)),
            median_actual_time=("actual_time", "median"),
            median_osrm_time=("osrm_time", "median"),
            total_delay_minutes=("delay_minutes", "sum"),
            delayed_trip_share=("is_chronically_delayed", "mean"),
        )
        .reset_index()
    )

    strata["edge_weight"] = strata["median_delay_ratio"]
    strata["corridor_id"] = (
        strata["source_center"].astype(str)
        + " -> "
        + strata["destination_center"].astype(str)
    )

    return strata.sort_values(
        ["total_delay_minutes", "trip_count"],
        ascending=[False, False],
    ).reset_index(drop=True)
