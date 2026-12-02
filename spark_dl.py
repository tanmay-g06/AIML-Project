from __future__ import annotations
from typing import Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from .domain import (
    HIGH_SPEED_RUNNING_MPS,
    HSR_DIST_NORM_M,
    MAX_PLAYER_SPEED_MPS,
    PITCH_LENGTH_M,
    PITCH_WIDTH_M,
    TOTAL_DIST_NORM_M,
)


class SpatioTemporalFatigueNet(nn.Module):
    def __init__(self, input_dim: int = 5, hidden_dim: int = 32, num_layers: int = 1):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.trajectory_head = nn.Sequential(
            nn.Linear(hidden_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 2),
        )
        self.fatigue_head = nn.Sequential(
            nn.Linear(hidden_dim, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid(),
        )

    def forward(self, seq_x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        _, h_n = self.gru(seq_x)
        last_hidden = h_n[-1]
        return self.trajectory_head(last_hidden), self.fatigue_head(last_hidden).squeeze(-1)


def compute_fatigue_from_pandas(
    df: pd.DataFrame,
    max_speed_mps: float = MAX_PLAYER_SPEED_MPS,
) -> pd.DataFrame:
    valid_mask = (
        df["x"].notna()
        & df["y"].notna()
        & df["speed"].notna()
        & df["x"].between(0.0, PITCH_LENGTH_M)
        & df["y"].between(0.0, PITCH_WIDTH_M)
        & df["speed"].between(0.0, max_speed_mps)
    )
    clean = df.loc[valid_mask].sort_values(["match_id", "player_id", "timestamp_ms"]).copy()

    dt_sec = clean.groupby(["match_id", "player_id"])["timestamp_ms"].diff().fillna(0.0) / 1000.0
    step_dist = clean["speed"] * dt_sec
    clean["step_dist_m"] = step_dist
    clean["hsr_dist_m"] = np.where(clean["speed"] >= HIGH_SPEED_RUNNING_MPS, step_dist, 0.0)

    agg = (
        clean.groupby(["match_id", "player_id"], as_index=False)
        .agg(
            total_distance_m=("step_dist_m", "sum"),
            hsr_distance_m=("hsr_dist_m", "sum"),
            peak_speed_mps=("speed", "max"),
        )
    )
    agg["fatigue_index"] = np.clip(
        (agg["total_distance_m"] / TOTAL_DIST_NORM_M) * 0.6
        + (agg["hsr_distance_m"] / HSR_DIST_NORM_M) * 0.4,
        0.0,
        1.0,
    )
    return agg


def run_spark_lake_audit(df: pd.DataFrame) -> pd.DataFrame:
    """Executes PySpark DataFrame window aggregation over Parquet/tracking records."""
    from pyspark.sql import SparkSession, Window
    import pyspark.sql.functions as F

    spark = (
        SparkSession.builder.master("local[*]")
        .appName("Assignment58_SportsLakeAudit")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    try:
        sdf = spark.createDataFrame(df)
        w = Window.partitionBy("match_id", "player_id").orderBy("timestamp_ms")

        audited = (
            sdf.filter(
                (F.col("x").between(0.0, PITCH_LENGTH_M))
                & (F.col("y").between(0.0, PITCH_WIDTH_M))
                & (F.col("speed").between(0.0, MAX_PLAYER_SPEED_MPS))
            )
            .withColumn("prev_ts", F.lag("timestamp_ms").over(w))
            .withColumn("dt_sec", F.coalesce((F.col("timestamp_ms") - F.col("prev_ts")) / 1000.0, F.lit(0.0)))
            .withColumn("step_dist_m", F.col("speed") * F.col("dt_sec"))
            .withColumn(
                "hsr_dist_m",
                F.when(F.col("speed") >= HIGH_SPEED_RUNNING_MPS, F.col("step_dist_m")).otherwise(0.0),
            )
            .groupBy("match_id", "player_id")
            .agg(
                F.sum("step_dist_m").alias("total_distance_m"),
                F.sum("hsr_dist_m").alias("hsr_distance_m"),
                F.max("speed").alias("peak_speed_mps"),
            )
        )
        res = audited.toPandas()
        res["fatigue_index"] = np.clip(
            (res["total_distance_m"] / TOTAL_DIST_NORM_M) * 0.6
            + (res["hsr_distance_m"] / HSR_DIST_NORM_M) * 0.4,
            0.0,
            1.0,
        )
        return res
    finally:
        spark.stop()
