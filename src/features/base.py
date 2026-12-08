"""Shared feature-building helpers: read the Parquet star schema, calendar features."""
from __future__ import annotations

from typing import Any

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.common.io import read_parquet


def read_fact_with_products(spark: SparkSession, cfg: dict[str, Any], fact_path: str | None = None) -> DataFrame:
    """Fact table joined with the product dimension.

    dim_product has 118 rows, so it is broadcast: every executor gets a full copy and
    the 180k-row (or 9M-row synthetic) fact table is joined without any shuffle.
    """
    fact = read_parquet(spark, fact_path or cfg["paths"]["order_items"])
    dim = read_parquet(spark, cfg["paths"]["dim_product"])
    return fact.join(F.broadcast(dim), on="product_id", how="left")


def add_calendar_features(df: DataFrame, ts_col: str = "order_ts") -> DataFrame:
    """Known at order time. The year is deliberately NOT a feature: with a time split
    the test year never appears in training, so a model could only extrapolate it."""
    return (df.withColumn("order_month_of_year", F.month(ts_col))
              .withColumn("order_day_of_week", F.dayofweek(ts_col))
              .withColumn("order_hour", F.hour(ts_col)))


def before_regime_break(df: DataFrame, cfg: dict[str, Any], date_col: str = "order_date") -> DataFrame:
    return df.where(F.col(date_col) < F.to_date(F.lit(cfg["time"]["regime_break"])))
