"""Shared feature-building helpers: read the Parquet star schema, calendar and rolling-window features."""
from __future__ import annotations

from typing import Any

from pyspark.sql import DataFrame, SparkSession, Window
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


# Rolling-window order volume: feature name -> (column the count is restricted to, or None for all
# orders; window length in days). Each value counts the orders placed in the window BEFORE the order.
ORDER_VOLUME_WINDOWS: dict[str, tuple[str | None, int]] = {
    "roll_orders_1d": (None, 1),
    "roll_orders_7d": (None, 7),
    "roll_orders_1d_same_mode": ("shipping_mode", 1),
    "roll_orders_7d_same_mode": ("shipping_mode", 7),
    "roll_orders_1d_same_market": ("market", 1),
    "roll_orders_7d_same_market": ("market", 7),
}


def add_order_volume_features(df: DataFrame, ts_col: str = "order_ts") -> DataFrame:
    """Rolling-window workload features, one value per order, joined back onto every item row.

    For each order: how many orders were placed in the 1 or 7 days before it, overall and with the
    same shipping mode or market. The window is rangeBetween(-days, -1 second) over the order time,
    so it stops just before the order and never includes it. Only order times are used, never a
    label, and every counted order was placed earlier, so the value is known at checkout.
    Orders in the first days of the data have shorter histories, so their counts are lower.
    """
    by = sorted({c for c, _ in ORDER_VOLUME_WINDOWS.values() if c})
    # Order times are TIMESTAMP_NTZ; the session time zone is UTC, so seconds have no DST jumps.
    orders = df.select("order_id", F.col(ts_col).cast("timestamp_ltz").cast("long").alias("_t"), *by).distinct()
    for name, (part, days) in ORDER_VOLUME_WINDOWS.items():
        # Overall counts use one constant partition: one order row per order (~66k), so a single
        # sorted partition is cheap; the per-mode and per-market windows run in parallel.
        w = Window.partitionBy(F.col(part) if part else F.lit(1)).orderBy("_t").rangeBetween(-days * 86400, -1)
        orders = orders.withColumn(name, F.count(F.lit(1)).over(w).cast("double"))
    return df.join(orders.drop("_t", *by), on="order_id", how="left")


def before_regime_break(df: DataFrame, cfg: dict[str, Any], date_col: str = "order_date") -> DataFrame:
    return df.where(F.col(date_col) < F.to_date(F.lit(cfg["time"]["regime_break"])))
