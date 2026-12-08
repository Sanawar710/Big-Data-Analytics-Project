"""RFM-style customer features for segmentation (Member 3).

Recency (days since last order), Frequency (number of orders), Monetary (total
spend) plus behaviour: average order value / size / discount, tenure, and the share
of spend per department. Heavy-tailed counts are log1p-transformed before scaling
(43% of customers have exactly one order).
"""
from __future__ import annotations

import re
from typing import Any

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.features.base import before_regime_break, read_fact_with_products


def _share_col(dept: str) -> str:
    return "share_" + re.sub(r"[^a-z0-9]+", "_", dept.lower()).strip("_")


def build_customer_rfm(spark: SparkSession, cfg: dict[str, Any], task: dict[str, Any]) -> tuple[DataFrame, list[str]]:
    """Returns (one row per customer, list of feature columns to cluster on)."""
    items = read_fact_with_products(spark, cfg)
    if task.get("pre_break_only"):
        items = before_regime_break(items, cfg)

    # Recency is measured from the day after the last order in the data.
    ref_date = items.agg(F.date_add(F.max("order_date"), 1)).first()[0]

    orders = items.groupBy("customer_id", "order_id").agg(
        F.first("order_date").alias("order_date"),
        F.sum("order_item_total").alias("order_value"),
        F.sum("order_item_quantity").alias("order_qty"),
        F.avg("order_item_discount_rate").alias("order_discount_rate"),
    )
    cust = orders.groupBy("customer_id").agg(
        F.datediff(F.lit(ref_date), F.max("order_date")).alias("recency_days"),
        F.count(F.lit(1)).alias("frequency"),
        F.sum("order_value").alias("monetary"),
        F.avg("order_value").alias("avg_order_value"),
        F.avg("order_qty").alias("avg_items_per_order"),
        F.avg("order_discount_rate").alias("avg_discount_rate"),
        F.datediff(F.max("order_date"), F.min("order_date")).alias("tenure_days"),
    )
    cust = (cust.withColumn("log_recency_days", F.log1p("recency_days"))
                .withColumn("log_frequency", F.log1p("frequency"))
                .withColumn("log_monetary", F.log1p("monetary")))

    feature_cols = list(task["features"])
    if task.get("use_department_shares", True):
        # Explicit pivot values (small, collected once) avoid an extra pass to discover them.
        depts = sorted(r[0] for r in items.select("department_name").distinct().collect())
        spend = items.groupBy("customer_id").pivot("department_name", depts).agg(F.sum("order_item_total"))
        share_cols = []
        for d in depts:
            name = _share_col(d)
            spend = spend.withColumnRenamed(d, name)
            share_cols.append(name)
        cust = cust.join(spend, on="customer_id", how="left").fillna(0.0, subset=share_cols)
        for c in share_cols:
            # monetary > 0 for every customer (min item total 7.49); try_divide guards anyway.
            cust = cust.withColumn(c, F.coalesce(F.try_divide(F.col(c), F.col("monetary")), F.lit(0.0)))
        feature_cols += share_cols
    return cust, feature_cols
