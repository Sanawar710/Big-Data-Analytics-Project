"""Features for late-delivery prediction (Member 1).

One row per order item. Only information available when the order is placed is
turned into features; which columns are used is configured in
configs/classification.yaml and checked by src/common/leakage.py.
"""
from __future__ import annotations

from typing import Any

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from src.features.base import add_calendar_features, read_fact_with_products


def build_late_delivery_frame(spark: SparkSession, cfg: dict[str, Any], fact_path: str | None = None) -> DataFrame:
    df = read_fact_with_products(spark, cfg, fact_path)

    # Basket-level context: the whole basket is known at checkout, so these are
    # legitimate order-time features. Window functions avoid a separate groupBy + join.
    order_w = Window.partitionBy("order_id")
    df = (df.withColumn("order_n_items", F.count(F.lit(1)).over(order_w))
            .withColumn("order_total_value", F.sum("order_item_total").over(order_w))
            .withColumn("order_n_distinct_categories", F.size(F.collect_set("category_name").over(order_w))))

    df = add_calendar_features(df)
    # MLlib expects a double label column named 'label'.
    return df.withColumn("label", F.col("late_delivery_risk").cast("double"))
