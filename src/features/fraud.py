"""Features for suspected-fraud detection (Member 2).

One row per ORDER (fraud is a property of the order; Order Status is constant within
every order). Label = 1 if Order Status == SUSPECTED_FRAUD.
"""
from __future__ import annotations

from typing import Any

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from src.features.base import add_calendar_features, read_fact_with_products

# Attributes that are constant within an order: take them once per order.
ORDER_LEVEL_COLS = [
    "customer_id", "order_ts", "order_date", "payment_type", "shipping_mode", "scheduled_shipping_days",
    "customer_segment", "customer_state", "customer_country", "market", "order_region", "order_country",
    "store_latitude", "store_longitude",
]


def build_fraud_frame(spark: SparkSession, cfg: dict[str, Any], fraud_status: str = "SUSPECTED_FRAUD") -> DataFrame:
    items = read_fact_with_products(spark, cfg)

    orders = items.groupBy("order_id").agg(
        *[F.first(c).alias(c) for c in ORDER_LEVEL_COLS],
        F.count(F.lit(1)).alias("n_items"),
        F.sum("order_item_quantity").alias("total_quantity"),
        F.countDistinct("product_id").alias("n_distinct_products"),
        F.countDistinct("department_name").alias("n_distinct_departments"),
        F.sum("sales").alias("order_sales"),
        F.sum("order_item_discount").alias("order_discount"),
        F.avg("order_item_discount_rate").alias("avg_discount_rate"),
        F.max("product_price").alias("max_product_price"),
        F.max((F.col("order_status") == fraud_status).cast("double")).alias("label"),
    )

    # Customer history up to (not including) this order: available at order time.
    cust_w = Window.partitionBy("customer_id").orderBy("order_ts", "order_id")
    orders = (orders
              .withColumn("customer_prior_orders",
                          F.count(F.lit(1)).over(cust_w.rowsBetween(Window.unboundedPreceding, -1)))
              .withColumn("days_since_prev_order",
                          # -1 marks "first order" (VectorAssembler rejects NULLs)
                          F.coalesce(F.datediff("order_date", F.lag("order_date").over(cust_w)), F.lit(-1))))
    return add_calendar_features(orders)
