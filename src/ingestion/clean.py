"""Ingestion: raw CSV (read once) -> cleaned, typed, partitioned Parquet.

Outputs
  data/processed/order_items/  fact table, one row per order item, partitioned by
                               order_year / order_month (37 partitions -> partition
                               pruning for time-based queries)
  data/processed/dim_product/  118-row product dimension (broadcast-joined downstream)
  results/ingestion/ingestion_report.json

Decisions (evidence in docs/DATA_PROFILE.md):
  - explicit schema (types from the Phase-1 profile) + FAILFAST, no schema inference
  - drop PII, constant, near-empty and exact-duplicate columns (section 4)
  - KEEP the leaky columns (real_shipping_days, delivery_status, order_status,
    shipping_ts) in the fact table: they are needed for labels and for the labelled
    leaky run. The leakage guard keeps them out of feature vectors.
  - trim all strings (e.g. product names have trailing spaces: "Smart watch ")
  - timestamps parsed as TIMESTAMP_NTZ (no zone in the source)
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType

from src.common.io import read_raw_main, write_parquet
from src.common.logging_utils import get_logger
from src.evaluation.reporting import save_json, task_results_dir

log = get_logger(__name__)

S, I, D = StringType(), IntegerType(), DoubleType()

# Exact header order of DataCoSupplyChainDataset.csv with the types found in Phase 1.
RAW_SCHEMA = StructType([StructField(name, dtype, True) for name, dtype in [
    ("Type", S), ("Days for shipping (real)", I), ("Days for shipment (scheduled)", I),
    ("Benefit per order", D), ("Sales per customer", D), ("Delivery Status", S),
    ("Late_delivery_risk", I), ("Category Id", I), ("Category Name", S), ("Customer City", S),
    ("Customer Country", S), ("Customer Email", S), ("Customer Fname", S), ("Customer Id", I),
    ("Customer Lname", S), ("Customer Password", S), ("Customer Segment", S), ("Customer State", S),
    ("Customer Street", S), ("Customer Zipcode", I), ("Department Id", I), ("Department Name", S),
    ("Latitude", D), ("Longitude", D), ("Market", S), ("Order City", S), ("Order Country", S),
    ("Order Customer Id", I), ("order date (DateOrders)", S), ("Order Id", I),
    ("Order Item Cardprod Id", I), ("Order Item Discount", D), ("Order Item Discount Rate", D),
    ("Order Item Id", I), ("Order Item Product Price", D), ("Order Item Profit Ratio", D),
    ("Order Item Quantity", I), ("Sales", D), ("Order Item Total", D), ("Order Profit Per Order", D),
    ("Order Region", S), ("Order State", S), ("Order Status", S), ("Order Zipcode", I),
    ("Product Card Id", I), ("Product Category Id", I), ("Product Description", S),
    ("Product Image", S), ("Product Name", S), ("Product Price", D), ("Product Status", I),
    ("shipping date (DateOrders)", S), ("Shipping Mode", S),
]])

# raw name -> clean snake_case name, for every column that is KEPT.
RENAMES: dict[str, str] = {
    "Order Item Id": "order_item_id",
    "Order Id": "order_id",
    "Customer Id": "customer_id",
    "Product Card Id": "product_id",
    "Type": "payment_type",
    "Shipping Mode": "shipping_mode",
    "Days for shipment (scheduled)": "scheduled_shipping_days",
    "Days for shipping (real)": "real_shipping_days",        # LEAKY for late delivery
    "Delivery Status": "delivery_status",                     # LEAKY
    "Late_delivery_risk": "late_delivery_risk",               # target
    "Order Status": "order_status",                           # post-placement; fraud label source
    "Customer Segment": "customer_segment",
    "Customer City": "customer_city",
    "Customer State": "customer_state",
    "Customer Country": "customer_country",
    "Latitude": "store_latitude",      # the description file says these locate the STORE
    "Longitude": "store_longitude",
    "Market": "market",
    "Order Region": "order_region",
    "Order Country": "order_country",
    "Order State": "order_state",
    "Order City": "order_city",
    "Product Price": "product_price",
    "Order Item Quantity": "order_item_quantity",
    "Order Item Discount": "order_item_discount",
    "Order Item Discount Rate": "order_item_discount_rate",
    "Sales": "sales",
    "Order Item Total": "order_item_total",
    "Order Item Profit Ratio": "order_item_profit_ratio",     # questionable (ablation only)
    "Order Profit Per Order": "order_profit",                 # questionable (ablation only)
    "Product Name": "product_name",
    "Category Id": "category_id",
    "Category Name": "category_name",
    "Department Id": "department_id",
    "Department Name": "department_name",
}

ORDER_DATE_RAW = "order date (DateOrders)"
SHIP_DATE_RAW = "shipping date (DateOrders)"

# Dropped columns and why (written to the ingestion report).
DROPPED: dict[str, str] = {
    "Customer Email": "PII; constant 'XXXXXXXXX'",
    "Customer Password": "PII; constant 'XXXXXXXXX'",
    "Customer Fname": "PII",
    "Customer Lname": "PII",
    "Customer Street": "PII",
    "Customer Zipcode": "PII (quasi-identifier)",
    "Product Description": "100% null",
    "Product Status": "constant 0",
    "Order Zipcode": "86.2% null",
    "Benefit per order": "exact copy of Order Profit Per Order",
    "Sales per customer": "exact copy of Order Item Total",
    "Order Item Product Price": "exact copy of Product Price",
    "Order Customer Id": "exact copy of Customer Id",
    "Order Item Cardprod Id": "exact copy of Product Card Id",
    "Product Category Id": "exact copy of Category Id",
    "Product Image": "1:1 with Product Name (URL)",
}

PRODUCT_DIM_COLS = ["product_id", "product_name", "category_id", "category_name", "department_id", "department_name"]
PARTITION_COLS = ["order_year", "order_month"]


def clean_raw(raw: DataFrame, datetime_format: str) -> tuple[DataFrame, DataFrame]:
    """Pure transformation (no I/O, unit-tested): raw DataFrame -> (fact, dim_product)."""
    missing = set(RENAMES) | {ORDER_DATE_RAW, SHIP_DATE_RAW}
    missing -= set(raw.columns)
    if missing:
        raise ValueError(f"raw data is missing expected columns: {sorted(missing)}")

    string_raw = {f.name for f in raw.schema.fields if isinstance(f.dataType, StringType)}

    def clean_col(raw_name: str) -> F.Column:
        col = F.col(f"`{raw_name}`")
        return F.trim(col) if raw_name in string_raw else col

    fmt = F.lit(datetime_format)
    df = raw.select(
        *[clean_col(r).alias(c) for r, c in RENAMES.items()],
        # try_to_timestamp returns NULL instead of raising (Spark 4 ANSI mode); NULLs are
        # counted and rejected in ingest() so a format problem cannot pass silently.
        F.try_to_timestamp(F.trim(F.col(f"`{ORDER_DATE_RAW}`")), fmt).alias("order_ts"),
        F.try_to_timestamp(F.trim(F.col(f"`{SHIP_DATE_RAW}`")), fmt).alias("shipping_ts"),  # LEAKY
    )
    df = (df.withColumn("order_date", F.to_date("order_ts"))
            .withColumn("order_year", F.year("order_ts"))
            .withColumn("order_month", F.month("order_ts")))

    dim_product = df.select(*PRODUCT_DIM_COLS).distinct()
    # Product attributes move to the dimension table; the fact keeps only product_id.
    fact = df.drop(*[c for c in PRODUCT_DIM_COLS if c != "product_id"])
    return fact, dim_product


def check_product_dimension(dim_product: DataFrame) -> int:
    """A dimension needs exactly one row per key. Returns the number of products."""
    dupes = dim_product.groupBy("product_id").count().where(F.col("count") > 1)
    n_dupes = dupes.count()
    if n_dupes:
        sample = [r["product_id"] for r in dupes.limit(5).collect()]
        raise ValueError(f"{n_dupes} product_id(s) map to more than one name/category/department, e.g. {sample}")
    return dim_product.count()


def ingest(spark: SparkSession, cfg: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    raw = read_raw_main(spark, cfg, schema=RAW_SCHEMA)
    rows_in = raw.count()
    log.info("Raw rows read: %d", rows_in)

    fact, dim_product = clean_raw(raw, cfg["raw"]["datetime_format"])
    fact = fact.cache()

    bad_ts = fact.where(F.col("order_ts").isNull() | F.col("shipping_ts").isNull()).count()
    if bad_ts:
        raise ValueError(f"{bad_ts} rows have an unparseable order/shipping timestamp")
    rows_out = fact.count()
    if rows_out != rows_in:
        raise ValueError(f"row count changed during cleaning: {rows_in} -> {rows_out}")

    n_products = check_product_dimension(dim_product)

    # One task per (year, month) before the write -> one file per partition directory
    # instead of up to shuffle_partitions small files in each.
    t_write = time.perf_counter()
    write_parquet(fact.repartition(*PARTITION_COLS), cfg["paths"]["order_items"], partition_by=PARTITION_COLS)
    write_parquet(dim_product.coalesce(1), cfg["paths"]["dim_product"])
    write_s = time.perf_counter() - t_write

    n_partitions = fact.select(*PARTITION_COLS).distinct().count()
    fact.unpersist()

    report = {
        "rows_in": rows_in,
        "rows_out": rows_out,
        "fact_columns": fact.columns,
        "dim_product_rows": n_products,
        "dim_product_columns": PRODUCT_DIM_COLS,
        "partition_columns": PARTITION_COLS,
        "n_partitions": n_partitions,
        "dropped_columns": DROPPED,
        "outputs": {"order_items": cfg["paths"]["order_items"], "dim_product": cfg["paths"]["dim_product"]},
        "parquet_size_mb": {k: _dir_size_mb(cfg["paths"][k]) for k in ("order_items", "dim_product")},
        "write_seconds": round(write_s, 1),
        "total_seconds": round(time.perf_counter() - t0, 1),
    }
    save_json(report, task_results_dir(cfg, "ingestion") / "ingestion_report.json")
    log.info("Ingestion done: %s rows, %s partitions, %.1fs", rows_out, n_partitions, report["total_seconds"])
    return report


def _dir_size_mb(path: str) -> float:
    p = Path(path)
    return round(sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 2**20, 2) if p.exists() else 0.0
