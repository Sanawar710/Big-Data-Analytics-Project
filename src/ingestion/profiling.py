"""Phase-1 profiling of the raw DataCo files with PySpark.

Produces the numbers behind docs/DATA_PROFILE.md. Everything is computed with
Spark DataFrame aggregations; only small aggregated tables are brought to pandas
to be written as CSV/JSON under results/profile/.

Run via:  python scripts/run_profile.py
"""
from __future__ import annotations

import json
import time
from functools import reduce
from itertools import combinations
from pathlib import Path
from typing import Any

import pandas as pd
from pyspark.sql import Column, DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from src.common.io import read_raw_access_logs, read_raw_main
from src.common.logging_utils import get_logger
from src.common.spark_session import describe_environment

log = get_logger(__name__)

TARGET = "Late_delivery_risk"
ORDER_DATE = "order date (DateOrders)"
SHIP_DATE = "shipping date (DateOrders)"
REAL_DAYS = "Days for shipping (real)"
SCHED_DAYS = "Days for shipment (scheduled)"
NUMERIC_TYPES = ("int", "bigint", "smallint", "tinyint", "double", "float")


# --------------------------------------------------------------------------- helpers
def _any(conds: list[Column]) -> Column:
    return reduce(lambda a, b: a | b, conds)


def _small_table(df: DataFrame) -> pd.DataFrame:
    """toPandas() is only ever called on already-aggregated, tiny results."""
    return df.toPandas()


def _parse_ts(col_name: str, fmt: str) -> Column:
    # Spark 4 runs with ANSI mode on: to_timestamp() would raise on a bad value,
    # try_to_timestamp() returns NULL instead so we can count parse failures.
    return F.try_to_timestamp(F.col(col_name), F.lit(fmt))


# --------------------------------------------------------------------------- sections
def file_inventory(raw_dir: str) -> list[dict[str, Any]]:
    rows = []
    for p in sorted(Path(raw_dir).iterdir()):
        if p.is_file():
            with open(p, "rb") as fh:
                lines = sum(chunk.count(b"\n") for chunk in iter(lambda: fh.read(1 << 20), b""))
            rows.append({"file": p.name, "bytes": p.stat().st_size,
                         "mb": round(p.stat().st_size / 2**20, 2), "physical_lines": lines})
    return rows


def encoding_check(spark: SparkSession, cfg: dict[str, Any]) -> dict[str, Any]:
    """Read the main CSV as UTF-8 and as the configured encoding, and count rows whose
    text columns contain U+FFFD (the replacement character for undecodable bytes)."""
    text_cols = ["Customer City", "Customer Country", "Customer State", "Order City",
                 "Order Country", "Order State", "Order Region", "Product Name"]
    out: dict[str, Any] = {}
    for enc in ("UTF-8", cfg["raw"]["main_encoding"]):
        df = (spark.read.option("header", True).option("encoding", enc)
              .csv(cfg["paths"]["raw_main_csv"]))
        out[f"rows_with_U+FFFD_as_{enc}"] = df.filter(
            _any([F.col(c).contains("�") for c in text_cols])).count()
    df = read_raw_main(spark, cfg, infer_schema=False)
    non_ascii = df.select(F.col("Order City")).where(F.col("Order City").rlike(r"[^\x00-\x7F]")).distinct()
    out["sample_non_ascii_order_cities"] = [r[0] for r in non_ascii.limit(12).collect()]
    out["order_city_values_with_literal_question_mark"] = (
        df.where(F.col("Order City").contains("?")).select("Order City").distinct().count())
    return out


def column_profile(df: DataFrame, n_rows: int) -> pd.DataFrame:
    """Per-column type, nulls, empty strings, cardinality, numeric stats, quantiles, top values."""
    cols = df.columns
    numeric = [c for c, t in df.dtypes if t in NUMERIC_TYPES]
    strings = [c for c, t in df.dtypes if t == "string"]

    # One pass for nulls / exact distinct counts / empties / numeric moments.
    # Aliases are positional (c0, c1, ...) because raw names contain spaces/parentheses.
    aggs = []
    for i, c in enumerate(cols):
        aggs += [F.sum(F.col(c).isNull().cast("int")).alias(f"null_{i}"),
                 F.countDistinct(F.col(c)).alias(f"nd_{i}")]
        if c in strings:
            aggs.append(F.sum((F.trim(F.col(c)) == "").cast("int")).alias(f"empty_{i}"))
        if c in numeric:
            aggs += [F.min(c).alias(f"min_{i}"), F.max(c).alias(f"max_{i}"),
                     F.mean(c).alias(f"mean_{i}"), F.stddev(c).alias(f"std_{i}")]
    agg = df.agg(*aggs).first().asDict()

    probs = [0.01, 0.25, 0.5, 0.75, 0.99]
    quantiles = dict(zip(numeric, df.approxQuantile(numeric, probs, 0.001)))

    records = []
    for i, (c, t) in enumerate(df.dtypes):
        rec = {"column": c, "spark_type": t,
               "nulls": agg[f"null_{i}"], "empty_strings": agg.get(f"empty_{i}", 0) or 0,
               "distinct": agg[f"nd_{i}"]}
        rec["missing_pct"] = round(100 * (rec["nulls"] + rec["empty_strings"]) / n_rows, 3)
        if c in numeric:
            rec.update({"min": agg[f"min_{i}"], "max": agg[f"max_{i}"],
                        "mean": agg[f"mean_{i}"], "std": agg[f"std_{i}"]})
            rec.update({f"p{int(p * 100)}": q for p, q in zip(probs, quantiles[c])})
        if c in strings or rec["distinct"] <= 30:
            top = (df.groupBy(c).count().orderBy(F.desc("count")).limit(5).collect())
            rec["top_values"] = "; ".join(f"{r[0]!s}={r[1]}" for r in top)
        records.append(rec)
    return pd.DataFrame(records)


def near_duplicate_numeric_pairs(df: DataFrame, threshold: float = 0.98) -> pd.DataFrame:
    """All numeric column pairs with |Pearson r| >= threshold, plus how often they are
    exactly equal (abs diff < 1e-4). Flags redundant monetary / ID columns."""
    numeric = [c for c, t in df.dtypes if t in NUMERIC_TYPES]
    # Zero-variance columns make corr() divide by zero (an error under Spark 4 ANSI
    # mode); they are reported separately as constant columns, so skip them here.
    std = df.agg(*[F.stddev(c).alias(f"s{i}") for i, c in enumerate(numeric)]).first()
    numeric = [c for i, c in enumerate(numeric) if std[f"s{i}"]]
    pairs = list(combinations(numeric, 2))
    corr_row = df.agg(*[F.corr(a, b).alias(f"r{k}") for k, (a, b) in enumerate(pairs)]).first()
    high = [(a, b, corr_row[f"r{k}"]) for k, (a, b) in enumerate(pairs)
            if corr_row[f"r{k}"] is not None and abs(corr_row[f"r{k}"]) >= threshold]
    if not high:
        return pd.DataFrame(columns=["col_a", "col_b", "pearson_r", "exact_equal_frac"])
    eq_row = df.agg(*[F.avg((F.abs(F.col(a) - F.col(b)) < 1e-4).cast("double")).alias(f"e{k}")
                      for k, (a, b, _) in enumerate(high)]).first()
    return pd.DataFrame([{"col_a": a, "col_b": b, "pearson_r": round(r, 6),
                          "exact_equal_frac": round(eq_row[f"e{k}"], 6)}
                         for k, (a, b, r) in enumerate(high)])


def monetary_identities(df: DataFrame) -> dict[str, float]:
    """Check how the monetary columns are derived from each other (fraction of rows
    where each identity holds within a small tolerance)."""
    def frac(lhs: Column, rhs: Column, tol: float = 0.02) -> Column:
        return F.avg((F.abs(lhs - rhs) <= tol).cast("double"))

    c = F.col
    row = df.agg(
        frac(c("Sales"), c("Order Item Product Price") * c("Order Item Quantity")).alias(
            "Sales == ItemPrice * Quantity"),
        frac(c("Order Item Total"), c("Sales") - c("Order Item Discount")).alias(
            "OrderItemTotal == Sales - Discount"),
        frac(c("Order Item Discount"), c("Sales") * c("Order Item Discount Rate")).alias(
            "Discount == Sales * DiscountRate"),
        frac(c("Order Profit Per Order"), c("Order Item Total") * c("Order Item Profit Ratio"), 0.05).alias(
            "ProfitPerOrder == OrderItemTotal * ProfitRatio"),
        frac(c("Sales per customer"), c("Order Item Total")).alias("SalesPerCustomer == OrderItemTotal"),
        frac(c("Benefit per order"), c("Order Profit Per Order")).alias("BenefitPerOrder == ProfitPerOrder"),
        frac(c("Order Item Product Price"), c("Product Price")).alias("OrderItemProductPrice == ProductPrice"),
    ).first().asDict()
    return {k: round(v, 6) for k, v in row.items()}


def id_pair_equalities(df: DataFrame) -> dict[str, float]:
    """ID columns that look like copies of each other."""
    pairs = [("Customer Id", "Order Customer Id"), ("Product Card Id", "Order Item Cardprod Id"),
             ("Category Id", "Product Category Id")]
    row = df.agg(*[F.avg((F.col(a) == F.col(b)).cast("double")).alias(f"{a} == {b}")
                   for a, b in pairs]).first().asDict()
    # Name -> Id should be 1:1 if the pair is redundant.
    for name, idc in [("Category Name", "Category Id"), ("Department Name", "Department Id"),
                      ("Product Name", "Product Card Id")]:
        row[f"max distinct {idc} per {name}"] = df.groupBy(name).agg(
            F.countDistinct(idc).alias("n")).agg(F.max("n")).first()[0]
    return row


def leakage_checks(df: DataFrame, out_dir: Path) -> dict[str, Any]:
    """Verify how Late_delivery_risk is derived and which columns encode it."""
    c = F.col
    row = df.agg(
        F.avg(((c(REAL_DAYS) > c(SCHED_DAYS)).cast("int") == c(TARGET)).cast("double")).alias(
            "target == (real_days > scheduled_days)"),
        # Is the shipping timestamp just order timestamp + real shipping days?
        F.avg(((F.unix_timestamp("ship_ts") - F.unix_timestamp("order_ts")) == c(REAL_DAYS) * 86400)
              .cast("double")).alias("ship_ts == order_ts + real_days"),
    ).first().asDict()

    tables = {
        "delivery_status_x_target": ["Delivery Status", TARGET],
        "order_status_x_target": ["Order Status", TARGET],
        "order_status_x_delivery_status": ["Order Status", "Delivery Status"],
        "shipping_mode_x_scheduled_days": ["Shipping Mode", SCHED_DAYS],
        "shipping_mode_x_target": ["Shipping Mode", TARGET],
        "real_days_x_target": [REAL_DAYS, TARGET],
    }
    for name, (a, b) in tables.items():
        t = _small_table(df.groupBy(a, b).count()).pivot(index=a, columns=b, values="count").fillna(0)
        t.astype("int64").to_csv(out_dir / f"crosstab_{name}.csv")
    # Rows that break "late == real > scheduled": which delivery status do they have?
    mismatch = df.where((c(REAL_DAYS) > c(SCHED_DAYS)).cast("int") != c(TARGET))
    row["rule_mismatch_rows_by_delivery_status"] = {
        r[0]: r[1] for r in mismatch.groupBy("Delivery Status").count().collect()}
    # (ship_ts - order_ts) in days minus real days: how exactly the ship date leaks real days.
    diff = (F.unix_timestamp("ship_ts") - F.unix_timestamp("order_ts")) / 86400 - c(REAL_DAYS)
    row["ship_minus_order_minus_real_days_distribution"] = {
        str(r[0]): r[1] for r in df.groupBy(F.round(diff, 3)).count().collect()}

    # Late rate by shipping mode = the strongest legitimate (order-time) signal.
    row["late_rate_by_shipping_mode"] = {
        r[0]: round(r[1], 4) for r in df.groupBy("Shipping Mode").agg(F.avg(TARGET)).collect()}
    # Accuracy of the trivial rule "predict the majority class of the order's shipping
    # mode" - a reference point every learned baseline must be compared against.
    per_mode = df.groupBy("Shipping Mode").agg(F.sum(TARGET).alias("late"), F.count("*").alias("n"))
    correct = per_mode.agg(F.sum(F.greatest(c("late"), c("n") - c("late")))).first()[0]
    row["shipping_mode_majority_rule_accuracy"] = correct / df.count()
    return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()}


def signal_checks(df: DataFrame, out_dir: Path, break_date: str = "2017-10-01") -> dict[str, Any]:
    """Quick tests of whether each candidate subproblem has learnable structure.
    These drive the algorithm selection in docs/ARCHITECTURE.md."""
    c = F.col
    out: dict[str, Any] = {}

    def rate_range(frame: DataFrame, label: Column, cols: list[str]) -> dict[str, list]:
        res = {}
        for col in cols:
            rates = [r[1] for r in frame.groupBy(col).agg(F.avg(label)).collect()]
            res[col] = [round(min(rates), 4), round(max(rates), 4), len(rates)]
        return res

    feats = ["Market", "Customer Segment", "Type", "Department Name", "Order Region"]
    out["late_rate_[min,max,levels]_by_feature"] = rate_range(df, c(TARGET), feats)
    out["late_rate_by_shipping_mode_excluding_canceled"] = {
        r[0]: round(r[1], 4) for r in df.where(c("Delivery Status") != "Shipping canceled")
        .groupBy("Shipping Mode").agg(F.avg(TARGET)).collect()}
    _small_table(df.groupBy("Shipping Mode", REAL_DAYS).count()).pivot(
        index="Shipping Mode", columns=REAL_DAYS, values="count").fillna(0).astype("int64").to_csv(
        out_dir / "crosstab_shipping_mode_x_real_days.csv")

    # Fraud: only TRANSFER payments ever get SUSPECTED_FRAUD, so test signal inside TRANSFER.
    tr = df.where(c("Type") == "TRANSFER").withColumn("fraud", (c("Order Status") == "SUSPECTED_FRAUD").cast("double"))
    out["fraud_rate_within_TRANSFER_[min,max,levels]_by_feature"] = rate_range(
        tr, c("fraud"), ["Market", "Customer Segment", "Shipping Mode", "Department Name", "Order Region"])
    out["order_status_within_TRANSFER"] = {r[0]: r[1] for r in tr.groupBy("Order Status").count().collect()}

    # Customer-level persistence: does the previous order of the same customer predict
    # the next one's label? (If not, customer-history features will not help.)
    orders = df.groupBy("Order Id").agg(
        F.first("Order Customer Id").alias("cust"), F.first("order_ts").alias("ts"),
        F.first("Type").alias("type"), F.first(TARGET).alias("late"),
        F.max((c("Order Status") == "SUSPECTED_FRAUD").cast("int")).alias("fraud"))
    w = Window.partitionBy("cust").orderBy("ts")
    o = orders.withColumn("prev_late", F.lag("late").over(w))
    out["late_rate_given_previous_order_late"] = {
        str(r[0]): [r[1], round(r[2], 4)] for r in o.where(c("prev_late").isNotNull())
        .groupBy("prev_late").agg(F.count("*"), F.avg("late")).collect()}
    t = orders.where(c("type") == "TRANSFER")
    t = t.withColumn("prev_fraud", F.max("fraud").over(w.rowsBetween(Window.unboundedPreceding, -1)))
    out["transfer_fraud_rate_given_customer_had_earlier_fraud"] = {
        str(r[0]): [r[1], round(r[2], 4)] for r in t.where(c("prev_fraud").isNotNull())
        .groupBy("prev_fraud").agg(F.count("*"), F.avg("fraud")).collect()}

    # Forecastability of weekly demand (before the Oct-2017 regime break).
    pre = df.where(c("order_ts") < break_date).withColumn("wk", F.date_trunc("week", "order_ts"))
    wk = pre.groupBy("Department Name", "wk").agg(F.sum("Order Item Quantity").alias("q"))
    wk = wk.withColumn("q_lag1", F.lag("q").over(Window.partitionBy("Department Name").orderBy("wk")))
    dept = wk.groupBy("Department Name").agg(
        F.count("*").alias("weeks"), F.round(F.avg("q"), 1).alias("mean_weekly_qty"),
        F.round(F.stddev("q") / F.avg("q"), 3).alias("cv"), F.round(F.corr("q", "q_lag1"), 3).alias("lag1_autocorr"))
    _small_table(dept.orderBy(F.desc("mean_weekly_qty"))).to_csv(out_dir / "weekly_demand_by_department.csv", index=False)
    tot = pre.groupBy("wk").agg(F.sum("Order Item Quantity").alias("q"))
    # Un-partitioned window on purpose: one series of ~144 weekly rows. Spark warns
    # that this moves all rows to one partition, which is harmless at this size.
    tot = tot.withColumn("l", F.lag("q").over(Window.orderBy("wk")))
    r = tot.agg(F.stddev("q") / F.avg("q"), F.corr("q", "l")).first()
    out["total_weekly_qty_cv_and_lag1_autocorr_pre_break"] = [round(r[0], 4), round(r[1], 4)]

    # Market basket: lift of category pairs inside the same order (pre-break).
    items = pre.select("Order Id", c("Category Name").alias("cat")).distinct()
    n_orders = items.select("Order Id").distinct().count()
    sup = items.groupBy("cat").agg((F.count("*") / n_orders).alias("s"))
    pairs = (items.alias("a").join(items.alias("b"), "Order Id").where(c("a.cat") < c("b.cat"))
             .groupBy(c("a.cat").alias("x"), c("b.cat").alias("y")).agg((F.count("*") / n_orders).alias("sxy")))
    lift = (pairs.join(sup.select(c("cat").alias("x"), c("s").alias("sx")), "x")
            .join(sup.select(c("cat").alias("y"), c("s").alias("sy")), "y")
            .withColumn("lift", c("sxy") / (c("sx") * c("sy"))))
    frequent = lift.where(c("sxy") >= 0.01)
    out["category_pair_lift"] = {
        "pairs": lift.count(), "lift_p01_p50_p99_all_pairs": [round(x, 3) for x in lift.approxQuantile("lift", [0.01, 0.5, 0.99], 0.0)],
        "pairs_with_support_ge_1pct": frequent.count(),
        "max_lift_among_support_ge_1pct": round(frequent.agg(F.max("lift")).first()[0], 4)}

    # Recommendation: are later purchases repeats of the first order more than popularity implies?
    cp = df.select("Order Customer Id", "order_ts", "Product Card Id").distinct()
    t0 = cp.groupBy("Order Customer Id").agg(F.min("order_ts").alias("t0"))
    cp = cp.join(t0, "Order Customer Id")
    first = cp.where(c("order_ts") == c("t0")).select("Order Customer Id", "Product Card Id").distinct()
    later = cp.where(c("order_ts") > c("t0")).select("Order Customer Id", "Product Card Id").distinct()
    rep = later.join(first, ["Order Customer Id", "Product Card Id"]).count()
    out["later_pairs_repeating_first_order_product"] = [rep, later.count(), round(rep / later.count(), 4)]

    # Regime break: how many post-break customers / products existed before?
    def overlap(col: str) -> list[int]:
        a = df.where(c("order_ts") < break_date).select(col).distinct()
        b = df.where(c("order_ts") >= break_date).select(col).distinct()
        return [b.count(), b.join(a, col).count()]
    out[f"post_{break_date}_customers_[total,seen_before]"] = overlap("Order Customer Id")
    out[f"post_{break_date}_products_[total,seen_before]"] = overlap("Product Card Id")
    return out


def order_granularity(df: DataFrame) -> dict[str, Any]:
    """Rows per order and whether order-level attributes are constant within an order
    (decides whether all rows of an Order Id can and must share a split)."""
    per_order = df.groupBy("Order Id").agg(
        F.count("*").alias("rows"),
        F.countDistinct(TARGET).alias("n_target"),
        F.countDistinct("order_ts").alias("n_order_ts"),
        F.countDistinct("Shipping Mode").alias("n_ship_mode"),
        F.countDistinct("Order Status").alias("n_status"),
        F.countDistinct("Order Customer Id").alias("n_customer"),
        F.countDistinct(REAL_DAYS).alias("n_real_days"),
        F.countDistinct("Order City").alias("n_order_city"),
        F.countDistinct("Product Card Id").alias("n_products"),
        F.countDistinct("Category Id").alias("n_categories"),
    ).cache()
    n_orders = per_order.count()
    const = per_order.agg(*[F.avg((F.col(k) == 1).cast("double")).alias(f"frac_orders_constant_{k[2:]}")
                            for k in ["n_target", "n_order_ts", "n_ship_mode", "n_status",
                                      "n_customer", "n_real_days", "n_order_city"]]).first().asDict()
    rows_dist = {int(r[0]): r[1] for r in per_order.groupBy("rows").count().orderBy("rows").collect()}
    prod_dist = {int(r[0]): r[1] for r in per_order.groupBy("n_products").count().orderBy("n_products").collect()}
    cat_dist = {int(r[0]): r[1] for r in per_order.groupBy("n_categories").count().orderBy("n_categories").collect()}
    per_order.unpersist()
    return {"n_orders": n_orders, "rows_per_order_distribution": rows_dist,
            "distinct_products_per_order_distribution": prod_dist,
            "distinct_categories_per_order_distribution": cat_dist,
            **{k: round(v, 6) for k, v in const.items()}}


def entity_counts(df: DataFrame) -> dict[str, int]:
    cols = ["Order Id", "Order Item Id", "Customer Id", "Product Card Id", "Product Name",
            "Category Id", "Department Id", "Market", "Order Region", "Order Country",
            "Order State", "Order City", "Customer Country", "Customer City"]
    row = df.agg(*[F.countDistinct(c).alias(c) for c in cols]).first()
    return row.asDict()


def time_profile(df: DataFrame, out_dir: Path) -> dict[str, Any]:
    """Date range, monthly volume (overall and per market) and daily-volume stats."""
    m = df.withColumn("month", F.date_trunc("month", "order_ts"))
    monthly = (m.groupBy("month").agg(
        F.count("*").alias("rows"), F.countDistinct("Order Id").alias("orders"),
        F.countDistinct("Order Customer Id").alias("customers"),
        F.countDistinct("Product Card Id").alias("products"),
        F.round(F.avg(TARGET), 4).alias("late_rate"),
        F.round(F.avg((F.col("Order Status") == "SUSPECTED_FRAUD").cast("double")), 4).alias("fraud_rate"),
        F.round(F.sum("Sales"), 2).alias("sales")).orderBy("month"))
    monthly_pd = _small_table(monthly)
    monthly_pd["month"] = monthly_pd["month"].dt.strftime("%Y-%m")
    monthly_pd.to_csv(out_dir / "monthly_volume.csv", index=False)

    by_market = _small_table(m.groupBy("month").pivot("Market").agg(F.countDistinct("Order Id")).orderBy("month"))
    by_market["month"] = by_market["month"].dt.strftime("%Y-%m")
    by_market = by_market.fillna(0)
    by_market.to_csv(out_dir / "monthly_orders_by_market.csv", index=False)
    # The generator assigns whole months to one market at a time; record which are active.
    markets = [m for m in by_market.columns if m != "month"]
    active = {r["month"]: [m for m in markets if r[m] > 0] for _, r in by_market.iterrows()}

    daily = df.groupBy(F.to_date("order_ts").alias("d")).agg(F.countDistinct("Order Id").alias("orders"))
    rng = df.agg(F.min("order_ts").alias("min_order_ts"), F.max("order_ts").alias("max_order_ts"),
                 F.min("ship_ts").alias("min_ship_ts"), F.max("ship_ts").alias("max_ship_ts"),
                 F.sum(F.col("order_ts").isNull().cast("int")).alias("order_ts_parse_failures"),
                 F.sum(F.col("ship_ts").isNull().cast("int")).alias("ship_ts_parse_failures")).first().asDict()
    d = daily.agg(F.count("*").alias("days_with_orders"), F.min("d").alias("first_day"),
                  F.max("d").alias("last_day"), F.min("orders").alias("min_orders_per_day"),
                  F.expr("percentile_approx(orders, 0.5)").alias("median_orders_per_day"),
                  F.max("orders").alias("max_orders_per_day")).first().asDict()
    d["calendar_days_in_range"] = (d["last_day"] - d["first_day"]).days + 1
    out = {**rng, **d, "active_markets_by_month": active}
    return {k: (str(v) if hasattr(v, "isoformat") else v) for k, v in out.items()}


def customer_product_profile(df: DataFrame) -> dict[str, Any]:
    """Feasibility numbers for RFM segmentation and ALS recommendation."""
    per_cust = df.groupBy("Order Customer Id").agg(
        F.countDistinct("Order Id").alias("orders"), F.countDistinct("Product Card Id").alias("products"))
    q = per_cust.approxQuantile(["orders", "products"], [0.25, 0.5, 0.75, 0.9, 0.99], 0.0)
    n_cust = per_cust.count()
    n_prod = df.select("Product Card Id").distinct().count()
    n_pairs = df.select("Order Customer Id", "Product Card Id").distinct().count()
    single = per_cust.where(F.col("orders") == 1).count()
    prod_pop = df.groupBy("Product Card Id").agg(F.countDistinct("Order Customer Id").alias("buyers"))
    top10_share = (prod_pop.orderBy(F.desc("buyers")).limit(10).agg(F.sum("buyers")).first()[0]
                   / prod_pop.agg(F.sum("buyers")).first()[0])
    return {"customers": n_cust, "products": n_prod, "distinct_customer_product_pairs": n_pairs,
            "interaction_matrix_density": round(n_pairs / (n_cust * n_prod), 6),
            "customers_with_single_order": single,
            "customers_with_single_order_pct": round(100 * single / n_cust, 2),
            "orders_per_customer_q25_50_75_90_99": q[0],
            "products_per_customer_q25_50_75_90_99": q[1],
            "top10_products_share_of_customer_product_pairs": round(top10_share, 4)}


def fraud_profile(df: DataFrame, out_dir: Path) -> dict[str, Any]:
    is_fraud = (F.col("Order Status") == "SUSPECTED_FRAUD")
    for name, col in [("payment_type", "Type"), ("delivery_status", "Delivery Status"),
                      ("market", "Market"), ("shipping_mode", "Shipping Mode")]:
        _small_table(df.groupBy(col).agg(
            F.count("*").alias("rows"), F.sum(is_fraud.cast("int")).alias("fraud_rows"),
            F.round(F.avg(is_fraud.cast("double")), 4).alias("fraud_rate")).orderBy(col)
        ).to_csv(out_dir / f"fraud_by_{name}.csv", index=False)
    row = df.agg(F.sum(is_fraud.cast("int")).alias("fraud_rows"),
                 F.countDistinct(F.when(is_fraud, F.col("Order Id"))).alias("fraud_orders"),
                 F.countDistinct("Order Id").alias("orders")).first().asDict()
    row["fraud_order_rate"] = round(row["fraud_orders"] / row["orders"], 5)
    status_counts = {r[0]: r[1] for r in df.groupBy("Order Status").count().orderBy(F.desc("count")).collect()}
    return {**row, "order_status_row_counts": status_counts}


def access_log_profile(spark: SparkSession, cfg: dict[str, Any], main: DataFrame) -> dict[str, Any]:
    logs = read_raw_access_logs(spark, cfg)
    logs = logs.withColumn("ts", _parse_ts("Date", cfg["raw"]["datetime_format"]))
    row = logs.agg(F.count("*").alias("rows"), F.min("ts").alias("min_ts"), F.max("ts").alias("max_ts"),
                   F.countDistinct("Product").alias("distinct_products"),
                   F.countDistinct("ip").alias("distinct_ips"),
                   F.sum(F.col("ts").isNull().cast("int")).alias("ts_parse_failures")).first().asDict()
    log_products = logs.select(F.lower(F.trim("Product")).alias("p")).distinct()
    main_products = main.select(F.lower(F.trim("Product Name")).alias("p")).distinct()
    row["products_also_in_main_dataset"] = log_products.join(main_products, "p").count()
    row["columns"] = logs.columns[:-1]
    return {k: (str(v) if hasattr(v, "isoformat") else v) for k, v in row.items()}


def plot_monthly(out_dir: Path, fig_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = pd.read_csv(out_dir / "monthly_orders_by_market.csv").set_index("month")
    fig, ax = plt.subplots(figsize=(11, 4.2))
    m.plot.area(ax=ax, linewidth=0, alpha=0.85)
    ax.set_title("DataCo: distinct orders per month by market")
    ax.set_xlabel("order month")
    ax.set_ylabel("orders")
    ax.legend(title="Market", ncol=5, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(fig_dir / "profile_monthly_orders_by_market.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- driver
def run_profile(spark: SparkSession, cfg: dict[str, Any]) -> dict[str, Any]:
    t0 = time.time()
    out_dir = Path(cfg["paths"]["profile_dir"])
    fig_dir = Path(cfg["paths"]["figures_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {"environment": describe_environment(spark),
                               "files": file_inventory(cfg["paths"]["raw_dir"])}
    log.info("Encoding check")
    summary["encoding_check"] = encoding_check(spark, cfg)

    fmt = cfg["raw"]["datetime_format"]
    df = (read_raw_main(spark, cfg, infer_schema=True)
          .withColumn("order_ts", _parse_ts(ORDER_DATE, fmt))
          .withColumn("ship_ts", _parse_ts(SHIP_DATE, fmt))
          .cache())                      # reused by every section below
    raw_cols = [c for c in df.columns if c not in ("order_ts", "ship_ts")]
    n = df.count()
    summary["shape"] = {"rows": n, "columns": len(raw_cols)}
    summary["schema"] = {c: t for c, t in df.dtypes if c in raw_cols}

    log.info("Column profile")
    cp = column_profile(df.select(*raw_cols), n)
    cp.to_csv(out_dir / "column_profile.csv", index=False)
    summary["constant_columns"] = cp.loc[cp["distinct"] <= 1, "column"].tolist()
    summary["mostly_missing_columns_gt50pct"] = cp.loc[cp["missing_pct"] > 50, ["column", "missing_pct"]].to_dict("records")
    summary["unique_per_row_columns"] = cp.loc[cp["distinct"] == n, "column"].tolist()

    log.info("Duplicates")
    summary["duplicates"] = {
        "exact_duplicate_rows": n - df.select(*raw_cols).distinct().count(),
        "duplicate_rows_ignoring_Order_Item_Id": n - df.select(*[c for c in raw_cols if c != "Order Item Id"]).distinct().count(),
    }
    summary["target_distribution"] = {
        str(r[0]): {"rows": r[1], "pct": round(100 * r[1] / n, 3)}
        for r in df.groupBy(TARGET).count().orderBy(TARGET).collect()}

    log.info("Redundancy checks")
    near_duplicate_numeric_pairs(df.select(*raw_cols)).to_csv(out_dir / "near_duplicate_numeric_pairs.csv", index=False)
    summary["monetary_identities_frac_rows_holding"] = monetary_identities(df)
    summary["id_pair_checks"] = id_pair_equalities(df)

    log.info("Leakage, granularity, time, customers, fraud")
    summary["leakage_checks"] = leakage_checks(df, out_dir)
    summary["entity_counts"] = entity_counts(df)
    summary["order_granularity"] = order_granularity(df)
    summary["time"] = time_profile(df, out_dir)
    summary["customer_product"] = customer_product_profile(df)
    summary["fraud"] = fraud_profile(df, out_dir)
    summary["signal_checks"] = signal_checks(df, out_dir)

    log.info("Access logs")
    summary["access_logs"] = access_log_profile(spark, cfg, df)

    plot_monthly(out_dir, fig_dir)
    df.unpersist()
    summary["profile_runtime_sec"] = round(time.time() - t0, 1)
    with open(out_dir / "profile_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str, ensure_ascii=False)
    log.info("Profile written to %s in %.1fs", out_dir, summary["profile_runtime_sec"])
    return summary
