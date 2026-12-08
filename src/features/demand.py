"""Weekly demand series + lag features for forecasting (Member 4).

Steps (all Spark SQL / window functions):
  1. keep orders before the 2017-10-01 regime break
  2. weekly quantity per group (department by default)
  3. complete group x week grid (missing weeks = 0 demand), drop partial edge weeks
  4. keep groups that sell in >= min_week_coverage of weeks (others switch on/off
     with the generator's catalogue changes and are not forecastable series)
  5. lags, rolling mean/std over PAST weeks only, calendar features
"""
from __future__ import annotations

from typing import Any

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from src.features.base import before_regime_break, read_fact_with_products


def build_weekly_demand(spark: SparkSession, cfg: dict[str, Any], task: dict[str, Any]) -> tuple[DataFrame, dict]:
    g = task["group_col"]
    items = before_regime_break(read_fact_with_products(spark, cfg), cfg)

    weekly = (items.groupBy(g, F.to_date(F.date_trunc("week", "order_ts")).alias("week"))
                   .agg(F.sum("order_item_quantity").cast("double").alias("qty")))

    weeks = weekly.select("week").distinct()
    if task.get("drop_edge_weeks", True):
        # First week starts before 2015-01-01; last week is cut by the regime break.
        lo, hi = weeks.agg(F.min("week"), F.max("week")).first()
        weeks = weeks.where((F.col("week") > F.lit(lo)) & (F.col("week") < F.lit(hi)))
    n_weeks = weeks.count()

    # Full grid so that a week without sales is an explicit 0, not a missing row
    # (otherwise lag(1) would silently jump over gaps).
    grid = weekly.select(g).distinct().crossJoin(weeks)
    full = grid.join(weekly, on=[g, "week"], how="left").fillna(0.0, subset=["qty"])

    coverage = full.groupBy(g).agg((F.sum((F.col("qty") > 0).cast("int")) / F.lit(n_weeks)).alias("coverage"))
    kept = coverage.where(F.col("coverage") >= task["min_week_coverage"])
    kept_groups = sorted(r[0] for r in kept.select(g).collect())
    full = full.join(F.broadcast(kept.select(g)), on=g, how="inner")

    w = Window.partitionBy(g).orderBy("week")
    lags = sorted(task["lags"])
    for lag in lags:
        full = full.withColumn(f"lag_{lag}", F.lag("qty", lag).over(w))
    for n in task["rolling_windows"]:
        past = w.rowsBetween(-n, -1)  # the n weeks BEFORE the target week
        full = (full.withColumn(f"roll_mean_{n}", F.avg("qty").over(past))
                    .withColumn(f"roll_std_{n}", F.stddev("qty").over(past)))
    full = (full.withColumn("week_of_year", F.weekofyear("week"))
                .withColumn("month", F.month("week")))
    # Rows without the longest lag (the first max(lags) weeks per series) cannot be used.
    full = full.dropna(subset=[f"lag_{lags[-1]}"] + [f"roll_std_{n}" for n in task["rolling_windows"]])

    info = {"n_weeks_in_grid": n_weeks, "groups_kept": kept_groups,
            "coverage": {r[0]: round(r[1], 3) for r in coverage.collect()}}
    return full, info


def feature_columns(task: dict[str, Any]) -> list[str]:
    return ([f"lag_{l}" for l in sorted(task["lags"])]
            + [f"roll_{s}_{n}" for n in task["rolling_windows"] for s in ("mean", "std")]
            + ["week_of_year", "month"])
