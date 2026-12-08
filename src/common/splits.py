"""Train / validation / test splits.

Primary: time-based on order_date. Every item of an order shares one order date
(verified for 100% of orders in Phase 1), so a date cut never splits an order.

Secondary: random split, stratified by label, assigned per GROUP (order), so items
of one order never land in different splits. Assignment uses a seeded hash of the
group id instead of rand(), so it is identical on every run and every machine
(rand() depends on partition layout).
"""
from __future__ import annotations

from typing import Sequence

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F


def time_split(
    df: DataFrame, train_end: str, val_end: str, date_col: str = "order_date"
) -> tuple[DataFrame, DataFrame, DataFrame]:
    """train: date < train_end; val: train_end <= date < val_end; test: date >= val_end."""
    d = F.col(date_col)
    t_end = F.to_date(F.lit(train_end))
    v_end = F.to_date(F.lit(val_end))
    return df.where(d < t_end), df.where((d >= t_end) & (d < v_end)), df.where(d >= v_end)


def time_split_from_cfg(df: DataFrame, cfg: dict) -> tuple[DataFrame, DataFrame, DataFrame]:
    return time_split(df, cfg["splits"]["train_end"], cfg["splits"]["val_end"])


def random_split_by_group(
    df: DataFrame,
    group_col: str,
    label_col: str,
    fractions: Sequence[float],
    seed: int,
) -> tuple[DataFrame, DataFrame, DataFrame]:
    """Stratified (by label) random split at group level, deterministic for a given seed."""
    if len(fractions) != 3 or abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError(f"fractions must be 3 numbers summing to 1, got {fractions}")

    # One row per group; its stratum is the group's label (constant within an order).
    groups = df.groupBy(group_col).agg(F.max(label_col).alias("_stratum"))
    # Seeded hash -> pseudo-random but reproducible ordering. pmod keeps it non-negative.
    groups = groups.withColumn("_h", F.pmod(F.xxhash64(F.col(group_col), F.lit(seed)), F.lit(1_000_003)))
    # Rank inside each stratum, so every split gets the same label proportions.
    w = Window.partitionBy("_stratum").orderBy("_h", group_col)
    groups = groups.withColumn("_pct", F.percent_rank().over(w))
    cut1, cut2 = fractions[0], fractions[0] + fractions[1]
    groups = groups.withColumn(
        "_split", F.when(F.col("_pct") < cut1, 0).when(F.col("_pct") < cut2, 1).otherwise(2))

    # The group table is small (one row per order): broadcast it instead of shuffling the facts.
    tagged = df.join(F.broadcast(groups.select(group_col, "_split")), on=group_col, how="inner")
    return tuple(tagged.where(F.col("_split") == i).drop("_split") for i in range(3))  # type: ignore[return-value]
