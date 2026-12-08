"""Market basket analysis (Member 3): FPGrowth on order baskets.

Basket = set of distinct items in one order (product level and category level).
Reports frequent itemsets and rules with support, confidence and lift.
Phase-1 expectation: no complementarity (max lift 0.96 among category pairs with
>= 1% support), so the honest finding may be "no rule with lift > 1" - the summary
counts make that explicit. Orders after the regime break have one item each and
are excluded by default (pre_break_only).
"""
from __future__ import annotations

import time
from typing import Any

import pandas as pd
from pyspark.ml.fpm import FPGrowth
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.common.logging_utils import get_logger
from src.common.spark_session import describe_environment, get_spark
from src.evaluation.reporting import markdown_table, run_metadata, save_csv, save_json, task_results_dir
from src.features.base import before_regime_break, read_fact_with_products

log = get_logger(__name__)


def mine_level(items: DataFrame, item_col: str, min_support: float, min_confidence: float,
               top_n: int) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    baskets = items.groupBy("order_id").agg(F.collect_set(item_col).alias("items")).cache()
    n_baskets = baskets.count()
    n_multi = baskets.where(F.size("items") >= 2).count()

    t0 = time.perf_counter()
    model = FPGrowth(itemsCol="items", minSupport=min_support, minConfidence=min_confidence).fit(baskets)
    itemsets = (model.freqItemsets.withColumn("support", F.col("freq") / F.lit(n_baskets))
                .withColumn("size", F.size("items")).cache())
    rules = model.associationRules.cache()  # antecedent, consequent, confidence, lift, support
    n_rules = rules.count()
    fit_s = time.perf_counter() - t0

    stats = rules.agg(F.max("lift").alias("max_lift"), F.min("lift").alias("min_lift"),
                      F.sum((F.col("lift") > 1).cast("int")).alias("rules_lift_gt_1"),
                      F.max("confidence").alias("max_confidence")).first().asDict()
    summary = {
        "item_col": item_col, "min_support": min_support, "min_confidence": min_confidence,
        "baskets": n_baskets, "baskets_with_2plus_items": n_multi,
        "frequent_itemsets": itemsets.count(),
        "frequent_itemsets_size_ge_2": itemsets.where(F.col("size") >= 2).count(),
        "rules": n_rules, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in stats.items()},
        "fit_seconds": round(fit_s, 1),
    }
    top_rules = (rules.orderBy(F.desc("lift"), F.desc("support")).limit(top_n)
                 .select(F.concat_ws(" + ", "antecedent").alias("antecedent"),
                         F.concat_ws(" + ", "consequent").alias("consequent"),
                         F.round("support", 4).alias("support"), F.round("confidence", 4).alias("confidence"),
                         F.round("lift", 4).alias("lift")).toPandas())
    top_itemsets = (itemsets.where(F.col("size") >= 2).orderBy(F.desc("freq")).limit(top_n)
                    .select(F.concat_ws(" + ", "items").alias("itemset"), "size", "freq",
                            F.round("support", 4).alias("support")).toPandas())
    for d in (baskets, itemsets, rules):
        d.unpersist()
    return summary, top_rules, top_itemsets


def run(cfg: dict[str, Any], task: dict[str, Any]) -> dict[str, Any]:
    t_start = time.perf_counter()
    out_dir = task_results_dir(cfg, "association")
    spark = get_spark(cfg, "basket")
    try:
        env = describe_environment(spark)
        items = read_fact_with_products(spark, cfg)
        if task.get("pre_break_only", True):
            items = before_regime_break(items, cfg)
        items = items.select("order_id", "product_name", "category_name", "department_name").cache()

        summaries = {}
        md = ["# Market basket analysis (FPGrowth)\n"]
        for level, lc in task["levels"].items():
            summary, rules, itemsets = mine_level(items, lc["item_col"], lc["min_support"], lc["min_confidence"],
                                                  task["top_n_rules"])
            summaries[level] = summary
            save_csv(rules, out_dir / f"rules_{level}.csv")
            save_csv(itemsets, out_dir / f"frequent_itemsets_{level}.csv")
            log.info("[%s] %s", level, summary)
            md += [f"## {level} level\n", markdown_table(pd.DataFrame([summary])), "",
                   "Top rules by lift:\n", markdown_table(rules.head(15)) if not rules.empty else "_no rules_", ""]
        save_json(run_metadata(env, cfg, task, levels=summaries,
                               runtime_seconds=round(time.perf_counter() - t_start, 1)), out_dir / "run_info.json")
        (out_dir / "summary.md").write_text("\n".join(md), encoding="utf-8")
        items.unpersist()
        return summaries
    finally:
        spark.stop()
