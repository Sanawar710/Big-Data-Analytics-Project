"""Scalability benchmark (Member 4) on SYNTHETICALLY REPLICATED data.

The real dataset (180,519 rows) is small, so we measure how the Spark pipeline
behaves as data and resources grow:

  data_scaling        scale in {1, 10, 50}x at local[*]
  core_scaling        local[1|2|4|8] at a fixed scale  -> speed-up curve
  shuffle_partitions  spark.sql.shuffle.partitions in {8, 16, 64, 200} at a fixed scale

Each run times: (a) Parquet read + feature engineering (window functions over
orders, broadcast product join) forced by count(); (b) one-hot preprocessing + LR
fit; (c) index preprocessing + GBT fit. Test ROC-AUC is recorded too, but it is
computed on SYNTHETIC data and must never be reported as model accuracy.

Replication: fact x broadcast(range(N)) - one cross join instead of N unions.
Copy k > 0 gets IDs offset by k * max(id) (orders/customers stay distinct) and
monetary columns jittered by up to +/- noise (one multiplier per row, so the
identities Sales - Discount = Total still hold). Column is_synthetic marks copies.
"""
from __future__ import annotations

import re
import shutil
import time
from pathlib import Path
from typing import Any

import pandas as pd
from pyspark.ml import Pipeline
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from src.common.io import read_parquet, write_parquet
from src.common.leakage import assert_no_leakage
from src.common.logging_utils import get_logger
from src.common.spark_session import describe_environment, get_spark
from src.common.splits import time_split_from_cfg
from src.evaluation import plots
from src.evaluation.metrics import add_score, auc_scores
from src.evaluation.reporting import figures_dir, run_metadata, save_csv, save_json, task_results_dir
from src.features.late_delivery import build_late_delivery_frame
from src.features.preprocessing import FeatureSpec, build_preprocessing_stages, max_bins_for
from src.models.classification.estimators import make_classifier

log = get_logger(__name__)

MONEY_COLS = ["product_price", "order_item_discount", "sales", "order_item_total", "order_profit"]
ID_OFFSET_COLS = ["order_id", "order_item_id", "customer_id"]


def _dir_size_mb(path: str | Path) -> float:
    p = Path(path)
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 2**20 if p.exists() else 0.0


def replicate(spark: SparkSession, cfg: dict[str, Any], factor: int, noise: float, seed: int, out_path: str) -> dict:
    fact = read_parquet(spark, cfg["paths"]["order_items"])
    max_ids = fact.agg(*[F.max(c).alias(c) for c in ID_OFFSET_COLS]).first().asDict()

    copies = spark.range(factor).withColumnRenamed("id", "replica")
    syn = fact.crossJoin(F.broadcast(copies))
    k = F.col("replica")
    for c in ID_OFFSET_COLS:
        syn = syn.withColumn(c, F.col(c) + k * F.lit(max_ids[c]))
    syn = syn.withColumn("_jitter", F.when(k == 0, F.lit(1.0))
                         .otherwise(F.lit(1.0) + (F.rand(seed) - F.lit(0.5)) * F.lit(2 * noise)))
    for c in MONEY_COLS:
        syn = syn.withColumn(c, F.col(c) * F.col("_jitter"))
    syn = syn.withColumn("is_synthetic", k > 0).drop("_jitter")

    t0 = time.perf_counter()
    write_parquet(syn.repartition("order_year", "order_month"), out_path, partition_by=["order_year", "order_month"])
    write_s = time.perf_counter() - t0
    rows = read_parquet(spark, out_path).count()
    info = {"scale": factor, "rows": rows, "path": out_path, "write_seconds": round(write_s, 1),
            "size_mb": round(_dir_size_mb(out_path), 1), "synthetic": True}
    log.info("Synthetic x%d written: %s", factor, info)
    return info


def time_pipeline(spark: SparkSession, cfg: dict[str, Any], spec: FeatureSpec, model_params: dict[str, dict],
                  fact_path: str, seed: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    frame = build_late_delivery_frame(spark, cfg, fact_path)  # deliberately NOT cached: measure real I/O
    train, val, test = time_split_from_cfg(frame, cfg)
    train = train.unionByName(val)

    t0 = time.perf_counter()
    out["rows"] = frame.count()
    out["read_features_s"] = round(time.perf_counter() - t0, 2)

    for name, enc in (("logistic_regression", "onehot"), ("gbt", "index")):
        if name not in model_params:
            continue
        t0 = time.perf_counter()
        prep = Pipeline(stages=build_preprocessing_stages(spec, enc, scale=(enc == "onehot"))).fit(train)
        tr = prep.transform(train)
        params = dict(model_params[name])
        if name == "gbt":
            params.setdefault("maxBins", max_bins_for(train, spec))
        model = make_classifier(name, params, seed).fit(tr)
        out[f"{name}_prep_fit_s"] = round(time.perf_counter() - t0, 2)
        roc, _ = auc_scores(add_score(model.transform(prep.transform(test))))
        out[f"{name}_test_roc_auc_SYNTHETIC"] = round(roc, 4)
    out["total_s"] = round(out["read_features_s"] + sum(v for k, v in out.items() if k.endswith("_prep_fit_s")), 2)
    return out


def _cores(master: str) -> int | None:
    m = re.match(r"local\[(\d+)\]", master)
    return int(m.group(1)) if m else None


def run(cfg: dict[str, Any], task: dict[str, Any], cls_task: dict[str, Any]) -> pd.DataFrame:
    t_start = time.perf_counter()
    seed = cfg["project"]["seed"]
    out_dir, fig_dir = task_results_dir(cfg, "benchmarks"), figures_dir(cfg)
    spec = FeatureSpec(cls_task["features"]["categorical"], cls_task["features"]["numeric"])
    assert_no_leakage(spec.all, "late_delivery")
    ex = task["experiments"]
    scales = sorted({*ex["data_scaling"]["scales"], ex["core_scaling"]["scale"], ex["shuffle_partitions"]["scale"]})

    # ---- 1. generate synthetic copies (checked against free disk first) -------------
    base_mb = _dir_size_mb(cfg["paths"]["order_items"])
    if base_mb == 0:
        raise FileNotFoundError("order_items Parquet not found - run scripts/run_ingestion.py first")
    need_mb = base_mb * sum(s for s in scales if s > 1) * 1.2
    free_mb = shutil.disk_usage(Path(cfg["paths"]["processed_dir"])).free / 2**20
    if need_mb > free_mb * 0.8:
        raise RuntimeError(f"benchmark needs ~{need_mb:.0f} MB but only {free_mb:.0f} MB are free; "
                           f"reduce scales in configs/benchmark.yaml")

    paths = {1: cfg["paths"]["order_items"]}
    datasets = [{"scale": 1, "path": paths[1], "size_mb": round(base_mb, 1), "synthetic": False}]
    spark = get_spark(cfg, "bench-generate")
    env = describe_environment(spark)
    try:
        for s in scales:
            if s > 1:
                paths[s] = str(Path(cfg["paths"]["synthetic_dir"]) / f"x{s}")
                datasets.append(replicate(spark, cfg, s, task["noise"], seed, paths[s]))
    finally:
        spark.stop()
    save_csv(datasets, out_dir / "synthetic_datasets.csv")

    # ---- 2. timing grid: a fresh SparkSession per configuration ---------------------
    results: list[dict] = []

    def measure(experiment: str, scale: int, master: str, partitions: int) -> None:
        log.info("Benchmark %s: scale=%dx master=%s shuffle_partitions=%d", experiment, scale, master, partitions)
        session = get_spark(cfg, f"bench-{experiment}", master=master, shuffle_partitions=partitions)
        try:
            r = time_pipeline(session, cfg, spec, task["models"], paths[scale], seed)
            r.update({"experiment": experiment, "scale": scale, "synthetic": scale > 1, "master": master,
                      "cores": _cores(master) or int(session.sparkContext.defaultParallelism),
                      "shuffle_partitions": partitions})
            results.append(r)
            log.info("  -> %s", r)
        finally:
            session.stop()

    ds = ex["data_scaling"]
    for s in ds["scales"]:
        measure("data_scaling", s, ds["master"], ds["shuffle_partitions"])
    cs = ex["core_scaling"]
    for n in cs["cores"]:
        measure("core_scaling", cs["scale"], f"local[{n}]", cs["shuffle_partitions"])
    sp = ex["shuffle_partitions"]
    for p in sp["partitions"]:
        measure("shuffle_partitions", sp["scale"], sp["master"], p)

    df = pd.DataFrame(results)
    save_csv(df, out_dir / "scaling_results.csv")
    save_json(run_metadata(env, cfg, task, runtime_seconds=round(time.perf_counter() - t_start, 1),
                           note="All scale>1 data is SYNTHETIC (replicated); its AUCs are not model results."),
              out_dir / "run_info.json")

    stage_cols = ["read_features_s"] + [c for c in df.columns if c.endswith("_prep_fit_s")] + ["total_s"]
    d = df[df["experiment"] == "data_scaling"].sort_values("rows")
    plots.benchmark_lines(d, "rows", stage_cols, "Runtime vs data size (1x real, others synthetic)",
                          fig_dir / "benchmark_data_scaling.png", xlabel="rows (log scale)", logx=True)
    c = df[df["experiment"] == "core_scaling"]
    plots.speedup_plot(c, "cores", "total_s", f"Speed-up vs cores ({cs['scale']}x synthetic)",
                       fig_dir / "benchmark_core_speedup.png")
    plots.benchmark_lines(c.sort_values("cores"), "cores", stage_cols, f"Runtime vs cores ({cs['scale']}x synthetic)",
                          fig_dir / "benchmark_core_runtime.png", xlabel="local[N] cores")
    p = df[df["experiment"] == "shuffle_partitions"].sort_values("shuffle_partitions")
    plots.benchmark_lines(p, "shuffle_partitions", stage_cols,
                          f"Runtime vs spark.sql.shuffle.partitions ({sp['scale']}x synthetic)",
                          fig_dir / "benchmark_shuffle_partitions.png", xlabel="shuffle partitions (log scale)", logx=True)

    if task.get("cleanup_synthetic", True):
        shutil.rmtree(cfg["paths"]["synthetic_dir"], ignore_errors=True)
        log.info("Deleted synthetic data in %s", cfg["paths"]["synthetic_dir"])
    return df
