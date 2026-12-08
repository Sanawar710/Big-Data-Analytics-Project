"""Weekly demand forecasting (Member 4): one-week-ahead quantity per department.

Features: lags, rolling mean/std of PAST weeks, calendar, department (src/features/demand.py).
Split (time-based): train weeks < test_start; validation = the last `validation_weeks` of
train (used for the small grids); test = test_start .. regime break. Best setting is
refit on train (incl. validation) and scored once on test.
Models: GBTRegressor, RandomForestRegressor, GeneralizedLinearRegression.
Baselines: naive (last week), seasonal naive (same week last year), 4-week rolling mean.
Metrics: RMSE, MAE, R2, sMAPE, MAPE.
Phase-1 expectation: the series are close to white noise (total weekly CV 5.7%), so ML
models may not beat the naive baselines; reporting that honestly is the point.
"""
from __future__ import annotations

import json
import time
from typing import Any

import pandas as pd
from pyspark.ml import Estimator
from pyspark.ml.regression import GBTRegressor, GeneralizedLinearRegression, RandomForestRegressor
from pyspark.sql import functions as F

from src.common.leakage import assert_no_leakage
from src.common.logging_utils import get_logger
from src.common.spark_session import describe_environment, get_spark
from src.evaluation import plots
from src.evaluation.metrics import regression_metrics
from src.evaluation.reporting import figures_dir, markdown_table, run_metadata, save_csv, save_json, task_results_dir
from src.features.demand import build_weekly_demand, feature_columns
from src.features.preprocessing import FeatureSpec, PreparedSplits, max_bins_for
from src.models.tuning import tune_on_validation

log = get_logger(__name__)

PREP_FOR = {"gbt": "index", "random_forest": "index", "glr": "onehot"}
LABEL = "qty"

BASELINE_COLUMNS = {"naive_lag1": "lag_1", "seasonal_naive_lag52": "lag_52", "rolling_mean_4": "roll_mean_4"}


def make_regressor(name: str, params: dict[str, Any], seed: int) -> Estimator:
    common = {"featuresCol": "features", "labelCol": LABEL, "predictionCol": "prediction"}
    if name == "gbt":
        return GBTRegressor(**common, seed=seed, **params)
    if name == "random_forest":
        return RandomForestRegressor(**common, seed=seed, **params)
    if name == "glr":
        return GeneralizedLinearRegression(**common, **params)
    raise ValueError(f"unknown regressor '{name}'")


def run(cfg: dict[str, Any], task: dict[str, Any]) -> pd.DataFrame:
    t_start = time.perf_counter()
    seed = cfg["project"]["seed"]
    g = task["group_col"]
    out_dir, fig_dir = task_results_dir(cfg, "forecasting"), figures_dir(cfg)
    spark = get_spark(cfg, "forecasting")
    try:
        env = describe_environment(spark)
        series, info = build_weekly_demand(spark, cfg, task)
        series = series.cache()

        test_start = F.to_date(F.lit(task["test_start"]))
        val_start = F.date_sub(test_start, 7 * task["validation_weeks"])
        train_all = series.where(F.col("week") < test_start)
        train = series.where(F.col("week") < val_start)
        val = series.where((F.col("week") >= val_start) & (F.col("week") < test_start))
        test = series.where(F.col("week") >= test_start)
        sizes = {k: d.count() for k, d in (("train", train), ("val", val), ("train_all", train_all), ("test", test))}
        log.info("Weekly rows per split: %s; groups: %s", sizes, info["groups_kept"])

        spec = FeatureSpec([g], feature_columns(task))
        assert_no_leakage(spec.all, "demand")
        rows, tuning_rows = [], []
        # Baselines whose source column exists (e.g. lag_52 only if 52 is in the configured lags).
        baselines = {name: col for name, col in BASELINE_COLUMNS.items() if col in series.columns}
        pred_table = test.select(g, "week", F.col(LABEL).alias("actual"),
                                 *[F.col(c).alias(n) for n, c in baselines.items()]).toPandas()  # ~100s of rows

        # --- baselines: the prediction is simply an existing past-value column ------
        for name, col in baselines.items():
            m = regression_metrics(test.withColumn("prediction", F.col(col)), LABEL)
            rows.append({"model": name, "kind": "baseline", **{k: round(v, 4) if v is not None else None for k, v in m.items()}})

        # --- ML regressors ------------------------------------------------------------
        max_bins = max_bins_for(series, spec)  # upper bound for inner and outer training sets
        for name in task["models"]:
            enc = PREP_FOR[name]
            fixed = dict(task.get("fixed_params", {}).get(name) or {})
            if enc == "index":
                fixed.setdefault("maxBins", max_bins)
            make = lambda p, fixed=fixed, name=name: make_regressor(name, {**fixed, **p}, seed)  # noqa: E731

            # Tune with preprocessing fitted on the inner train weeks ...
            inner = PreparedSplits(spec, enc, train, val, test)
            tuned = tune_on_validation(make, (task.get("grids") or {}).get(name), inner.train, inner.val,
                                       lambda pr: regression_metrics(pr, LABEL)["rmse"], higher_is_better=False,
                                       name=name)
            tuning_rows += tuned.log_rows
            inner.unpersist()
            # ... then refit preprocessing + model on all training weeks and score test once.
            outer = PreparedSplits(spec, enc, train_all, val, test)
            t0 = time.perf_counter()
            model = make(tuned.best_params).fit(outer.train)
            fit_s = time.perf_counter() - t0
            pred = model.transform(outer.test)
            m = regression_metrics(pred, LABEL)
            rows.append({"model": name, "kind": "model", **{k: round(v, 4) if v is not None else None for k, v in m.items()},
                         "train_seconds": round(fit_s, 2), "best_params": json.dumps(tuned.best_params)})
            p = pred.select(g, "week", F.col("prediction").alias(name)).toPandas()
            pred_table = pred_table.merge(p, on=[g, "week"], how="left")
            outer.unpersist()

        metrics = pd.DataFrame(rows)
        save_csv(metrics, out_dir / "metrics.csv")
        save_csv(tuning_rows, out_dir / "tuning_log.csv")
        save_csv(pred_table.sort_values([g, "week"]), out_dir / "test_predictions.csv")
        save_json(run_metadata(env, cfg, task, sizes=sizes, series_info=info,
                               runtime_seconds=round(time.perf_counter() - t_start, 1)), out_dir / "run_info.json")
        (out_dir / "summary.md").write_text(
            f"# Weekly demand forecasting per {g} (test from {task['test_start']} to the regime break)\n\n"
            + markdown_table(metrics.drop(columns=[c for c in ("best_params",) if c in metrics])) + "\n",
            encoding="utf-8")
        shown = ["naive_lag1"] + [m for m in task["models"]]
        plots.forecast_lines(pred_table, g, fig_dir / "forecasting_test_predictions.png",
                             [m for m in shown if m in pred_table])
        series.unpersist()
        return metrics
    finally:
        spark.stop()
