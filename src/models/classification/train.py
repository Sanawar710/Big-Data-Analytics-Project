"""Late-delivery classification (Member 1): the four required PySpark baselines.

Protocol (docs/ARCHITECTURE.md section 6):
  1. Time split (primary). Preprocessing is fitted on train only. Each model's small
     grid is scored on the validation months (ROC-AUC by default); the best setting is
     refit on train+validation and scored ONCE on the test months.
  2. Random split (secondary): order-grouped, stratified 70/15/15; models reuse the
     best parameters from step 1 (no re-tuning) and are refit on train+validation.
  3. Reference rows: majority class and the shipping-mode rule.
  4. Diagnostics, clearly labelled and excluded from the comparison:
       - LEAKY run: GBT with real_shipping_days, delivery_status, order_status added
       - profit ablation: GBT with order_item_profit_ratio, order_profit added
Outputs: results/classification/*.csv|json|md and results/figures/classification_*.png
"""
from __future__ import annotations

import json
import time
from typing import Any

import pandas as pd
from pyspark.ml import PipelineModel
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.common.leakage import assert_no_leakage
from src.common.logging_utils import get_logger
from src.common.spark_session import describe_environment, get_spark
from src.common.splits import random_split_by_group, time_split_from_cfg
from src.evaluation import plots
from src.evaluation.metrics import add_score, auc_scores, classification_metrics, curve_points
from src.evaluation.reporting import figures_dir, markdown_table, run_metadata, save_csv, save_json, task_results_dir
from src.features.late_delivery import build_late_delivery_frame
from src.features.preprocessing import FeatureSpec, PreparedSplits, categorical_slot_indexes, max_bins_for, slot_names
from src.models.classification.baselines import majority_class, shipping_mode_rule
from src.models.classification.estimators import PREP_FOR, TREE_MODELS, feature_importances, make_classifier
from src.models.tuning import tune_on_validation

log = get_logger(__name__)

METRIC_COLS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]


def _round(d: dict[str, Any]) -> dict[str, Any]:
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


def _split_summary(parts: dict[str, DataFrame]) -> dict[str, Any]:
    out = {}
    for name, d in parts.items():
        r = d.agg(F.count(F.lit(1)).alias("rows"), F.countDistinct("order_id").alias("orders"),
                  F.avg("label").alias("late_rate"), F.min("order_date").alias("from"),
                  F.max("order_date").alias("to")).first().asDict()
        r["markets"] = {m["market"]: m["count"] for m in d.groupBy("market").count().collect()}
        out[name] = {k: (round(v, 4) if isinstance(v, float) else str(v) if k in ("from", "to") else v)
                     for k, v in r.items()}
    return out


class LateDeliveryExperiment:
    def __init__(self, cfg: dict[str, Any], task: dict[str, Any], models: list[str]):
        self.cfg, self.task, self.models = cfg, task, models
        self.seed = cfg["project"]["seed"]
        self.spec = FeatureSpec(task["features"]["categorical"], task["features"]["numeric"])
        self.out_dir = task_results_dir(cfg, "classification")
        self.fig_dir = figures_dir(cfg)
        self.metric_rows: list[dict] = []
        self.tuning_rows: list[dict] = []
        self.best_params: dict[str, dict] = {}
        self.max_bins = 32

    # ------------------------------------------------------------------ helpers
    def _factory(self, name: str, spec: FeatureSpec):
        fixed = dict(self.task.get("fixed_params", {}).get(name) or {})
        if name in TREE_MODELS:
            fixed.setdefault("maxBins", self.max_bins)
        if name == "lightgbm":
            fixed.update(self.task.get("lightgbm_extra_params") or {})
        slots = categorical_slot_indexes(spec) if PREP_FOR[name] == "index" else None
        return lambda params: make_classifier(name, {**fixed, **params}, self.seed, slots)

    def _score_fn(self):
        idx = 0 if self.task.get("tuning_metric", "areaUnderROC") == "areaUnderROC" else 1
        return lambda pred: auc_scores(add_score(pred))[idx]

    def _record(self, split: str, model: str, pred: DataFrame, **extra: Any) -> dict[str, Any]:
        m = classification_metrics(pred)
        row = _round({"split": split, "model": model, **m, **extra})
        self.metric_rows.append(row)
        log.info("[%s] %-28s acc=%.4f f1=%.4f roc_auc=%.4f pr_auc=%.4f", split, model,
                 m["accuracy"], m["f1"], m["roc_auc"], m["pr_auc"])
        return row

    def _save_importance(self, name: str, model: Any, pred: DataFrame, prep: PreparedSplits, tag: str) -> None:
        imp = feature_importances(name, model)
        if imp is None:
            return
        names = slot_names(pred, prep.importance_col)
        if len(names) != len(imp):  # metadata missing -> generic names
            names = [f"f{i}" for i in range(len(imp))]
        df = pd.DataFrame({"feature": names, "importance": imp}).sort_values("importance", ascending=False)
        save_csv(df, self.out_dir / f"feature_importance_{tag}.csv")
        what = "|coefficient| (standardised)" if name == "logistic_regression" else "importance"
        plots.feature_importance(df, f"{tag}: top features by {what}",
                                 self.fig_dir / f"classification_feature_importance_{tag}.png")

    # ------------------------------------------------------------------ steps
    def reference_baselines(self, split: str, train_val: DataFrame, test: DataFrame,
                            curves: dict, cms: dict) -> None:
        for name, fn in (("majority_class", majority_class), ("shipping_mode_rule", shipping_mode_rule)):
            pred = fn(train_val, test)
            row = self._record(split, name, pred, kind="reference")
            curves[name] = curve_points(pred)
            cms[name] = {k: row[k] for k in ("tn", "fp", "fn", "tp")}

    def time_split_models(self, prepared: dict[str, PreparedSplits], curves: dict, cms: dict) -> None:
        for name in self.models:
            prep = prepared[PREP_FOR[name]]
            make = self._factory(name, self.spec)
            tuned = tune_on_validation(make, (self.task.get("grids") or {}).get(name), prep.train, prep.val,
                                       self._score_fn(), name=name)
            self.tuning_rows += tuned.log_rows
            self.best_params[name] = tuned.best_params

            t0 = time.perf_counter()
            model = make(tuned.best_params).fit(prep.train_val())
            fit_s = time.perf_counter() - t0
            pred = add_score(model.transform(prep.test))
            row = self._record("time", name, pred, kind="model", train_seconds=round(fit_s, 1),
                               tuning_seconds=round(tuned.seconds, 1), val_score=round(tuned.best_score, 4),
                               best_params=json.dumps(tuned.best_params))
            curves[name] = curve_points(pred)
            cms[name] = {k: row[k] for k in ("tn", "fp", "fn", "tp")}
            self._save_importance(name, model, pred, prep, name)
            if self.task.get("save_models"):
                PipelineModel(stages=[*prep.model.stages, model]).write().overwrite().save(
                    str(self.out_dir / "models" / name))

    def random_split_models(self, frame: DataFrame) -> None:
        fr = self.cfg["splits"]["random_fractions"]
        train, val, test = random_split_by_group(frame, "order_id", "label", fr, self.seed)
        save_json(_split_summary({"train": train, "val": val, "test": test}), self.out_dir / "random_split_summary.json")
        self.reference_baselines("random", train.unionByName(val), test, {}, {})
        prepared = {enc: PreparedSplits(self.spec, enc, train, val, test) for enc in {PREP_FOR[m] for m in self.models}}
        for name in self.models:
            prep = prepared[PREP_FOR[name]]
            params = self.best_params.get(name, {})
            t0 = time.perf_counter()
            model = self._factory(name, self.spec)(params).fit(prep.train_val())
            fit_s = time.perf_counter() - t0
            pred = add_score(model.transform(prep.test))
            self._record("random", name, pred, kind="model", train_seconds=round(fit_s, 1),
                         best_params=json.dumps(params), note="params reused from time-split tuning")
        for p in prepared.values():
            p.unpersist()

    def diagnostic_gbt(self, label: str, extra_cat: list[str], extra_num: list[str],
                       train: DataFrame, val: DataFrame, test: DataFrame, note: str) -> None:
        """Single GBT run with extra (normally forbidden) columns; labelled, never compared."""
        spec = self.spec.plus(extra_cat, extra_num)
        assert_no_leakage(spec.all, "late_delivery", allow=extra_cat + extra_num)
        prep = PreparedSplits(spec, "index", train, val, test)
        params = self.best_params.get("gbt", {})
        t0 = time.perf_counter()
        model = self._factory("gbt", spec)(params).fit(prep.train_val())
        fit_s = time.perf_counter() - t0
        pred = add_score(model.transform(prep.test))
        self._record("time", label, pred, kind="diagnostic", train_seconds=round(fit_s, 1),
                     best_params=json.dumps(params), note=note)
        self._save_importance("gbt", model, pred, prep, label)
        prep.unpersist()

    # ------------------------------------------------------------------ driver
    def run(self, skip_random: bool = False, skip_diagnostics: bool = False) -> pd.DataFrame:
        t_start = time.perf_counter()
        spark = get_spark(self.cfg, "baselines", with_synapseml="lightgbm" in self.models)
        try:
            env = describe_environment(spark)
            assert_no_leakage(self.spec.all, "late_delivery")  # guard BEFORE anything is fitted

            frame = build_late_delivery_frame(spark, self.cfg).cache()
            train, val, test = time_split_from_cfg(frame, self.cfg)
            split_info = _split_summary({"train": train, "val": val, "test": test})
            log.info("Time split: %s", {k: v["rows"] for k, v in split_info.items()})
            # From the FULL frame: an upper bound for every split (the random split's training
            # set can contain categories that the time-split training months do not).
            self.max_bins = max_bins_for(frame, self.spec)

            curves: dict[str, pd.DataFrame] = {}
            cms: dict[str, dict] = {}
            self.reference_baselines("time", train.unionByName(val), test, curves, cms)
            prepared = {enc: PreparedSplits(self.spec, enc, train, val, test) for enc in {PREP_FOR[m] for m in self.models}}
            self.time_split_models(prepared, curves, cms)
            for p in prepared.values():
                p.unpersist()

            if not skip_diagnostics and self.task.get("run_leaky", True):
                lk = self.task["leaky_run_columns"]
                self.diagnostic_gbt("gbt_LEAKY_do_not_compare", lk.get("categorical", []), lk.get("numeric", []),
                                    train, val, test, "includes target-leaking columns; shows metric inflation")
            if not skip_diagnostics and self.task.get("run_profit_ablation", True):
                self.diagnostic_gbt("gbt_plus_profit_columns", [], self.task["ablation_profit_columns"],
                                    train, val, test, "ablation: are profit columns informative/leaky?")
            if not skip_random and self.task.get("run_random_split", True):
                self.random_split_models(frame)

            self._write_outputs(env, split_info, curves, cms, time.perf_counter() - t_start)
            frame.unpersist()
            return pd.DataFrame(self.metric_rows)
        finally:
            spark.stop()

    def _write_outputs(self, env: dict, split_info: dict, curves: dict, cms: dict, seconds: float) -> None:
        metrics = pd.DataFrame(self.metric_rows)
        save_csv(metrics, self.out_dir / "metrics_all.csv")
        save_csv(self.tuning_rows, self.out_dir / "tuning_log.csv")
        save_json(self.best_params, self.out_dir / "best_params.json")
        save_json(cms, self.out_dir / "confusion_matrices_time_split.json")
        save_json(run_metadata(env, self.cfg, self.task, models=self.models, time_split=split_info,
                               max_bins=self.max_bins, feature_spec=self.spec.__dict__,
                               runtime_seconds=round(seconds, 1)), self.out_dir / "run_info.json")

        honest = metrics[(metrics["split"] == "time") & (metrics["kind"] != "diagnostic")]
        cols = ["model"] + METRIC_COLS + [c for c in ("train_seconds", "tuning_seconds") if c in honest]
        (self.out_dir / "summary.md").write_text(
            "# Late-delivery baselines: time split (test = 2017-07-01 .. 2018-01-31)\n\n"
            + markdown_table(honest[cols]) + "\n\n## All runs (incl. random split and diagnostics)\n\n"
            + markdown_table(metrics[["split", "model", "kind"] + METRIC_COLS]) + "\n", encoding="utf-8")

        plots.metric_bars(honest, ["accuracy", "f1", "roc_auc", "pr_auc"],
                          "Late delivery - time split, test set", self.fig_dir / "classification_time_split_metrics.png")
        plots.roc_pr_curves(curves, "late delivery (time split)", self.fig_dir / "classification_time_split_roc_pr.png",
                            prevalence=float(honest["positive_rate"].iloc[0]))
        plots.confusion_matrices(cms, self.fig_dir / "classification_time_split_confusion.png",
                                 labels=("not late", "late"))

        rnd = metrics[(metrics["split"] == "random") & (metrics["kind"] == "model")]
        if not rnd.empty:
            both = honest[honest["kind"] == "model"][["model", "roc_auc", "accuracy"]].merge(
                rnd[["model", "roc_auc", "accuracy"]], on="model", suffixes=("_time_split", "_random_split"))
            save_csv(both, self.out_dir / "time_vs_random_split.csv")
            plots.metric_bars(both, ["roc_auc_time_split", "roc_auc_random_split",
                                     "accuracy_time_split", "accuracy_random_split"],
                              "Time-based vs random split (test set)", self.fig_dir / "classification_time_vs_random.png")
        diag = metrics[(metrics["split"] == "time") & (metrics["model"].str.startswith("gbt"))]
        if len(diag) > 1:
            plots.metric_bars(diag, ["accuracy", "f1", "roc_auc"], "GBT: honest vs leaky vs +profit columns",
                              self.fig_dir / "classification_leakage_diagnostics.png")


def run(cfg: dict[str, Any], task: dict[str, Any], models: list[str] | None = None,
        skip_random: bool = False, skip_diagnostics: bool = False) -> pd.DataFrame:
    models = models or task["models"]
    unknown = set(models) - set(PREP_FOR)
    if unknown:
        raise ValueError(f"unknown models {sorted(unknown)}; choose from {sorted(PREP_FOR)}")
    return LateDeliveryExperiment(cfg, task, models).run(skip_random, skip_diagnostics)
