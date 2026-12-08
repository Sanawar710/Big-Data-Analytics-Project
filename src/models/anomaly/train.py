"""Suspected-fraud detection (Member 2): heavily imbalanced classification.

Unit: one row per order; label = Order Status == SUSPECTED_FRAUD (2.26% of orders).
Populations:
  all_orders     every order (payment_type is a feature)
  transfer_only  only TRANSFER payments - the only type that is ever flagged; this
                 tests whether ANYTHING beyond payment type carries signal.
Split: order-level stratified random 70/15/15 (a time split would leave ~300 positives
in test). Validation is used for (a) the small grid and (b) the decision threshold
(max F1); test is scored once.
Imbalance handling: class weights via weightCol, and majority undersampling.
Main metric: PR-AUC (compare with prevalence = PR-AUC of a random scorer).
Unsupervised comparison: KMeans distance and SynapseML IsolationForest.
"""
from __future__ import annotations

import json
import time
from typing import Any

import pandas as pd
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.common.leakage import assert_no_leakage
from src.common.logging_utils import get_logger
from src.common.spark_session import describe_environment, get_spark
from src.common.splits import random_split_by_group
from src.evaluation import plots
from src.evaluation.metrics import add_score, auc_scores, best_f1_threshold, classification_metrics, curve_points, \
    with_threshold
from src.evaluation.reporting import figures_dir, markdown_table, run_metadata, save_csv, save_json, task_results_dir
from src.features.fraud import build_fraud_frame
from src.features.preprocessing import FeatureSpec, PreparedSplits, max_bins_for
from src.models.anomaly.unsupervised import isolation_forest_scores, kmeans_distance_scores
from src.models.classification.baselines import group_rate_rule
from src.models.classification.estimators import PREP_FOR, TREE_MODELS, make_classifier
from src.models.tuning import tune_on_validation

log = get_logger(__name__)


def _counts(d: DataFrame) -> dict[str, int]:
    r = d.agg(F.count(F.lit(1)).alias("n"), F.sum("label").alias("pos")).first()
    return {"n": int(r["n"]), "pos": int(r["pos"] or 0)}


def _undersample(train: DataFrame, neg_to_pos: float, seed: int) -> DataFrame:
    c = _counts(train)
    neg = c["n"] - c["pos"]
    frac = min(1.0, neg_to_pos * c["pos"] / neg) if neg else 1.0
    return train.where(F.col("label") == 1).unionByName(
        train.where(F.col("label") == 0).sample(withReplacement=False, fraction=frac, seed=seed))


def _with_class_weights(train: DataFrame) -> DataFrame:
    """Balanced weights: w_c = n / (2 * n_c), so both classes carry equal total weight."""
    c = _counts(train)
    w_pos = c["n"] / (2.0 * c["pos"])
    w_neg = c["n"] / (2.0 * (c["n"] - c["pos"]))
    return train.withColumn("weight", F.when(F.col("label") == 1, F.lit(w_pos)).otherwise(F.lit(w_neg)))


class FraudExperiment:
    def __init__(self, cfg: dict[str, Any], task: dict[str, Any]):
        self.cfg, self.task = cfg, task
        self.seed = cfg["project"]["seed"]
        self.out_dir = task_results_dir(cfg, "anomaly")
        self.fig_dir = figures_dir(cfg)
        self.rows: list[dict] = []
        self.tuning_rows: list[dict] = []

    def _evaluate(self, population: str, model: str, strategy: str, val_pred: DataFrame, test_pred: DataFrame,
                  curves: dict, **extra: Any) -> None:
        """Pick the F1-optimal threshold on validation, apply it to test."""
        thr, val_f1 = best_f1_threshold(val_pred)
        test_pred = with_threshold(test_pred, thr)
        m = classification_metrics(test_pred)
        name = f"{model}[{strategy}]" if strategy else model
        self.rows.append({"population": population, "model": name, "threshold_from_val": round(thr, 4),
                          "val_f1": round(val_f1, 4),
                          **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}, **extra})
        curves[name] = curve_points(test_pred)
        log.info("[%s] %-34s pr_auc=%.4f roc_auc=%.4f f1=%.4f (prevalence %.4f)", population, name,
                 m["pr_auc"], m["roc_auc"], m["f1"], m["positive_rate"])

    def run_population(self, population: str, orders: DataFrame) -> None:
        t = self.task
        base_spec = FeatureSpec(t["features"]["categorical"], t["features"]["numeric"])
        uns_spec = FeatureSpec(t["unsupervised_features"]["categorical"], t["unsupervised_features"]["numeric"])
        data = orders
        if population == "transfer_only":
            data = orders.where(F.col("payment_type") == "TRANSFER")
            base_spec, uns_spec = base_spec.without(["payment_type"]), uns_spec.without(["payment_type"])
        assert_no_leakage(base_spec.all, "fraud")
        assert_no_leakage(uns_spec.all, "fraud")

        train, val, test = random_split_by_group(data, "order_id", "label", t["split_fractions"], self.seed)
        sizes = {k: _counts(d) for k, d in (("train", train), ("val", val), ("test", test))}
        log.info("[%s] split sizes: %s", population, sizes)
        curves: dict[str, pd.DataFrame] = {}

        # --- reference scorers -------------------------------------------------
        prior = float(sizes["train"]["pos"]) / sizes["train"]["n"]
        const = lambda d: d.withColumn("score", F.lit(prior))  # noqa: E731
        self._evaluate(population, "prior_constant", "", const(val), const(test), curves, kind="reference")
        if population == "all_orders":
            self._evaluate(population, "payment_type_rate_rule", "", group_rate_rule(train, val, "payment_type"),
                           group_rate_rule(train, test, "payment_type"), curves, kind="reference")

        # --- supervised models ---------------------------------------------------
        prepared = {enc: PreparedSplits(base_spec, enc, train, val, test)
                    for enc in {PREP_FOR[m] for m in t["models"]}}
        max_bins = max_bins_for(train, base_spec)
        for name in t["models"]:
            prep = prepared[PREP_FOR[name]]
            for strategy in t["strategies"]:
                fixed = dict(t.get("fixed_params", {}).get(name) or {})
                if name in TREE_MODELS:
                    fixed.setdefault("maxBins", max_bins)
                if strategy == "class_weight":
                    tr = _with_class_weights(prep.train).cache()
                    fixed["weightCol"] = "weight"
                elif strategy == "undersample":
                    tr = _undersample(prep.train, t["undersample_neg_to_pos_ratio"], self.seed).cache()
                else:
                    raise ValueError(f"unknown strategy {strategy}")
                make = lambda p, fixed=fixed, name=name: make_classifier(name, {**fixed, **p}, self.seed)  # noqa: E731
                tuned = tune_on_validation(make, (t.get("grids") or {}).get(name), tr, prep.val,
                                           lambda pr: auc_scores(add_score(pr))[1], name=f"{population}:{name}:{strategy}")
                self.tuning_rows += [{**r, "population": population, "strategy": strategy} for r in tuned.log_rows]
                t0 = time.perf_counter()
                model = make(tuned.best_params).fit(tr)
                fit_s = time.perf_counter() - t0
                self._evaluate(population, name, strategy, add_score(model.transform(prep.val)),
                               add_score(model.transform(prep.test)), curves, kind="supervised",
                               train_seconds=round(fit_s, 1), best_params=json.dumps(tuned.best_params))
                tr.unpersist()
        for p in prepared.values():
            p.unpersist()

        # --- unsupervised scorers (labels never used for fitting) --------------
        uns = PreparedSplits(uns_spec, "onehot", train, val, test, scale=True)
        ucfg = t["unsupervised"]
        if ucfg.get("kmeans_distance", {}).get("enabled", True):
            _, v, te = kmeans_distance_scores(uns.train, [uns.val, uns.test], ucfg["kmeans_distance"]["k"], self.seed)
            self._evaluate(population, "kmeans_distance", "", v, te, curves, kind="unsupervised")
        if ucfg.get("isolation_forest", {}).get("enabled", False):
            params = {k: v for k, v in ucfg["isolation_forest"].items() if k != "enabled"}
            try:
                _, v, te = isolation_forest_scores(uns.train, [uns.val, uns.test], params, self.seed)
                self._evaluate(population, "isolation_forest", "", v, te, curves, kind="unsupervised")
            except Exception as exc:  # missing jar/class or API mismatch: record, do not abort the run
                log.warning("[%s] IsolationForest skipped: %s", population, exc)
                self.rows.append({"population": population, "model": "isolation_forest", "kind": "unsupervised",
                                  "note": f"SKIPPED: {type(exc).__name__}: {str(exc)[:300]}"})
        uns.unpersist()

        save_json(sizes, self.out_dir / f"split_sizes_{population}.json")
        plots.roc_pr_curves(curves, f"suspected fraud ({population})",
                            self.fig_dir / f"anomaly_{population}_roc_pr.png",
                            prevalence=sizes["test"]["pos"] / sizes["test"]["n"])

    def run(self) -> pd.DataFrame:
        t0 = time.perf_counter()
        t = self.task
        need_synapse = t["unsupervised"].get("isolation_forest", {}).get("enabled", False)
        spark = get_spark(self.cfg, "fraud", with_synapseml=need_synapse)
        try:
            env = describe_environment(spark)
            orders = build_fraud_frame(spark, self.cfg, t["label_status"]).cache()
            log.info("Orders: %s", _counts(orders))
            for population in t["populations"]:
                self.run_population(population, orders)

            metrics = pd.DataFrame(self.rows)
            save_csv(metrics, self.out_dir / "metrics.csv")
            save_csv(self.tuning_rows, self.out_dir / "tuning_log.csv")
            save_json(run_metadata(env, self.cfg, t, runtime_seconds=round(time.perf_counter() - t0, 1)),
                      self.out_dir / "run_info.json")
            cols = [c for c in ["population", "model", "kind", "pr_auc", "roc_auc", "precision", "recall", "f1",
                                "positive_rate", "threshold_from_val"] if c in metrics]
            (self.out_dir / "summary.md").write_text(
                "# Suspected-fraud detection (test set; PR-AUC of a random scorer = prevalence)\n\n"
                + markdown_table(metrics[cols]) + "\n", encoding="utf-8")
            for population, g in metrics.dropna(subset=["pr_auc"]).groupby("population"):
                plots.metric_bars(g, ["pr_auc", "roc_auc", "f1"], f"Suspected fraud - {population} (test)",
                                  self.fig_dir / f"anomaly_{population}_metrics.png")
            orders.unpersist()
            return metrics
        finally:
            spark.stop()


def run(cfg: dict[str, Any], task: dict[str, Any]) -> pd.DataFrame:
    return FraudExperiment(cfg, task).run()
