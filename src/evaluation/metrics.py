"""Metric computation on Spark prediction DataFrames.

Classification: Accuracy, Precision, Recall, F1 (positive class = 1), ROC-AUC,
PR-AUC, confusion matrix. Regression: RMSE, MAE, R2, sMAPE, MAPE.
Clustering: silhouette (WSSSE comes from the model summary).

Everything is aggregated in Spark; only tiny results (counts, ~200 curve points)
reach the driver.
"""
from __future__ import annotations

from typing import Any

import pandas as pd
from pyspark.ml.evaluation import BinaryClassificationEvaluator, ClusteringEvaluator, RegressionEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def add_score(pred: DataFrame, probability_col: str = "probability", score_col: str = "score") -> DataFrame:
    """P(class = 1) as a plain double column, taken from MLlib's probability vector."""
    return pred.withColumn(score_col, vector_to_array(F.col(probability_col)).getItem(1))


def with_threshold(pred: DataFrame, threshold: float, score_col: str = "score",
                   prediction_col: str = "prediction") -> DataFrame:
    return pred.withColumn(prediction_col, (F.col(score_col) >= F.lit(threshold)).cast("double"))


def _div(a: float, b: float) -> float:
    return a / b if b else 0.0


def auc_scores(pred: DataFrame, label_col: str = "label", score_col: str = "score") -> tuple[float, float]:
    """(ROC-AUC, PR-AUC). The score may be a double or a probability vector."""
    def ev(metric: str) -> float:
        return BinaryClassificationEvaluator(rawPredictionCol=score_col, labelCol=label_col,
                                             metricName=metric).evaluate(pred)
    return ev("areaUnderROC"), ev("areaUnderPR")


def classification_metrics(pred: DataFrame, label_col: str = "label", score_col: str = "score",
                           prediction_col: str = "prediction") -> dict[str, Any]:
    counts = {(int(r[0]), int(r[1])): int(r[2])
              for r in pred.groupBy(label_col, prediction_col).count().collect()}
    tp, fp = counts.get((1, 1), 0), counts.get((0, 1), 0)
    tn, fn = counts.get((0, 0), 0), counts.get((1, 0), 0)
    precision, recall = _div(tp, tp + fp), _div(tp, tp + fn)
    roc_auc, pr_auc = auc_scores(pred, label_col, score_col)
    n = tp + fp + tn + fn
    return {
        "accuracy": _div(tp + tn, n),
        "precision": precision,
        "recall": recall,
        "f1": _div(2 * precision * recall, precision + recall),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "n": n,
        "positive_rate": _div(tp + fn, n),
    }


def curve_points(pred: DataFrame, label_col: str = "label", score_col: str = "score",
                 n_bins: int = 200) -> pd.DataFrame:
    """ROC and PR curve points from score histograms computed in Spark (<= n_bins+1 rows
    collected). Threshold t_b = b / n_bins; an item is predicted positive if score >= t_b.
    Scores are assumed to lie in [0, 1] (probabilities); use min-max scaling otherwise."""
    hist = (pred.select(F.least(F.floor(F.col(score_col) * n_bins), F.lit(n_bins)).alias("b"),
                        F.col(label_col).alias("y"))
            .groupBy("b").agg(F.sum("y").alias("pos"), F.count(F.lit(1)).alias("n"))
            .toPandas().sort_values("b", ascending=False))
    total_pos, total = hist["pos"].sum(), hist["n"].sum()
    total_neg = total - total_pos
    tp = hist["pos"].cumsum()
    fp = (hist["n"] - hist["pos"]).cumsum()
    out = pd.DataFrame({
        "threshold": hist["b"] / n_bins,
        "tpr": tp / total_pos if total_pos else 0.0,
        "fpr": fp / total_neg if total_neg else 0.0,
        "precision": tp / (tp + fp),
    })
    out["recall"] = out["tpr"]
    out["f1"] = (2 * out["precision"] * out["recall"] / (out["precision"] + out["recall"])).fillna(0.0)
    # Anchor the ROC curve at (0, 0).
    return pd.concat([pd.DataFrame([{"threshold": 1.0 + 1e-9, "tpr": 0.0, "fpr": 0.0,
                                     "precision": 1.0, "recall": 0.0, "f1": 0.0}]), out], ignore_index=True)


def best_f1_threshold(pred: DataFrame, label_col: str = "label", score_col: str = "score",
                      n_bins: int = 200) -> tuple[float, float]:
    """Threshold maximising F1 (pick it on VALIDATION, apply it to test)."""
    pts = curve_points(pred, label_col, score_col, n_bins).iloc[1:]
    best = pts.loc[pts["f1"].idxmax()]
    return float(best["threshold"]), float(best["f1"])


def regression_metrics(pred: DataFrame, label_col: str, prediction_col: str = "prediction") -> dict[str, float]:
    def ev(metric: str) -> float:
        return RegressionEvaluator(labelCol=label_col, predictionCol=prediction_col,
                                   metricName=metric).evaluate(pred)
    y, p = F.col(label_col), F.col(prediction_col)
    # try_divide -> NULL instead of an ANSI divide-by-zero error; avg() skips NULLs.
    smape_term = F.coalesce(F.try_divide(2 * F.abs(y - p), F.abs(y) + F.abs(p)), F.lit(0.0))
    row = pred.agg(F.avg(smape_term).alias("smape"),
                   F.avg(F.try_divide(F.abs(y - p), F.abs(y))).alias("mape")).first()
    return {"rmse": ev("rmse"), "mae": ev("mae"), "r2": ev("r2"),
            "smape": float(row["smape"]), "mape": float(row["mape"]) if row["mape"] is not None else None}


def silhouette(pred: DataFrame, features_col: str = "features", prediction_col: str = "prediction") -> float | None:
    """Squared-Euclidean silhouette; None if fewer than 2 clusters were produced."""
    if pred.select(prediction_col).distinct().limit(2).count() < 2:
        return None
    return ClusteringEvaluator(featuresCol=features_col, predictionCol=prediction_col,
                               metricName="silhouette", distanceMeasure="squaredEuclidean").evaluate(pred)
