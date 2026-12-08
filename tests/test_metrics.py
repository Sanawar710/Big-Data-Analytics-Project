"""Metric helpers against hand-computed values."""
import math

import pytest

from src.evaluation.metrics import best_f1_threshold, classification_metrics, regression_metrics


def test_classification_metrics(spark):
    # labels 1,1,0,0 ; predictions 1,0,0,1 -> tp=1 fn=1 tn=1 fp=1
    # ROC-AUC: positive scores {0.9, 0.4} vs negative {0.6, 0.2} -> 3 of 4 pairs ordered -> 0.75
    df = spark.createDataFrame([(1.0, 1.0, 0.9), (1.0, 0.0, 0.4), (0.0, 0.0, 0.2), (0.0, 1.0, 0.6)],
                               "label double, prediction double, score double")
    m = classification_metrics(df)
    assert (m["tp"], m["fn"], m["tn"], m["fp"]) == (1, 1, 1, 1)
    for k in ("accuracy", "precision", "recall", "f1"):
        assert m[k] == pytest.approx(0.5)
    assert m["roc_auc"] == pytest.approx(0.75)
    assert 0 < m["pr_auc"] <= 1


def test_best_f1_threshold_separable(spark):
    df = spark.createDataFrame([(1.0, 0.9), (1.0, 0.8), (0.0, 0.3), (0.0, 0.1)], "label double, score double")
    thr, f1 = best_f1_threshold(df)
    assert f1 == pytest.approx(1.0)
    assert 0.3 < thr <= 0.8


def test_regression_metrics(spark):
    df = spark.createDataFrame([(1.0, 1.0), (2.0, 2.0), (3.0, 5.0)], "y double, prediction double")
    m = regression_metrics(df, "y")
    assert m["rmse"] == pytest.approx(math.sqrt(4 / 3))
    assert m["mae"] == pytest.approx(2 / 3)
    assert m["smape"] == pytest.approx((0 + 0 + 2 * 2 / 8) / 3)
    assert m["mape"] == pytest.approx((0 + 0 + 2 / 3) / 3)
