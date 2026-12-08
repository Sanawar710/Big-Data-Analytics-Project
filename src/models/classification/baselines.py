"""Reference points every learned model is compared against.

majority_class      always predict the training majority (accuracy = majority share, AUC = 0.5)
shipping_mode_rule  predict the training late-rate of the order's shipping mode; label 1 if >= 0.5.
                    Phase 1 showed shipping mode is the dominant order-time signal (rule accuracy
                    0.6953 on the full data), so this is the bar a model must beat to add value.
"""
from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def majority_class(train: DataFrame, test: DataFrame, label_col: str = "label") -> DataFrame:
    p = train.agg(F.avg(label_col)).first()[0]
    return (test.withColumn("score", F.lit(float(p)))
                .withColumn("prediction", F.lit(1.0 if p >= 0.5 else 0.0)))


def group_rate_rule(train: DataFrame, test: DataFrame, group_col: str, label_col: str = "label") -> DataFrame:
    rates = train.groupBy(group_col).agg(F.avg(label_col).alias("score"))
    overall = train.agg(F.avg(label_col)).first()[0]
    # A handful of rows -> broadcast join; unseen groups fall back to the overall rate.
    pred = test.join(F.broadcast(rates), on=group_col, how="left").fillna({"score": float(overall)})
    return pred.withColumn("prediction", (F.col("score") >= 0.5).cast("double"))


def shipping_mode_rule(train: DataFrame, test: DataFrame, label_col: str = "label") -> DataFrame:
    return group_rate_rule(train, test, "shipping_mode", label_col)
