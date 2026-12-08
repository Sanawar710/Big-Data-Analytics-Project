"""Unsupervised anomaly scores, compared against the (hidden) fraud label.

kmeans_distance   distance of an order to its nearest KMeans centroid (fitted on
                  training orders, labels unused). Computed with Spark SQL
                  higher-order functions (zip_with / aggregate), not a Python UDF,
                  so it stays inside the JVM.
isolation_forest  SynapseML IsolationForest (needs the SynapseML jar). Skipped with a
                  recorded reason if the class is unavailable.

Scores are min-max scaled to [0, 1] using the TRAINING range so that the shared
curve / threshold code applies.
"""
from __future__ import annotations

from typing import Any

from pyspark.ml.clustering import KMeans
from pyspark.ml.functions import vector_to_array
from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F


def _scale_to_unit(dfs: list[DataFrame], train_scored: DataFrame, raw_col: str = "raw_score") -> list[DataFrame]:
    lo, hi = train_scored.agg(F.min(raw_col), F.max(raw_col)).first()
    span = (hi - lo) or 1.0
    unit = F.least(F.greatest((F.col(raw_col) - F.lit(lo)) / F.lit(span), F.lit(0.0)), F.lit(1.0))
    return [d.withColumn("score", unit) for d in dfs]


def kmeans_distance_scores(train: DataFrame, others: list[DataFrame], k: int, seed: int,
                           features_col: str = "features") -> list[DataFrame]:
    """Returns [train, *others] with a 'score' column in [0, 1] (higher = more anomalous)."""
    model = KMeans(k=k, seed=seed, featuresCol=features_col, predictionCol="_cluster").fit(train)
    arr = vector_to_array(F.col(features_col))
    sq_dists: list[Column] = []
    for center in model.clusterCenters():
        c = F.array(*[F.lit(float(x)) for x in center])
        sq_dists.append(F.aggregate(F.zip_with(arr, c, lambda a, b: (a - b) * (a - b)),
                                    F.lit(0.0), lambda acc, v: acc + v))
    dist = F.sqrt(F.least(*sq_dists)) if len(sq_dists) > 1 else F.sqrt(sq_dists[0])
    scored = [d.withColumn("raw_score", dist) for d in [train, *others]]
    return _scale_to_unit(scored, scored[0])


def isolation_forest_scores(train: DataFrame, others: list[DataFrame], params: dict[str, Any], seed: int,
                            features_col: str = "features") -> list[DataFrame]:
    from synapse.ml.isolationforest import IsolationForest  # SynapseML jar

    model = IsolationForest(featuresCol=features_col, predictionCol="iforest_label", scoreCol="raw_score",
                            randomSeed=seed, **params).fit(train)
    scored = [model.transform(d) for d in [train, *others]]
    return _scale_to_unit(scored, scored[0])
