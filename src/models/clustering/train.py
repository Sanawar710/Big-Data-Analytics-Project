"""Customer segmentation (Member 3): KMeans, BisectingKMeans, GaussianMixture + PCA.

1. RFM-style features per customer (src/features/customer_rfm.py), standardised.
2. For every algorithm and k in k_range: fit, silhouette (squared Euclidean),
   WSSSE (KMeans / BisectingKMeans) or log-likelihood (GMM)  -> elbow + silhouette plots.
3. Final KMeans with k = final_k (config) or the best silhouette with k >= selection_k_min
   (k = 2 usually "wins" silhouette but only separates one-time from repeat buyers).
4. Segment profile table (size + mean raw features) and a 2-D PCA view.
"""
from __future__ import annotations

import time
from typing import Any

import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.clustering import BisectingKMeans, GaussianMixture, KMeans
from pyspark.ml.feature import PCA, StandardScaler, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from src.common.leakage import assert_no_leakage
from src.common.logging_utils import get_logger
from src.common.spark_session import describe_environment, get_spark
from src.evaluation import plots
from src.evaluation.metrics import silhouette
from src.evaluation.reporting import figures_dir, markdown_table, run_metadata, save_csv, save_json, task_results_dir
from src.features.customer_rfm import build_customer_rfm

log = get_logger(__name__)

PROFILE_COLS = ["recency_days", "frequency", "monetary", "avg_order_value", "avg_items_per_order",
                "avg_discount_rate", "tenure_days"]


def make_clusterer(algorithm: str, k: int, seed: int, max_iter: int):
    common = {"k": k, "seed": seed, "maxIter": max_iter, "featuresCol": "features", "predictionCol": "prediction"}
    if algorithm == "kmeans":
        return KMeans(**common)
    if algorithm == "bisecting_kmeans":
        return BisectingKMeans(**common)
    if algorithm == "gaussian_mixture":
        return GaussianMixture(**common, probabilityCol="gmm_probability")
    raise ValueError(f"unknown clustering algorithm '{algorithm}'")


def run(cfg: dict[str, Any], task: dict[str, Any]) -> pd.DataFrame:
    t_start = time.perf_counter()
    seed = cfg["project"]["seed"]
    out_dir, fig_dir = task_results_dir(cfg, "clustering"), figures_dir(cfg)
    spark = get_spark(cfg, "segmentation")
    try:
        env = describe_environment(spark)
        cust, feature_cols = build_customer_rfm(spark, cfg, task)
        assert_no_leakage(feature_cols, "segmentation")
        prep = Pipeline(stages=[
            VectorAssembler(inputCols=feature_cols, outputCol="features_raw", handleInvalid="error"),
            # Dense, low-dimensional features -> centre AND scale (distance-based methods).
            StandardScaler(inputCol="features_raw", outputCol="features", withMean=True, withStd=True),
        ]).fit(cust)
        data = prep.transform(cust).cache()
        n_customers = data.count()
        log.info("Customers: %d, features: %s", n_customers, feature_cols)

        rows = []
        k_lo, k_hi = task["k_range"]
        for algo in task["algorithms"]:
            for k in range(k_lo, k_hi + 1):
                t0 = time.perf_counter()
                model = make_clusterer(algo, k, seed, task["max_iter"]).fit(data)
                fit_s = time.perf_counter() - t0
                pred = model.transform(data)
                summary = model.summary
                row = {"algorithm": algo, "k": k, "silhouette": silhouette(pred),
                       "wssse": getattr(summary, "trainingCost", None) if algo != "gaussian_mixture" else None,
                       "log_likelihood": summary.logLikelihood if algo == "gaussian_mixture" else None,
                       "cluster_sizes": list(summary.clusterSizes), "fit_seconds": round(fit_s, 2)}
                rows.append(row)
                log.info("%s k=%d silhouette=%s wssse=%s", algo, k, row["silhouette"], row["wssse"])
        sel = pd.DataFrame(rows)
        save_csv(sel, out_dir / "k_selection.csv")
        plots.elbow_silhouette(sel, fig_dir / "clustering_elbow_silhouette.png")

        km = sel[(sel["algorithm"] == "kmeans") & (sel["k"] >= task.get("selection_k_min", 2))].dropna(subset=["silhouette"])
        final_k = int(task.get("final_k") or km.loc[km["silhouette"].idxmax(), "k"])
        final = make_clusterer("kmeans", final_k, seed, task["max_iter"]).fit(data)
        pred = final.transform(data).cache()

        share_cols = [c for c in feature_cols if c.startswith("share_")]
        profile = (pred.groupBy("prediction")
                   .agg(F.count(F.lit(1)).alias("customers"),
                        *[F.round(F.avg(c), 3).alias(c) for c in PROFILE_COLS + share_cols])
                   .orderBy("prediction").toPandas())  # k rows
        profile.insert(2, "share_of_customers", (profile["customers"] / n_customers).round(4))
        save_csv(profile, out_dir / "segment_profiles.csv")

        pca = PCA(k=task["pca_components"], inputCol="features", outputCol="pca").fit(data)
        frac = min(1.0, task["plot_sample_size"] / n_customers)
        sample = (pca.transform(pred).sample(withReplacement=False, fraction=frac, seed=seed)
                  .select(vector_to_array("pca").alias("pc"), F.col("prediction").alias("cluster"))
                  .select(F.col("pc")[0].alias("pc1"), F.col("pc")[1].alias("pc2"), "cluster").toPandas())
        plots.pca_scatter(sample, f"Customer segments (KMeans k={final_k}) in PCA space",
                          fig_dir / "clustering_pca_segments.png")

        save_json(run_metadata(env, cfg, task, n_customers=n_customers, feature_cols=feature_cols,
                               final_k=final_k, final_silhouette=silhouette(pred),
                               final_wssse=final.summary.trainingCost,
                               pca_explained_variance=[round(v, 4) for v in pca.explainedVariance.toArray()],
                               runtime_seconds=round(time.perf_counter() - t_start, 1)),
                  out_dir / "run_info.json")
        (out_dir / "summary.md").write_text(
            f"# Customer segmentation (KMeans, k={final_k})\n\n" + markdown_table(profile) + "\n\n## k selection\n\n"
            + markdown_table(sel.drop(columns=["cluster_sizes"])) + "\n", encoding="utf-8")
        pred.unpersist()
        data.unpersist()
        return sel
    finally:
        spark.stop()
