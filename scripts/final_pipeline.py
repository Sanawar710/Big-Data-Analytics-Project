"""Final update: late-delivery risk prediction with nine baselines, with and without PCA.

Run from the repository root:
    .venv/Scripts/python scripts/final_pipeline.py            # models + charts + slides (about 2 h, 8-core laptop)
    .venv/Scripts/python scripts/final_pipeline.py --report   # charts + slides only, from the saved results
    .venv/Scripts/python scripts/final_pipeline.py --models gbt  # re-run some models, merge into the CSV
    ... --deck C:/path/Deck.pptx                              # write the slides somewhere else
    .venv/Scripts/python scripts/final_pipeline.py --rolling  # extra comparison: full + rolling-window features
                                                              # (about 1 h; writes rolling_results.csv only)

Steps
  1. Read the raw CSV with Spark, clean it (src/ingestion/clean.py), drop columns that reveal
     the outcome, build order-time features.
  2. 80/20 train/test split, stratified by label and grouped by order (seed 42). 10% of the
     training orders are held out as a validation slice for early stopping.
  3. One shared preprocessing, fitted on the training rows only:
     StringIndexer -> OneHotEncoder -> VectorAssembler -> StandardScaler (mean and std).
  4. Dimensionality reduction (Spark ML PCA, fitted on training rows; k = smallest k that keeps
     >= 95% of the variance), in two forms:
       pca        "global" PCA: the textbook use, one PCA over the whole feature vector
       pca_block  "block" PCA, our adaptation: PCA only over the one-hot columns of the two
                  redundant hierarchies (market > region > country, customer state;
                  department > category); shipping mode, payment type, segment and the
                  numeric columns pass through unchanged
  5. Nine models, each on the full vector and on both reduced vectors:
       PySpark:  logistic regression, random forest, gradient-boosted trees (MLlib), LightGBM (SynapseML)
       PyTorch:  LSTM, CNN, encoder-only, decoder-only and encoder-decoder transformers (CPU)
  6. Outputs in results/final/: final_results.csv (test AND validation metrics per model and
     feature set), run_info.json (configuration, sizes, versions), pca_variance.csv, four charts;
     the slide deck (default BDA_Final_Update.pptx in the repository root).
  7. --rolling (a separate, extra comparison; the main results above are not touched): the nine
     models on the full vector plus six rolling-window order-volume features (orders placed in the
     1 / 7 days before each order: overall, same shipping mode, same market; src/features/base.py).
     Same split, same preprocessing; outputs rolling_results.csv, rolling_run_info.json and one chart.

Every metric is computed the same way for all models (numpy, threshold 0.5). The test set is
scored once per model; validation scores are reported separately and never mixed with test scores.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "results" / "final"
RESULTS_CSV = OUT_DIR / "final_results.csv"
FIG_METRICS = OUT_DIR / "fig_metric_comparison.png"
FIG_TIME = OUT_DIR / "fig_training_time.png"
FIG_PCA = OUT_DIR / "fig_pca_variance.png"
FIG_MID = OUT_DIR / "fig_mid_vs_final.png"
RUN_INFO = OUT_DIR / "run_info.json"
PCA_CSV = OUT_DIR / "pca_variance.csv"
MID_CSV = ROOT / "results" / "classification" / "metrics_all.csv"
ROLLING_CSV = OUT_DIR / "rolling_results.csv"
ROLLING_INFO = OUT_DIR / "rolling_run_info.json"
FIG_ROLLING = OUT_DIR / "fig_rolling_window.png"
DECK = ROOT / "BDA_Final_Update.pptx"

SEED = 42
TEST_FRACTION, VAL_FRACTION_OF_TRAIN = 0.20, 0.10
PCA_VARIANCE = 0.95

# Feature sets every model is trained on: name -> label used in tables and charts.
FEATURE_SETS = {"full": "Full feature set", "pca": "Global PCA", "pca_block": "Block PCA (adapted)"}
# Extra feature set, trained only with --rolling: the full vector plus the rolling-window features.
ROLLING_SET = "full_rolling"
ALL_FEATURE_SETS = {**FEATURE_SETS, ROLLING_SET: "Full + rolling window"}
# Block PCA compresses only these categorical columns: two hierarchies whose one-hot columns are
# linearly redundant (each country lies in one region and market; each category in one department)
# and whose late rate is flat (docs/DATA_PROFILE.md). Everything else keeps its own column.
PCA_BLOCK = ["market", "order_region", "order_country", "customer_state", "department_name", "category_name"]

# Columns removed before any feature is built, and why (evidence: docs/DATA_PROFILE.md section 5).
LEAKY_DROPPED = {
    "real_shipping_days": "Days for shipping (real): target = real > scheduled days",
    "delivery_status": "Delivery Status: 'Late delivery' <=> target 1",
    "shipping_ts": "shipping date (DateOrders): ship date - order date = real days",
    "order_status": "Order Status: recorded after placement; CANCELED / SUSPECTED_FRAUD => target 0",
    "order_item_profit_ratio": "Order Item Profit Ratio: realised profit, may include fulfilment cost",
    "order_profit": "Order Profit Per Order: realised profit, may include fulfilment cost",
}

# Order-time features (same list as configs/classification.yaml, checked by the leakage guard).
CATEGORICAL = ["shipping_mode", "payment_type", "customer_segment", "market", "order_region",
               "order_country", "customer_state", "department_name", "category_name"]
NUMERIC = ["scheduled_shipping_days", "product_price", "order_item_quantity", "order_item_discount",
           "order_item_discount_rate", "sales", "order_item_total", "store_latitude", "store_longitude",
           "order_n_items", "order_total_value", "order_n_distinct_categories",
           "order_month_of_year", "order_day_of_week", "order_hour"]
# Rolling-window order-volume features (src/features/base.py ORDER_VOLUME_WINDOWS): computed for every
# run, but only the full_rolling feature set (--rolling) feeds them to the models.
ROLLING = ["roll_orders_1d", "roll_orders_7d", "roll_orders_1d_same_mode", "roll_orders_7d_same_mode",
           "roll_orders_1d_same_market", "roll_orders_7d_same_market"]

# name -> (display name, family). Order = order in every table and chart.
MODELS = {
    "logistic_regression": ("Logistic regression", "PySpark MLlib"),
    "random_forest": ("Random forest", "PySpark MLlib"),
    "gbt": ("Gradient boosting (GBT)", "PySpark MLlib"),
    "lightgbm": ("LightGBM", "PySpark + SynapseML"),
    "lstm": ("LSTM", "PyTorch"),
    "cnn": ("CNN", "PyTorch"),
    "encoder_only": ("Encoder-only transformer", "PyTorch"),
    "decoder_only": ("Decoder-only transformer", "PyTorch"),
    "encoder_decoder": ("Encoder-decoder transformer", "PyTorch"),
}
SPARK_MODELS = ["logistic_regression", "random_forest", "gbt", "lightgbm"]
TORCH_MODELS = ["lstm", "cnn", "encoder_only", "decoder_only", "encoder_decoder"]
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]

# Fixed hyper-parameters. LR / RF / GBT use the best settings from the earlier validation grid
# (results/classification/best_params.json); GBT and LightGBM stop early on the validation slice.
SPARK_PARAMS = {
    "logistic_regression": {"regParam": 0.01, "elasticNetParam": 0.5, "maxIter": 100},
    "random_forest": {"numTrees": 150, "maxDepth": 10},
    # validationTol: Spark stops when one tree improves validation loss by < tol * loss. The default
    # 0.01 stopped after the FIRST tree (a 0.1 step never gains 1%), so it is lowered to 1e-4.
    "gbt": {"maxIter": 100, "maxDepth": 5, "stepSize": 0.1, "validationTol": 1e-4},
    "lightgbm": {"numIterations": 500, "learningRate": 0.05, "numLeaves": 31, "earlyStoppingRound": 25,
                 "objective": "binary", "verbosity": -1},
}
# Networks: AdamW with a ReduceLROnPlateau schedule (halve the learning rate once more than
# lr_patience epochs in a row bring no validation-loss gain of min_delta, i.e. after 2 such epochs) and
# early stopping (stop after `patience` such epochs, restore the best epoch). patience > lr_patience + 1,
# so every network gets epochs at the lower rate before it is stopped. Standard values, fixed in
# advance; not tuned on the test set.
TORCH_CFG = {"patch": 16, "d_model": 64, "batch_size": 512, "lr": 1e-3, "weight_decay": 1e-4,
             "max_epochs": 20, "patience": 4, "min_delta": 1e-4,
             "lr_schedule": "ReduceLROnPlateau", "lr_factor": 0.5, "lr_patience": 1, "min_lr": 1e-5}


class EarlyStopping:
    """Stop training when the model starts to overfit.

    Overfitting shows as a validation loss that stops falling while the training loss keeps falling.
    `step` returns True once the validation loss has not improved by more than `min_delta` for
    `patience` epochs in a row. The weights of the best epoch are kept (via `snapshot`, called only
    on improvement) so they can be restored after training.
    """

    def __init__(self, patience: int, min_delta: float = 0.0):
        self.patience, self.min_delta = patience, min_delta
        self.best, self.best_epoch, self.best_state, self.wait = float("inf"), 0, None, 0

    def step(self, epoch: int, val_loss: float, snapshot=lambda: None) -> bool:
        if val_loss < self.best - self.min_delta:
            self.best, self.best_epoch, self.best_state, self.wait = val_loss, epoch, snapshot(), 0
            return False
        self.wait += 1
        return self.wait >= self.patience

    @property
    def improved(self) -> bool:
        return self.wait == 0


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ============================================================================ metrics
def score_metrics(y: np.ndarray, s: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Accuracy, precision, recall, F1 (positive class = late) and ROC-AUC from scores in [0, 1]."""
    y = y.astype(int)
    p = (s >= threshold).astype(int)
    tp, fp = int(((p == 1) & (y == 1)).sum()), int(((p == 1) & (y == 0)).sum())
    tn, fn = int(((p == 0) & (y == 0)).sum()), int(((p == 0) & (y == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    # ROC-AUC = Mann-Whitney U / (n_pos * n_neg), average ranks for ties.
    ranks = pd.Series(s).rank(method="average").to_numpy()
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    auc = (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return {"accuracy": (tp + tn) / len(y), "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "roc_auc": float(auc)}


# ============================================================================ Spark stage
def spark_stage(rows: list[dict], selected: list[str], fsets: list[str]) -> dict:
    """Load, clean, split, preprocess, PCA, fit the four PySpark models on the feature sets `fsets`.
    Returns numpy arrays (for those feature sets) + run info."""
    from pyspark.ml import Pipeline
    from pyspark.ml.classification import GBTClassifier, LogisticRegression, RandomForestClassifier
    from pyspark.ml.feature import PCA, StandardScaler, VectorAssembler, VectorSlicer
    from pyspark.ml.functions import vector_to_array
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    from src.common.config import load_config
    from src.common.io import read_raw_main
    from src.common.leakage import assert_no_leakage
    from src.common.spark_session import get_spark
    from src.common.splits import random_split_by_group
    from src.features.base import ORDER_VOLUME_WINDOWS, add_calendar_features, add_order_volume_features
    from src.features.preprocessing import FeatureSpec, build_preprocessing_stages, slot_names
    from src.ingestion.clean import RAW_SCHEMA, clean_raw
    from src.models.classification.baselines import majority_class, shipping_mode_rule

    cfg = load_config()
    spark = get_spark(cfg, "final", with_synapseml=True)
    try:
        # ---- 1. load + clean + features ------------------------------------------------
        raw = read_raw_main(spark, cfg, schema=RAW_SCHEMA)
        fact, dim = clean_raw(raw, cfg["raw"]["datetime_format"])
        df = fact.join(F.broadcast(dim), on="product_id", how="left").drop(*LEAKY_DROPPED)
        order_w = Window.partitionBy("order_id")  # the whole basket is known at checkout
        df = (df.withColumn("order_n_items", F.count(F.lit(1)).over(order_w))
                .withColumn("order_total_value", F.sum("order_item_total").over(order_w))
                .withColumn("order_n_distinct_categories", F.size(F.collect_set("category_name").over(order_w))))
        assert ROLLING == list(ORDER_VOLUME_WINDOWS), "ROLLING must list the windows in src/features/base.py"
        df = add_order_volume_features(df)  # rolling-window counts of EARLIER orders; no labels used
        df = add_calendar_features(df).withColumn("label", F.col("late_delivery_risk").cast("double"))
        spec = FeatureSpec(CATEGORICAL, NUMERIC)
        assert_no_leakage(spec.all + ROLLING, "late_delivery")
        frame = df.select("order_id", "label", *spec.all, *ROLLING).cache()
        n_rows = frame.count()
        log(f"Loaded {n_rows} rows, {len(spec.all)} input columns")

        # ---- 2. split: 80/20 by order, stratified; 10% of train -> validation ---------------
        train_frac = (1 - TEST_FRACTION) * (1 - VAL_FRACTION_OF_TRAIN)
        val_frac = (1 - TEST_FRACTION) * VAL_FRACTION_OF_TRAIN
        train, val, test = random_split_by_group(frame, "order_id", "label", [train_frac, val_frac, TEST_FRACTION], SEED)

        # Reference rows (not models): majority class and the shipping-mode late-rate rule.
        for name, fn in (("majority_class", majority_class), ("shipping_mode_rule", shipping_mode_rule)):
            pdf = fn(train, test).select("label", "score").toPandas()
            rows.append({"model": name, "display": name.replace("_", " ").capitalize(), "family": "reference",
                         "feature_set": "n/a", **score_metrics(pdf["label"].to_numpy(), pdf["score"].to_numpy()),
                         "status": "ok"})

        # ---- 3. shared preprocessing, fitted on train only -------------------------------
        stages = build_preprocessing_stages(spec, "onehot", scale=False, output_col="features_raw")
        # Centre AND scale: PCA needs centred data, and one scaling for all nine models.
        stages.append(StandardScaler(inputCol="features_raw", outputCol="full", withMean=True, withStd=True))
        prep = Pipeline(stages=stages).fit(train)
        # Slot names come from the assembler output (the scaler drops the attribute metadata).
        names = slot_names(prep.transform(train.limit(1)), "features_raw")
        parts = {n: prep.transform(d).select("label", "full", *ROLLING) for n, d in
                 (("train", train), ("val", val), ("test", test))}
        n_full = len(names)

        # ---- 4a. global PCA on train: explained variance for every k, then the 95% k -------
        def fit_pca(col: str, n_in: int, out: str):
            t0 = time.perf_counter()
            all_pc = PCA(k=n_in, inputCol=col, outputCol="_pc_all").fit(parts["train"])
            c = np.cumsum(all_pc.explainedVariance.toArray())
            kk = int(np.searchsorted(c, PCA_VARIANCE) + 1)
            model = PCA(k=kk, inputCol=col, outputCol=out).fit(parts["train"])
            return model, c, kk, time.perf_counter() - t0

        pca, cum, k, pca_seconds = fit_pca("full", n_full, "pca")
        log(f"Full feature vector: {n_full} columns; global PCA keeps {cum[k - 1]:.4f} of variance with k = {k} "
            f"({pca_seconds:.1f} s)")

        # ---- 4b. block PCA (adaptation): PCA on the redundant one-hot block only -----------
        blk_idx = [i for i, s in enumerate(names) if any(s.startswith(f"{c}_ohe_") for c in PCA_BLOCK)]
        keep_idx = [i for i in range(n_full) if i not in set(blk_idx)]
        slicers = [VectorSlicer(inputCol="full", outputCol="_keep", indices=keep_idx),
                   VectorSlicer(inputCol="full", outputCol="_blk", indices=blk_idx)]
        for sl in slicers:
            parts = {n: sl.transform(d) for n, d in parts.items()}
        pca_b, cum_b, k_b, pca_b_seconds = fit_pca("_blk", len(blk_idx), "_blk_pc")
        joiner = VectorAssembler(inputCols=["_keep", "_blk_pc"], outputCol="pca_block")
        n_block_set = len(keep_idx) + k_b
        log(f"Block PCA: {len(blk_idx)} one-hot columns of {PCA_BLOCK} -> {k_b} components "
            f"({cum_b[k_b - 1]:.4f} of the block's variance, {pca_b_seconds:.1f} s); "
            f"{len(keep_idx)} columns kept as they are; {n_block_set} features in total")
        # ---- 4c. rolling-window features (--rolling only): scaled on training rows, appended to full --
        roll_prep = Pipeline(stages=[
            VectorAssembler(inputCols=ROLLING, outputCol="_roll_raw", handleInvalid="error"),
            StandardScaler(inputCol="_roll_raw", outputCol="_roll", withMean=True, withStd=True),
            VectorAssembler(inputCols=["full", "_roll"], outputCol=ROLLING_SET)]).fit(parts["train"])
        n_roll_set = n_full + len(ROLLING)
        parts = {n: roll_prep.transform(joiner.transform(pca_b.transform(pca.transform(d))))
                 .select("label", "full", "pca", "pca_block", ROLLING_SET).cache() for n, d in parts.items()}
        sizes = {n: d.count() for n, d in parts.items()}
        log(f"Split rows: {sizes}; late rate train/test: "
            f"{parts['train'].agg(F.avg('label')).first()[0]:.4f} / {parts['test'].agg(F.avg('label')).first()[0]:.4f}")
        # GBT and LightGBM get train + validation with an indicator column (early stopping only).
        trainval = (parts["train"].withColumn("is_val", F.lit(False))
                    .unionByName(parts["val"].withColumn("is_val", F.lit(True))))

        # ---- 5. PySpark models ------------------------------------------------------------
        from synapse.ml.lightgbm import LightGBMClassifier
        n_feat = {"full": n_full, "pca": k, "pca_block": n_block_set, ROLLING_SET: n_roll_set}

        def scores(model, d):
            pdf = model.transform(d).select("label", vector_to_array("probability")[1].alias("score")).toPandas()
            return score_metrics(pdf["label"].to_numpy(), pdf["score"].to_numpy())

        for fset in fsets:
            for name in [m for m in SPARK_MODELS if m in selected]:
                common = {"featuresCol": fset, "labelCol": "label"}
                p = SPARK_PARAMS[name]
                if name == "logistic_regression":
                    est, data = LogisticRegression(**common, **p), parts["train"]
                elif name == "random_forest":
                    est, data = RandomForestClassifier(**common, seed=SEED, **p), parts["train"]
                elif name == "gbt":
                    est, data = GBTClassifier(**common, seed=SEED, validationIndicatorCol="is_val", **p), trainval
                else:
                    est, data = LightGBMClassifier(**common, seed=SEED, validationIndicatorCol="is_val", **p), trainval
                log(f"Fitting {name} on {fset} features ...")
                try:
                    t0 = time.perf_counter()
                    model = est.fit(data)
                    fit_s = time.perf_counter() - t0
                    m = scores(model, parts["test"])
                    v = {f"val_{key}": val for key, val in scores(model, parts["val"]).items()}
                    rows.append({"model": name, "display": MODELS[name][0], "family": MODELS[name][1],
                                 "feature_set": fset, "n_features": n_feat[fset], **m, **v, "train_seconds": fit_s,
                                 "iterations": _spark_iterations(name, model), "status": "ok"})
                    log(f"  {name}/{fset}: auc={m['roc_auc']:.4f} f1={m['f1']:.4f} acc={m['accuracy']:.4f} "
                        f"time={fit_s:.1f}s")
                except Exception as exc:  # report honestly, keep going
                    log(f"  {name}/{fset} FAILED: {exc!r}"[:2000])
                    rows.append({"model": name, "display": MODELS[name][0], "family": MODELS[name][1],
                                 "feature_set": fset, "status": f"failed: {type(exc).__name__}: {str(exc)[:200]}"})

        # ---- 6. numpy arrays for the PyTorch models (same split, same preprocessing) ---------
        # One vector column per collect keeps each result well under spark.driver.maxResultSize (1g).
        arrays = {}
        for n, d in (parts.items() if set(selected) & set(TORCH_MODELS) else ()):
            d = d.withColumn("_row", F.monotonically_increasing_id())
            arrays[n] = {}
            for col in fsets:
                pdf = d.select("_row", "label", vector_to_array(col).alias("x")).orderBy("_row").toPandas()
                y = pdf["label"].to_numpy(np.float32)
                # The collects must all return rows in the same order (cached frame, sorted by _row).
                assert "y" not in arrays[n] or np.array_equal(arrays[n]["y"], y), "row order changed between collects"
                arrays[n]["y"] = y
                arrays[n][col] = np.stack(pdf["x"].to_numpy()).astype(np.float32)
        late_rate = {n: float(d.agg(F.avg("label")).first()[0]) for n, d in parts.items()}
        # Training rows: spread of each rolling feature and its correlation with the label.
        stat_names = ("min", "mean", "max", "std", "corr_label")
        vals = train.agg(*[g for c in ROLLING for g in (F.min(c), F.avg(c), F.max(c), F.stddev(c),
                                                        F.corr(c, "label"))]).first()
        roll_stats = {c: dict(zip(stat_names, vals[5 * i:5 * i + 5])) for i, c in enumerate(ROLLING)}
        info = {"n_rows": n_rows, "n_orders": frame.select("order_id").distinct().count(),
                "train_rows": sizes["train"], "val_rows": sizes["val"], "test_rows": sizes["test"],
                "late_rate": late_rate, "n_input_columns": len(spec.all), "n_full_features": n_full,
                "pca_k": k, "pca_variance": float(cum[k - 1]), "pca_fit_seconds": pca_seconds,
                "block_columns": PCA_BLOCK, "block_n_onehot": len(blk_idx), "block_n_kept": len(keep_idx),
                "block_k": k_b, "block_variance": float(cum_b[k_b - 1]), "block_n_features": n_block_set,
                "block_fit_seconds": pca_b_seconds, "cum_variance": cum, "cum_variance_block": cum_b,
                "rolling_columns": ROLLING, "rolling_n_features": n_roll_set,
                "rolling_windows": {c: {"per": p or "all orders", "days": dd} for c, (p, dd) in ORDER_VOLUME_WINDOWS.items()},
                "rolling_train_stats": roll_stats}
        for d in (*parts.values(), frame):
            d.unpersist()
        return {"arrays": arrays, "info": info}
    finally:
        spark.stop()


def _spark_iterations(name: str, model) -> str:
    if name == "gbt":
        return f"trees={len(model.trees)} (early stopping)"
    if name == "lightgbm":
        try:
            return f"best_iteration={model.getBoosterBestIteration()} (early stopping)"
        except Exception:  # noqa: BLE001 - informational only
            return "early stopping"
    if name == "random_forest":
        return f"trees={model.getNumTrees}"
    return f"iterations={model.summary.totalIterations}"


# ============================================================================ PyTorch stage
def torch_models():
    import torch
    from torch import nn

    P, D = TORCH_CFG["patch"], TORCH_CFG["d_model"]

    class Tokens(nn.Module):
        """Tabular -> sequence: the feature vector is cut into T tokens of P values each
        (zero-padded), each token is projected to D dims and gets a learned position."""

        def __init__(self, n_features: int):
            super().__init__()
            self.T = math.ceil(n_features / P)
            self.pad = self.T * P - n_features
            self.proj = nn.Linear(P, D)
            self.pos = nn.Parameter(torch.randn(1, self.T, D) * 0.02)

        def forward(self, x):
            x = nn.functional.pad(x, (0, self.pad)).view(x.shape[0], self.T, P)
            return self.proj(x) + self.pos

    def encoder(layers: int):
        layer = nn.TransformerEncoderLayer(D, nhead=4, dim_feedforward=128, dropout=0.1, batch_first=True)
        return nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)

    class LSTMNet(nn.Module):
        def __init__(self, n):
            super().__init__()
            self.tok, self.lstm = Tokens(n), nn.LSTM(D, 64, batch_first=True)
            self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(64, 1))

        def forward(self, x):
            _, (h, _) = self.lstm(self.tok(x))
            return self.head(h[-1]).squeeze(-1)

    class CNNNet(nn.Module):
        def __init__(self, n):
            super().__init__()
            self.tok = Tokens(n)
            self.conv = nn.Sequential(nn.Conv1d(D, 64, 3, padding=1), nn.ReLU(),
                                      nn.Conv1d(64, 64, 3, padding=1), nn.ReLU())
            self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(128, 1))

        def forward(self, x):
            h = self.conv(self.tok(x).transpose(1, 2))  # (B, 64, T)
            return self.head(torch.cat([h.amax(-1), h.mean(-1)], -1)).squeeze(-1)

    class EncoderOnly(nn.Module):
        """BERT-style: [CLS] + tokens, bidirectional self-attention, classify from [CLS]."""

        def __init__(self, n):
            super().__init__()
            self.tok, self.cls, self.enc = Tokens(n), nn.Parameter(torch.randn(1, 1, D) * 0.02), encoder(2)
            self.head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 1))

        def forward(self, x):
            t = self.tok(x)
            h = self.enc(torch.cat([self.cls.expand(len(t), -1, -1), t], 1))
            return self.head(h[:, 0]).squeeze(-1)

    class DecoderOnly(nn.Module):
        """GPT-style: tokens + [PRED], causal (masked) self-attention, classify from the last position."""

        def __init__(self, n):
            super().__init__()
            self.tok, self.pred, self.dec = Tokens(n), nn.Parameter(torch.randn(1, 1, D) * 0.02), encoder(2)
            self.head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 1))
            self.register_buffer("mask", nn.Transformer.generate_square_subsequent_mask(self.tok.T + 1))

        def forward(self, x):
            t = self.tok(x)
            h = self.dec(torch.cat([t, self.pred.expand(len(t), -1, -1)], 1), mask=self.mask, is_causal=True)
            return self.head(h[:, -1]).squeeze(-1)

    class EncoderDecoder(nn.Module):
        """T5-style: encoder reads the tokens; a 1-token decoder query cross-attends to them."""

        def __init__(self, n):
            super().__init__()
            self.tok, self.query = Tokens(n), nn.Parameter(torch.randn(1, 1, D) * 0.02)
            self.tr = nn.Transformer(D, nhead=4, num_encoder_layers=2, num_decoder_layers=1,
                                     dim_feedforward=128, dropout=0.1, batch_first=True)
            self.head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 1))

        def forward(self, x):
            t = self.tok(x)
            h = self.tr(t, self.query.expand(len(t), -1, -1))
            return self.head(h[:, 0]).squeeze(-1)

    return {"lstm": LSTMNet, "cnn": CNNNet, "encoder_only": EncoderOnly, "decoder_only": DecoderOnly,
            "encoder_decoder": EncoderDecoder}


def torch_stage(arrays: dict, rows: list[dict], selected: list[str], fsets: list[str]) -> None:
    if not set(selected) & set(TORCH_MODELS):
        return
    import torch
    from torch import nn

    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))  # physical cores: faster than hyper-threads here
    builders = torch_models()
    cfg = TORCH_CFG

    def predict(model, X):
        model.eval()
        with torch.no_grad():
            return torch.cat([model(torch.from_numpy(X[i:i + 8192])) for i in range(0, len(X), 8192)])

    for fset in fsets:
        Xtr, ytr = arrays["train"][fset], arrays["train"]["y"]
        Xva, yva = arrays["val"][fset], torch.from_numpy(arrays["val"]["y"])
        Xte, yte = arrays["test"][fset], arrays["test"]["y"]
        for name in [m for m in TORCH_MODELS if m in selected]:
            log(f"Training {name} on {fset} features ({Xtr.shape[1]} inputs) ...")
            try:
                torch.manual_seed(SEED)
                np.random.seed(SEED)
                model = builders[name](Xtr.shape[1])
                opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
                sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    opt, mode="min", factor=cfg["lr_factor"], patience=cfg["lr_patience"],
                    threshold=cfg["min_delta"], threshold_mode="abs", min_lr=cfg["min_lr"])
                stopper = EarlyStopping(cfg["patience"], cfg["min_delta"])
                loss_fn = nn.BCEWithLogitsLoss()
                gen = torch.Generator().manual_seed(SEED)
                Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr)
                t0 = time.perf_counter()
                stopped = False
                for epoch in range(1, cfg["max_epochs"] + 1):
                    model.train()
                    lr = opt.param_groups[0]["lr"]  # rate used in this epoch
                    tot, n = 0.0, 0
                    for idx in torch.randperm(len(Xt), generator=gen).split(cfg["batch_size"]):
                        opt.zero_grad()
                        loss = loss_fn(model(Xt[idx]), yt[idx])
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                        tot, n = tot + loss.item() * len(idx), n + len(idx)
                    val_loss = float(loss_fn(predict(model, Xva), yva))
                    stopped = stopper.step(epoch, val_loss, lambda: copy.deepcopy(model.state_dict()))
                    log(f"  epoch {epoch:2d} train_loss={tot / n:.4f} val_loss={val_loss:.4f} lr={lr:.1e}"
                        f"{' *' if stopper.improved else ''}")
                    if stopped:
                        log(f"  early stop: no validation gain for {cfg['patience']} epochs "
                            f"(best epoch {stopper.best_epoch})")
                        break
                    sched.step(val_loss)
                fit_s = time.perf_counter() - t0
                model.load_state_dict(stopper.best_state)  # weights of the best validation epoch
                best_epoch, lr_end = stopper.best_epoch, opt.param_groups[0]["lr"]
                m = score_metrics(yte, torch.sigmoid(predict(model, Xte)).numpy())
                v = {f"val_{key}": val for key, val in
                     score_metrics(yva.numpy(), torch.sigmoid(predict(model, Xva)).numpy()).items()}
                n_params = sum(p.numel() for p in model.parameters())
                rows.append({"model": name, "display": MODELS[name][0], "family": MODELS[name][1],
                             "feature_set": fset, "n_features": Xtr.shape[1], **m, **v, "train_seconds": fit_s,
                             "iterations": f"epochs={epoch} (best {best_epoch}"
                                           f"{', early stop' if stopped else ''}), lr_end={lr_end:.1e}, "
                                           f"params={n_params}", "status": "ok"})
                log(f"  {name}/{fset}: auc={m['roc_auc']:.4f} f1={m['f1']:.4f} acc={m['accuracy']:.4f} "
                    f"time={fit_s:.1f}s")
            except Exception as exc:
                log(f"  {name}/{fset} FAILED: {exc!r}"[:2000])
                rows.append({"model": name, "display": MODELS[name][0], "family": MODELS[name][1],
                             "feature_set": fset, "status": f"failed: {type(exc).__name__}: {str(exc)[:200]}"})


# ============================================================================ charts
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
# Validated categorical slots 1-3 of the dataviz reference palette (all pairs pass the CVD checks).
C_FULL, C_PCA, C_BLOCK = "#257de0", "#f47230", "#00b894"
FS_COLOR = {"full": C_FULL, "pca": C_PCA, "pca_block": C_BLOCK}
LABEL_BOX = {"boxstyle": "square,pad=0.1", "fc": "white", "ec": "none"}  # keeps reference lines off the numbers


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Calibri", "font.size": 15, "axes.edgecolor": GRID,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                         "savefig.dpi": 200, "savefig.facecolor": "white"})
    return plt


def chart_pca(pcs: pd.DataFrame, meta: dict, path: Path) -> None:
    """Cumulative explained variance of global PCA (all columns) and block PCA (one-hot block only)."""
    plt = _style()
    fig, ax = plt.subplots(figsize=(6.4, 4.7))
    curves = (("global_cumulative", int(meta["pca_k"]), C_PCA, "Global PCA", (12, -10), "left", "top"),
              ("block_cumulative", int(meta["block_k"]), C_BLOCK, "Block PCA", (-12, 6), "right", "bottom"))
    for col, k, color, label, offset, ha, va in curves:
        cum = pcs[col].dropna().to_numpy()
        ax.plot(np.arange(1, len(cum) + 1), cum * 100, color=color, lw=2.2, label=f"{label} ({len(cum)} inputs)")
        ax.plot([k], [cum[k - 1] * 100], "o", ms=10, color=color, mec="white", mew=2, zorder=5)
        ax.annotate(f"k = {k}", (k, cum[k - 1] * 100), xytext=offset, textcoords="offset points",
                    ha=ha, va=va, fontsize=14, color=INK, bbox=LABEL_BOX, zorder=6)
    n = len(pcs)
    ax.axhline(PCA_VARIANCE * 100, color=MUTED, lw=1.2, ls="--", zorder=0)
    ax.text(2, PCA_VARIANCE * 100 + 1.5, "95% of variance", color=MUTED, ha="left", va="bottom", fontsize=14)
    ax.set_xlabel("Number of principal components k")
    ax.set_ylabel("Cumulative explained variance (%)")
    ax.set_ylim(0, 104)
    ax.set_xlim(0, n + 2)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.spines["bottom"].set_color(GRID)
    ax.legend(loc="lower right", frameon=False, fontsize=14)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_mid(mid: pd.DataFrame, res: pd.DataFrame, ref: pd.DataFrame, path: Path) -> None:
    """Mid-presentation (time split) vs final (random grouped split, full features): ROC-AUC.
    Different test sets, so the chart says so in its title; it shows consistency, not a gain."""
    plt = _style()
    names = {"shipping_mode_rule": "Shipping-mode rule",
             **{m: MODELS[m][0].replace(" (GBT)", "") for m in SPARK_MODELS}}
    order = list(names)
    final = pd.concat([ref, res[res.feature_set == "full"]]).set_index("model")["roc_auc"]
    midv = mid.set_index("model")["roc_auc"]
    fig, ax = plt.subplots(figsize=(6.0, 4.3))
    y = np.arange(len(order))[::-1]
    for yi, m in zip(y, order):
        a, b = midv.get(m, np.nan), final.get(m, np.nan)
        ax.plot([a, b], [yi, yi], color=GRID, lw=2.5, zorder=1)
        ax.plot(a, yi, "o", ms=10, color=MUTED, mec="white", mew=1.5, zorder=3)
        ax.plot(b, yi, "o", ms=10, color=C_FULL, mec="white", mew=1.5, zorder=3)
        lo, hi = min(a, b), max(a, b)
        ax.annotate(f"{lo:.3f}", (lo, yi), xytext=(-9, 0), textcoords="offset points", ha="right", va="center",
                    fontsize=14, color=MUTED, bbox=LABEL_BOX)
        ax.annotate(f"{hi:.3f}", (hi, yi), xytext=(9, 0), textcoords="offset points", ha="left", va="center",
                    fontsize=14, color=MUTED, bbox=LABEL_BOX)
    ax.set_yticks(y, [names[m] for m in order])
    lo = min(midv.reindex(order).min(), final.reindex(order).min())
    hi = max(midv.reindex(order).max(), final.reindex(order).max())
    ax.set_xlim(lo - (hi - lo) * 0.35, hi + (hi - lo) * 0.35)
    ax.set_xlabel("Test ROC-AUC")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.tick_params(axis="y", length=0)
    ax.spines["bottom"].set_color(GRID)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=10, color=MUTED, mec="white",
                              label="Mid: time split"),
                       Line2D([], [], marker="o", ls="", ms=10, color=C_FULL, mec="white",
                              label="Final: random split")],
               loc="upper center", ncol=2, frameon=False, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path)
    plt.close(fig)


def _dot_panel(ax, res: pd.DataFrame, metric: str, title: str, log_x: bool = False, fmt: str = "{:.3f}"):
    """One row per model, one dot per feature set; the outermost values are labelled."""
    order = [m for m in MODELS if m in set(res["model"])]
    y = np.arange(len(order))[::-1]
    by_fs = {f: res[res.feature_set == f].set_index("model")[metric] for f in FEATURE_SETS}
    for yi, m in zip(y, order):
        vals = {f: s.get(m, np.nan) for f, s in by_fs.items()}
        fin = [v for v in vals.values() if np.isfinite(v)]
        if len(fin) >= 2:
            ax.plot([min(fin), max(fin)], [yi, yi], color=GRID, lw=2.5, zorder=1)
        for f, v in vals.items():
            if np.isfinite(v):
                ax.plot(v, yi, "o", ms=10, color=FS_COLOR[f], mec="white", mew=1.5, zorder=3)
        if fin:  # label only the two ends, so labels never sit on a dot
            ax.annotate(fmt.format(min(fin)), (min(fin), yi), xytext=(-9, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=14, color=MUTED, bbox=LABEL_BOX, zorder=2)
            ax.annotate(fmt.format(max(fin)), (max(fin), yi), xytext=(9, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=14, color=MUTED, bbox=LABEL_BOX, zorder=2)
    ax.set_yticks(y, [MODELS[m][0] for m in order])
    if log_x:
        ax.set_xscale("log")
    ax.set_title(title, loc="left", fontsize=17, color=INK, pad=10)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.tick_params(axis="y", length=0)
    ax.spines["bottom"].set_color(GRID)


def chart_metrics(res: pd.DataFrame, ref: pd.DataFrame, path: Path) -> None:
    plt = _style()
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.3), sharey=True)
    for ax, metric, title in ((axes[0], "roc_auc", "ROC-AUC"), (axes[1], "f1", "F1 (late = positive)")):
        _dot_panel(ax, res, metric, title)
        rule = ref.loc[ref.model == "shipping_mode_rule", metric]
        if len(rule):
            ax.axvline(rule.iloc[0], color=MUTED, lw=1.2, ls="--", zorder=0)
            ax.annotate(f"shipping-mode rule {rule.iloc[0]:.3f}", (rule.iloc[0], -0.9), xytext=(6, 0),
                        textcoords="offset points", color=MUTED, fontsize=14, ha="left", va="center")
        lo = min(res[metric].min(), rule.iloc[0] if len(rule) else 1)
        hi = res[metric].max()
        pad = (hi - lo) * 0.22
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(-1.6, len(MODELS) - 0.4)
    _legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path)
    plt.close(fig)


def chart_time(res: pd.DataFrame, path: Path) -> None:
    plt = _style()
    fig, ax = plt.subplots(figsize=(12.4, 5.0))
    _dot_panel(ax, res, "train_seconds", "Training time, seconds (log scale)", log_x=True, fmt="{:.0f}")
    lo, hi = res["train_seconds"].min(), res["train_seconds"].max()
    ax.set_xlim(lo / 2.2, hi * 2.2)
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    _legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path)
    plt.close(fig)


def chart_rolling(delta: pd.Series, path: Path) -> None:
    """Change in test ROC-AUC per model when the rolling-window features are added (full + rolling − full)."""
    plt = _style()
    order = [m for m in MODELS if m in delta.index]
    y = np.arange(len(order))[::-1]
    v = delta.reindex(order).to_numpy()
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    ax.barh(y, v, height=0.56, color=C_FULL, zorder=3)
    ax.axvline(0, color=INK, lw=1.2, zorder=4)
    span = max(np.abs(v).max(), 0.002)
    for yi, d in zip(y, v):  # value at the outer end of each bar
        ax.annotate(f"{d:+.4f}".replace("-", "−"), (d, yi), xytext=(7 if d >= 0 else -7, 0),
                    textcoords="offset points", ha="left" if d >= 0 else "right", va="center", fontsize=14,
                    color=INK, bbox=LABEL_BOX, zorder=5)
    ax.set_xlim(-span * 1.9, span * 1.9)
    ax.set_yticks(y, [MODELS[m][0].replace(" transformer", "").replace(" (GBT)", "") for m in order])
    ax.set_xlabel("Change in test ROC-AUC vs full features")
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda t, _: f"{t:+.3f}".replace("-", "−") if t else "0"))
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    ax.tick_params(axis="y", length=0)
    ax.spines["bottom"].set_color(GRID)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _legend(fig):
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", ms=10, color=FS_COLOR[f], mec="white", label=lab)
               for f, lab in FEATURE_SETS.items()]
    fig.legend(handles=handles, loc="upper right", ncol=3, frameon=False, fontsize=15)


# ============================================================================ slides
NAVY, INK_H, MUTED_H, AMBER, TINT, LINE = "14213D", "1F2933", "5B6670", "F2A600", "F3F5F8", "D5DAE1"
BLUE_H, ORANGE_H, WHITE = "257DE0", "F47230", "FFFFFF"
HEAD_FONT, BODY_FONT = "Cambria", "Calibri"


def build_deck(res: pd.DataFrame, ref: pd.DataFrame, meta: dict, mid: pd.DataFrame, deck: Path,
               roll: pd.DataFrame | None = None, rinfo: dict | None = None) -> None:
    """Final-update slides. Every number on a slide is read from results/final/ or the mid-term CSV.
    With `roll` (rows of rolling_results.csv) and `rinfo`, one rolling-window slide follows slide 15."""
    import re

    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
    from pptx.oxml.xmlchemy import OxmlElement
    from pptx.util import Emu, Inches, Pt

    rgb = RGBColor.from_string
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]

    # ------------------------------------------------------------------ drawing helpers
    def text(slide, x, y, w, h, paras, size=16, color=INK_H, font=BODY_FONT, bold=False, anchor=MSO_ANCHOR.TOP,
             align=PP_ALIGN.LEFT, space_after=6, name=None):
        """paras: list of str or (str | [(run_text, {opts})], {para opts})."""
        tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        if name:
            tb.name = name
        _fill_frame(tb.text_frame, paras, size, color, font, bold, anchor, align, space_after)
        return tb

    def _fill_frame(tf, paras, size, color, font, bold, anchor, align, space_after):
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = anchor
        for i, para in enumerate(paras):
            popts = {}
            if isinstance(para, tuple):
                para, popts = para
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = popts.get("align", align)
            p.space_after = Pt(popts.get("space_after", space_after))
            for rt, ro in (para if isinstance(para, list) else [(para, {})]):
                r = p.add_run()
                r.text = rt
                f = r.font
                f.name = ro.get("font", popts.get("font", font))
                f.size = Pt(ro.get("size", popts.get("size", size)))
                f.bold = ro.get("bold", popts.get("bold", bold))
                f.italic = ro.get("italic", False)
                f.color.rgb = rgb(ro.get("color", popts.get("color", color)))

    def box(slide, x, y, w, h, fill=TINT, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06):
        s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
        s.fill.solid()
        s.fill.fore_color.rgb = rgb(fill)
        if line:
            s.line.color.rgb = rgb(line)
            s.line.width = Pt(1.25)
        else:
            s.line.fill.background()
        s.shadow.inherit = False
        if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
            s.adjustments[0] = radius
        return s

    def node(slide, x, y, w, h, paras, fill=TINT, color=NAVY, size=15, bold=True, line=None,
             shape=MSO_SHAPE.ROUNDED_RECTANGLE):
        """A diagram box whose own text frame holds centred text."""
        b = box(slide, x, y, w, h, fill=fill, line=line, shape=shape)
        tf = b.text_frame
        _fill_frame(tf, paras, size, color, BODY_FONT, bold, MSO_ANCHOR.MIDDLE, PP_ALIGN.CENTER, 2)
        tf.margin_left = tf.margin_right = Inches(0.06)
        return b

    def arrow(slide, x1, y1, x2, y2, color=MUTED_H):
        c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
        c.line.color.rgb = rgb(color)
        c.line.width = Pt(1.75)
        tail = OxmlElement("a:tailEnd")
        tail.set("type", "triangle")
        c.line._get_or_add_ln().append(tail)
        return c

    def badge(slide, x, y, label, fill=NAVY, color=WHITE, w=None):
        w = w or 0.22 + 0.105 * len(label)
        return node(slide, x, y, w, 0.36, [label], fill=fill, color=color, size=13)

    def header(slide, num, kicker, title):
        text(slide, 0.6, 0.38, 12.1, 0.32, [f"{num:02d}   {kicker.upper()}"], size=14, color="B07900", bold=True)
        text(slide, 0.6, 0.72, 12.1, 0.95, [title], size=30, color=NAVY, font=HEAD_FONT, bold=True, name="Title")

    def notes(slide, s):
        slide.notes_slide.notes_text_frame.text = s

    def dark(slide):
        bg = slide.background.fill
        bg.solid()
        bg.fore_color.rgb = rgb(NAVY)

    def table(slide, x, y, widths, rows, row_h=0.36, size=14, styles=None):
        """rows: list of lists of str. styles(r, c) -> dict(bold, fill, color, align)."""
        gf = slide.shapes.add_table(len(rows), len(widths), Inches(x), Inches(y), Inches(sum(widths)),
                                    Inches(row_h * len(rows)))
        tbl = gf.table
        tbl.first_row = tbl.horz_banding = False
        for j, wd in enumerate(widths):
            tbl.columns[j].width = Inches(wd)
        for r, row in enumerate(rows):
            tbl.rows[r].height = Inches(row_h)
            for c, val in enumerate(row):
                st = {"bold": False, "fill": WHITE if r % 2 else TINT, "color": INK_H,
                      "align": PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER, **(styles(r, c) if styles else {})}
                ce = tbl.cell(r, c)
                ce.fill.solid()
                ce.fill.fore_color.rgb = rgb(st["fill"])
                ce.margin_left = ce.margin_right = Inches(0.06)
                ce.margin_top = ce.margin_bottom = Inches(0.02)
                ce.vertical_anchor = MSO_ANCHOR.MIDDLE
                p = ce.text_frame.paragraphs[0]
                p.alignment = st["align"]
                run = p.add_run()
                run.text = val
                run.font.size, run.font.bold, run.font.name = Pt(st.get("size", size)), st["bold"], BODY_FONT
                run.font.color.rgb = rgb(st["color"])
        return tbl

    def head_style(n_head=1):
        return lambda r, c: {"bold": True, "fill": NAVY, "color": WHITE} if r < n_head else {}

    # ------------------------------------------------------------------ numbers used on the slides
    by = {f: res[res.feature_set == f].set_index("model") for f in FEATURE_SETS}
    full, gpca, bpca = by["full"], by["pca"], by["pca_block"]
    ok = [m for m in MODELS if all(m in d.index for d in by.values())]
    refi = ref.set_index("model")
    rule, maj = refi.loc["shipping_mode_rule"], refi.loc["majority_class"]
    name = lambda m: MODELS[m][0]  # noqa: E731
    short = lambda m: name(m).replace(" transformer", "").replace("Gradient boosting (GBT)", "Gradient boosting")  # noqa: E731
    D, k, kb, nb = int(meta["n_full_features"]), int(meta["pca_k"]), int(meta["block_k"]), int(meta["block_n_features"])
    n_blk, n_keep = int(meta["block_n_onehot"]), int(meta["block_n_kept"])
    auc_full = full["roc_auc"].reindex(ok)
    best_m = auc_full.idxmax()
    d_auc = {f: (by[f]["roc_auc"] - full["roc_auc"]).reindex(ok) for f in ("pca", "pca_block")}
    d_f1 = {f: (by[f]["f1"] - full["f1"]).reindex(ok) for f in ("pca", "pca_block")}
    t_full = full["train_seconds"].reindex(ok)
    deep_mean_t = t_full[TORCH_MODELS].mean()
    lgbm_t = t_full["lightgbm"]
    params = {m: int(re.search(r"params=(\d+)", str(full.loc[m, "iterations"])).group(1)) for m in TORCH_MODELS}
    tokens = {f: math.ceil(n / TORCH_CFG["patch"]) for f, n in (("full", D), ("pca", k), ("pca_block", nb))}
    late_test = meta["late_rate"]["test"]
    # Derived facts the narrative text depends on; the wording below follows them, so it stays true on a re-run.
    glb, blk = d_auc["pca"], d_auc["pca_block"]
    blk_out = blk[blk < -0.02]                       # models block PCA clearly hurt
    blk_in = blk.drop(blk_out.index)
    blk_tol = blk_in.abs().max()
    out_txt = ", ".join(f"{short(m)} {v:+.3f}" for m, v in blk_out.items())
    glb_all_lose = bool((glb < 0).all())
    glb_rng = f"{-glb.max():.3f}–{-glb.min():.3f}"
    lin = auc_full[["logistic_regression", "random_forest"]]
    rest = auc_full.drop(lin.index)
    two_tier = lin.max() < rest.min()
    spark_best = auc_full[SPARK_MODELS].idxmax()
    deep_best = auc_full[TORCH_MODELS].idxmax()
    deep_gap = auc_full[deep_best] - auc_full[spark_best]
    lgbm_fastest = t_full.idxmin() == "lightgbm"
    tr_t = pd.concat([by[f]["train_seconds"].reindex(["encoder_only", "decoder_only", "encoder_decoder"])
                      for f in FEATURE_SETS])
    tr_min = f"{tr_t.min() / 60:.0f}–{tr_t.max() / 60:.0f} minutes"

    # ================================================================== 1 title
    s = prs.slides.add_slide(blank)
    dark(s)
    text(s, 0.8, 1.0, 7.4, 0.4, ["GIKI  ·  BIG DATA ANALYTICS  ·  FINAL UPDATE"], size=16, color=AMBER, bold=True)
    text(s, 0.8, 1.6, 7.4, 2.4, ["Predicting late-delivery risk in a smart supply chain"], size=40, color=WHITE,
         font=HEAD_FONT, bold=True, name="Title")
    text(s, 0.8, 3.45, 7.2, 0.9, ["DataCo dataset · PySpark and PyTorch · nine baselines on three feature sets, "
                                  "with PCA adapted to the data"], size=18, color="C9D2DE")
    text(s, 0.8, 4.95, 7.4, 1.2, [("Abdul Wadood  ·  Anila Kiran  ·  Muhammad Sanawar  ·  Rayyan Mehmood",
                                   {"size": 17, "color": WHITE}), ("December 2026", {"size": 16, "color": "C9D2DE"})])
    stats = [(f"{meta['n_rows']:,}", "order items"), ("9 × 3", "baselines × feature sets"),
             (f"{D} → {nb}", "features with block PCA")]
    for i, (big, small) in enumerate(stats):
        y = 1.15 + i * 1.75
        box(s, 8.75, y, 3.85, 1.45, fill="1E3054")
        text(s, 9.05, y + 0.18, 3.3, 0.75, [big], size=36, color=AMBER, font=HEAD_FONT, bold=True)
        text(s, 9.05, y + 0.92, 3.3, 0.45, [small], size=15, color="C9D2DE")
    notes(s, "Good morning. We are Abdul Wadood, Anila Kiran, Muhammad Sanawar and Rayyan Mehmood. Our project "
             "predicts, at the moment an order is placed, whether it will be delivered late. This final update "
             "continues our mid-term work: the four PySpark baselines are now joined by five deep-learning "
             "baselines, and we apply PCA, the dimensionality-reduction algorithm from class, in its textbook form "
             "and in a form adapted to our data. Nine models times three feature sets gives 27 runs, all on the "
             "same split and the same test rows.")

    # ================================================================== 2 goal
    s = prs.slides.add_slide(blank)
    header(s, 2, "Project goal", "Flag risky orders at checkout, before they ship")
    text(s, 0.6, 1.95, 5.75, 2.4, [
        f"{late_test * 100:.0f}% of order items in our test set arrived late. Once an order has shipped, it is "
        "too late to act.",
        "Task: binary classification of Late_delivery_risk (1 = late), using only information known when the "
        "order is placed.",
    ], size=18, space_after=14)
    box(s, 0.6, 4.35, 5.75, 2.1, fill=NAVY)
    text(s, 0.9, 4.55, 5.2, 0.4, ["Bar to beat: the shipping-mode rule"], size=16, bold=True, color=AMBER)
    for j, (big, small) in enumerate(((f"{rule['accuracy']:.3f}", "accuracy"), (f"{rule['roc_auc']:.3f}", "ROC-AUC"))):
        text(s, 0.9 + j * 2.6, 5.05, 2.4, 0.7, [big], size=34, bold=True, color=WHITE, font=HEAD_FONT)
        text(s, 0.9 + j * 2.6, 5.8, 2.4, 0.4, [small], size=15, color="C9D2DE")
    steps = [("1", "Order placed", "mode, product, destination, basket, time"),
             ("2", "Model scores risk", "P(late) for each order item"),
             ("3", "Act early", "upgrade shipping, warn customer, re-plan stock")]
    for i, (n, head, sub) in enumerate(steps):
        y = 1.95 + i * 1.6
        box(s, 6.9, y, 5.8, 1.3, fill=TINT)
        node(s, 7.15, y + 0.33, 0.64, 0.64, [n], fill=NAVY, color=AMBER, size=20, shape=MSO_SHAPE.OVAL)
        text(s, 8.05, y + 0.2, 4.5, 1.0, [(head, {"size": 20, "bold": True, "color": NAVY}),
                                          (sub, {"size": 16, "color": MUTED_H})], space_after=2)
    notes(s, "The goal is an early warning. A model that scores each order at checkout lets the company upgrade "
             "shipping or warn the customer before the delay happens. Only order-time information is allowed, "
             "so anything recorded after shipping is excluded. The honest bar to beat is a one-line rule: "
             "predict the training late rate of the order's shipping mode. On our test set that rule alone "
             f"reaches accuracy {rule['accuracy']:.3f} and ROC-AUC {rule['roc_auc']:.3f}.")

    # ================================================================== 3 problem + approach
    s = prs.slides.add_slide(blank)
    header(s, 3, "Problem statement and approach", "Two questions, one Spark-to-PyTorch pipeline")
    for i, (q, body) in enumerate((("Q1", "Which of nine baselines best predicts late delivery from order-time "
                                           "data, and by how much do they beat the shipping-mode rule?"),
                                   ("Q2", "Can dimensionality reduction (PCA) shrink the one-hot feature space "
                                          "without losing accuracy, and does adapting it to our data help?"))):
        x = 0.6 + i * 6.15
        box(s, x, 1.85, 5.95, 1.15, fill=TINT)
        badge(s, x + 0.25, 2.24, q, fill=AMBER, color=NAVY, w=0.6)
        text(s, x + 1.05, 1.98, 4.7, 0.95, [body], size=16, anchor=MSO_ANCHOR.MIDDLE)
    row1 = [("Raw CSV", f"{meta['n_rows']:,} × 53"), ("Spark clean", "schema, cp1252"),
            ("Leakage guard", f"drop {len(meta['leaky_dropped'])} columns"),
            ("Features", f"{meta['n_input_columns']} order-time"), ("Split", "72 / 8 / 20 by order")]
    for i, (h, sub) in enumerate(row1):
        x = 0.6 + i * 2.5
        node(s, x, 3.35, 2.05, 1.0, [(h, {"size": 16}), (sub, {"size": 13, "bold": False, "color": MUTED_H})],
             fill=NAVY if i == 2 else TINT, color=WHITE if i == 2 else NAVY)
        if i == 2:
            s.shapes[-1].text_frame.paragraphs[1].runs[0].font.color.rgb = rgb("C9D2DE")
        if i:
            arrow(s, x - 0.45, 3.85, x - 0.02, 3.85)
    arrow(s, 0.6 + 4 * 2.5 + 1.02, 4.35, 0.6 + 4 * 2.5 + 1.02, 4.62)
    node(s, 10.25, 4.62, 2.45, 0.9, [("One-hot + scale", {"size": 16}),
                                     (f"{D} columns", {"size": 13, "bold": False, "color": MUTED_H})])
    branches = [("Full", f"{D} features", C_FULL[1:]), ("Global PCA", f"{k} components", C_PCA[1:]),
                ("Block PCA", f"{nb} features", C_BLOCK[1:])]
    for i, (h, sub, col) in enumerate(branches):
        y = 4.55 + i * 0.75
        node(s, 6.55, y, 2.6, 0.62, [[(h + "  ", {"size": 15}), (sub, {"size": 13, "bold": False})]],
             fill=WHITE, line=col, color=NAVY)
        arrow(s, 10.25, 5.07, 9.17, y + 0.31)
        arrow(s, 6.55, y + 0.31, 5.6, 5.07)
    node(s, 3.1, 4.62, 2.5, 0.9, [("9 baselines", {"size": 16}),
                                  ("4 PySpark · 5 PyTorch", {"size": 13, "bold": False, "color": MUTED_H})])
    arrow(s, 3.1, 5.07, 2.62, 5.07)
    node(s, 0.6, 4.62, 2.0, 0.9, [("Test metrics", {"size": 16}),
                                  ("5 + training time", {"size": 13, "bold": False, "color": MUTED_H})],
         fill=NAVY, color=WHITE)
    s.shapes[-1].text_frame.paragraphs[1].runs[0].font.color.rgb = rgb("C9D2DE")
    text(s, 0.6, 6.85, 12.1, 0.4, ["Spark handles loading, cleaning, splitting, encoding, PCA and the four "
                                   "PySpark models; the same arrays then feed the five PyTorch models."],
         size=14, color=MUTED_H)
    notes(s, "Two questions drive the project. First, which baseline predicts late delivery best and by how much "
             "it beats the simple rule. Second, whether PCA can shrink the feature space, and whether adapting PCA "
             "to the structure of our data helps. The pipeline reads the raw CSV with Spark, cleans it, removes "
             "columns that reveal the outcome, builds 24 order-time features and splits by order. One-hot "
             f"encoding and scaling give {D} columns. From there we build three versions of every row: the full "
             f"vector, a global PCA with {k} components, and our block PCA with {nb} features, and every model is "
             "trained on all three.")

    # ================================================================== 4 dataset
    s = prs.slides.add_slide(blank)
    header(s, 4, "Dataset", "DataCo Smart Supply Chain: 180k order items, 2015–2018")
    stats = [(f"{meta['n_rows']:,}", "rows (order items)"), ("53", "raw columns"), (f"{meta['n_orders']:,}", "orders"),
             (f"{(meta['late_rate']['train'] * meta['train_rows'] + meta['late_rate']['val'] * meta['val_rows'] + late_test * meta['test_rows']) / meta['n_rows'] * 100:.1f}%",
              "late (target = 1)")]
    for i, (big, small) in enumerate(stats):
        x = 0.6 + i * 3.08
        box(s, x, 1.95, 2.85, 1.45, fill=TINT)
        text(s, x + 0.25, 2.1, 2.4, 0.7, [big], size=32, color=NAVY, font=HEAD_FONT, bold=True)
        text(s, x + 0.25, 2.85, 2.4, 0.4, [small], size=16, color=MUTED_H)
    text(s, 0.6, 3.75, 5.9, 3.2, [
        ("Source and content", {"size": 20, "bold": True, "color": NAVY}),
        "Kaggle: shashwatwork / dataco-smart-supply-chain-for-big-data-analysis (Constante et al., 2019); "
        "91.5 MB CSV, Windows-1252 encoded.",
        "One row per order item: shipping mode, payment type, customer segment and location, market and region, "
        "product and category, price, quantity, discount, order time.",
        "Target: Late_delivery_risk (1 = late). Orders from Jan 2015 to Jan 2018.",
    ], size=16, space_after=8)
    text(s, 6.85, 3.75, 5.9, 3.2, [
        ("Caveats, stated up front", {"size": 20, "bold": True, "color": NAVY}),
        "Not millions of records: 180,519 rows fit in laptop memory. We show Spark pipelines and a measured "
        "scaling benchmark, not true big-data scale.",
        "The data is synthetic: for example real shipping days are uniformly random within a shipping mode, "
        "which caps what any model can learn.",
    ], size=16, space_after=8)
    notes(s, "The dataset is DataCo Smart Supply Chain from Kaggle: 180,519 order-item rows and 53 columns, "
             f"{meta['n_orders']:,} orders between January 2015 and January 2018. The target is Late_delivery_risk; "
             "about 55 percent of rows are late, so the classes are only mildly imbalanced. Two caveats: this is "
             "180 thousand rows, not millions, so we demonstrate Spark pipelines rather than claim big-data scale, "
             "and the data is generated, which limits accuracy for every model.")

    # ================================================================== 5 preprocessing
    s = prs.slides.add_slide(blank)
    header(s, 5, "Data preprocessing", "Keep checkout-time facts, drop outcome-revealing columns")
    text(s, 0.6, 1.9, 5.9, 0.4, ["Features (order-time only)"], size=20, bold=True, color=NAVY)
    feats = [("9 categorical", "shipping mode, payment type, customer segment, market, order region, order "
                               "country, customer state, department, category"),
             ("9 item and store numbers", "scheduled days, price, quantity, discount, discount rate, sales, "
                                           "item total, store latitude and longitude"),
             ("3 basket features", "items in order, order value, distinct categories (Spark window over order)"),
             ("3 calendar features", "month, day of week, hour of the order")]
    for i, (h, d) in enumerate(feats):
        y = 2.45 + i * 1.12
        box(s, 0.6, y, 5.9, 0.98, fill=TINT)
        text(s, 0.85, y + 0.1, 5.45, 0.85, [(h, {"size": 16, "bold": True, "color": NAVY}),
                                            (d, {"size": 14, "color": INK_H})], space_after=1)
    text(s, 6.85, 1.9, 5.9, 0.4, ["Dropped before any feature is built"], size=20, bold=True, color=NAVY)
    leak_rows = [["Column", "Why it is dropped"],
                 ["Days for shipping (real)", "target = real > scheduled days"],
                 ["Delivery Status", "'Late delivery' ⇔ target = 1"],
                 ["Shipping date", "ship date − order date = real days"],
                 ["Order Status", "recorded after placement"],
                 ["Profit, profit ratio", "realised after fulfilment"]]
    table(s, 6.85, 2.45, [2.55, 3.35], leak_rows, row_h=0.42, size=14, styles=head_style())
    leaky = pd.read_csv(MID_CSV).set_index("model").loc["gbt_LEAKY_do_not_compare"]
    box(s, 6.85, 5.2, 5.9, 1.6, fill=NAVY)
    text(s, 7.15, 5.35, 5.35, 1.35, [
        ("Why it matters", {"size": 16, "bold": True, "color": AMBER}),
        (f"Mid-term diagnostic: GBT with these columns scored ROC-AUC {leaky['roc_auc']:.3f} and accuracy "
         f"{leaky['accuracy']:.3f}, a sure sign of leakage. A code guard now rejects them.",
         {"size": 15, "color": WHITE})], space_after=4)
    notes(s, "Preprocessing keeps only information available when the order is placed: nine categorical columns, "
             "twelve item and store numbers, three basket features computed with a Spark window over the order, "
             "and three calendar features. We also dropped personal data, IDs, exact duplicate columns and "
             "high-cardinality city columns. The columns on the right reveal the outcome. In our mid-term "
             "diagnostic, keeping them gave a perfect score, so a leakage guard in the code now refuses to train "
             "if any of them appears. Categorical columns are one-hot encoded and everything is standardised, "
             "fitted on training rows only.")

    # ================================================================== 6 mid-term baselines
    s = prs.slides.add_slide(blank)
    header(s, 6, "Mid-presentation recap", "Mid-term: four PySpark baselines on a time-based split")
    midi = mid.set_index("model")
    fmt = lambda v: "–" if pd.isna(v) else f"{v:.3f}"  # noqa: E731
    mid_rows = [["Model (time split)", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]]
    for m, lab in (("majority_class", "Majority class"), ("shipping_mode_rule", "Shipping-mode rule"),
                   ("logistic_regression", "Logistic regression"), ("random_forest", "Random forest"),
                   ("gbt", "Gradient boosting"), ("lightgbm", "LightGBM *")):
        r = midi.loc[m]
        mid_rows.append([lab] + [fmt(r.get(c)) for c in ("accuracy", "precision", "recall", "f1", "roc_auc")])
    table(s, 0.6, 1.95, [3.0, 0.95, 0.95, 0.85, 0.8, 0.95], mid_rows, row_h=0.42, size=14,
          styles=lambda r, c: {"bold": True, "fill": NAVY, "color": WHITE} if r == 0 else
          ({"color": MUTED_H} if r in (1, 2) else {}))
    text(s, 0.6, 5.0, 7.5, 1.9, [
        "Train < Jan 2017, validation Jan–Jun 2017, test ≥ Jul 2017; grid search on validation.",
        "* LightGBM finished on this split only in a re-run whose table was not saved; values from its "
        "log (logs/baselines_docker.log), precision and recall not logged.",
        "Different test rows from the final split: compare within a table, not across.",
    ], size=14, color=MUTED_H, space_after=6)
    mods = [("Fraud detection", "LR / RF / GBT, best PR-AUC 0.093 vs 0.023 prior"),
            ("Customer segments", "K-means k = 4, silhouette 0.520"),
            ("Market basket", "FPGrowth: max lift 0.96, no complements"),
            ("Demand forecast", "4-week mean beat GBT / RF / GLR (RMSE 38.6)"),
            ("Scaling benchmark", "10× data: 1 → 8 cores, 548 s → 199 s")]
    text(s, 8.6, 1.95, 4.15, 0.4, ["Other modules, also done at mid-term"], size=16, bold=True, color=NAVY)
    for i, (h, d) in enumerate(mods):
        y = 2.45 + i * 0.88
        box(s, 8.6, y, 4.15, 0.78, fill=TINT)
        text(s, 8.8, y + 0.08, 3.85, 0.7, [(h, {"size": 15, "bold": True, "color": NAVY}),
                                          (d, {"size": 13, "color": INK_H})], space_after=0)
    notes(s, "At the mid-presentation we had the four PySpark baselines on a time-based split: train before "
             "2017, validate on the first half of 2017, test from July 2017. Random forest led with ROC-AUC "
             f"{midi.loc['random_forest', 'roc_auc']:.3f}. LightGBM ran on this split in a later re-run; its "
             "summary table was not saved, so its numbers come from that run's log. The other team modules, fraud "
             "detection, segmentation, market-basket analysis, demand forecasting and a Spark scaling benchmark, "
             "were also completed then and are unchanged. For the final update we kept all of this and added the "
             "deep models, LightGBM in the same run, and PCA, on one shared 80/20 split.")

    # ================================================================== 7 PySpark baselines
    s = prs.slides.add_slide(blank)
    header(s, 7, "PySpark baselines", "Four distributed models on one Spark ML pipeline")
    stages = ["Spark DataFrame", "StringIndexer", "OneHotEncoder", "VectorAssembler", "StandardScaler",
              "PCA (optional)", "Estimator"]
    for i, st in enumerate(stages):
        x = 0.6 + i * 1.77
        node(s, x, 1.9, 1.5, 0.75, [st], size=13, fill=NAVY if i == 6 else TINT, color=WHITE if i == 6 else NAVY)
        if i:
            arrow(s, x - 0.26, 2.275, x - 0.02, 2.275)
    cards = [("Logistic regression", "LogisticRegression", "elastic net λ = 0.01, α = 0.5",
              "gradients summed across partitions (OWL-QN)"),
             ("Random forest", "RandomForestClassifier", "150 trees, depth 10",
              "split statistics from binned features, per partition"),
             ("Gradient boosting", "GBTClassifier", "depth 5, step 0.1, ≤ 100 trees",
              f"early stopping on validation kept {_num(full.loc['gbt', 'iterations'], 'trees')} trees"),
             ("LightGBM", "SynapseML LightGBMClassifier", "31 leaves, rate 0.05, ≤ 500 rounds",
              f"one LightGBM worker per partition; best round "
              f"{_num(full.loc['lightgbm', 'iterations'], 'best_iteration')}")]
    for i, (h, cls, hp, dist) in enumerate(cards):
        x = 0.6 + i * 3.08
        box(s, x, 3.0, 2.85, 3.3, fill=TINT)
        badge(s, x + 0.25, 3.22, "PySpark", fill=AMBER, color=NAVY, w=1.1)
        text(s, x + 0.25, 3.75, 2.4, 2.5, [(h, {"size": 19, "bold": True, "color": NAVY, "font": HEAD_FONT}),
                                           (cls, {"size": 13, "color": "B07900", "bold": True}),
                                           (hp, {"size": 15}), (dist, {"size": 14, "color": MUTED_H})],
             space_after=7)
    text(s, 0.6, 6.55, 12.1, 0.6, ["LR, RF and GBT settings are the best values from the mid-term validation "
                                   "grid. LightGBM runs inside Spark through Microsoft SynapseML (the Spark 4.1 "
                                   "build), not as a separate library."], size=14, color=MUTED_H)
    notes(s, "All four required PySpark baselines share one Spark ML pipeline: string indexing, one-hot encoding, "
             "vector assembly and standard scaling, optionally followed by PCA. Logistic regression uses an "
             "elastic-net penalty; Spark sums the gradients across partitions. Random forest and gradient-boosted "
             "trees are Spark MLlib; GBT stops early on the validation slice. For LightGBM we used Microsoft "
             "SynapseML, which starts one LightGBM worker inside each Spark task and links them over the network, "
             "so it is distributed LightGBM on Spark DataFrames rather than the standalone Python package. "
             "SynapseML only publishes Spark 4 builds for 4.0 and 4.1, which is why we pinned PySpark 4.1.4.")

    # ================================================================== 8 deep baselines
    s = prs.slides.add_slide(blank)
    header(s, 8, "Deep-learning baselines", "Five PyTorch networks read the same row as a token sequence")
    node(s, 0.6, 2.0, 2.0, 1.0, [("Feature vector", {"size": 15}),
                                 (f"{D} / {k} / {nb} values", {"size": 13, "bold": False, "color": MUTED_H})])
    arrow(s, 2.62, 2.5, 2.98, 2.5)
    node(s, 3.0, 2.0, 2.1, 1.0, [("Cut into tokens", {"size": 15}),
                                 (f"{TORCH_CFG['patch']} values each, zero-padded", {"size": 13, "bold": False,
                                                                                    "color": MUTED_H})])
    arrow(s, 5.12, 2.5, 5.48, 2.5)
    node(s, 5.5, 2.0, 2.1, 1.0, [("Embed", {"size": 15}),
                                 (f"linear {TORCH_CFG['patch']} → {TORCH_CFG['d_model']} + position",
                                  {"size": 13, "bold": False, "color": MUTED_H})])
    deep = [("lstm", "64 hidden units, last state"), ("cnn", "2 × Conv1d (k = 3), max + mean pool"),
            ("encoder_only", "[CLS] + 2 bidirectional layers"), ("decoder_only", "[PRED] last, causal mask"),
            ("encoder_decoder", "2 encoder + 1 decoder layer")]
    for i, (m, d) in enumerate(deep):
        y = 1.8 + i * 0.68
        node(s, 8.0, y, 3.3, 0.6, [(f"{short(m)} · {params[m]:,} params", {"size": 14}),
                                   (d, {"size": 12, "bold": False, "color": MUTED_H})], fill=TINT)
        arrow(s, 7.62, 2.5, 7.98, y + 0.3)
        arrow(s, 11.32, y + 0.3, 11.68, 3.17)
    node(s, 11.7, 2.67, 1.05, 1.0, [("P(late)", {"size": 15}), ("sigmoid", {"size": 12, "bold": False,
                                                                           "color": "C9D2DE"})],
         fill=NAVY, color=WHITE)
    train_rows = [["Training setting", "Same for all five networks"],
                  ["Loss", "binary cross-entropy (BCEWithLogits)"],
                  ["Optimiser", f"AdamW, lr {TORCH_CFG['lr']:g}, weight decay {TORCH_CFG['weight_decay']:g}"],
                  ["LR schedule", f"halve after {TORCH_CFG['lr_patience'] + 1} epochs without val. gain, "
                                  f"floor {TORCH_CFG['min_lr']:g}"],
                  ["Batches / epochs", f"{TORCH_CFG['batch_size']} rows, ≤ {TORCH_CFG['max_epochs']} epochs"],
                  ["Early stopping", f"stop after {TORCH_CFG['patience']} epochs without val. gain; "
                                     "best epoch restored"],
                  ["Hardware", "CPU only, 4 threads, seed 42"]]
    table(s, 0.6, 3.4, [2.2, 4.8], train_rows, row_h=0.38, size=14,
          styles=lambda r, c: {"bold": True, "fill": NAVY, "color": WHITE} if r == 0 else {})
    text(s, 8.0, 5.45, 4.75, 1.2, [("Same task, same rows", {"size": 16, "bold": True, "color": NAVY}),
                                   ("One logit per order item, trained and tested on exactly the rows the "
                                    "Spark models use.", {"size": 14, "color": INK_H})], space_after=3)
    text(s, 0.6, 6.75, 12.1, 0.5, [f"Tokens per row: {tokens['full']} (full), {tokens['pca']} (global PCA), "
                                   f"{tokens['pca_block']} (block PCA). A table row has no natural order, so the "
                                   "token order is fixed but arbitrary."], size=14, color=MUTED_H)
    notes(s, "Sequence models need a sequence, and a table row is not one. Our adaptation, similar to image "
             f"patches in vision transformers: the standardised row is cut into tokens of {TORCH_CFG['patch']} "
             f"values, each token is projected to {TORCH_CFG['d_model']} dimensions and gets a learned position. "
             "The LSTM reads the tokens in order; the CNN slides two convolutions over them; the encoder-only "
             "model is BERT-style with a classification token; the decoder-only model is GPT-style, with a causal "
             "mask and a prediction token at the end; the encoder-decoder model lets one decoder query attend to "
             "the encoded tokens. All five output one logit and are trained with binary cross-entropy and AdamW. "
             f"When the validation loss has not improved for {TORCH_CFG['lr_patience'] + 1} epochs, the learning "
             f"rate is halved; once it has not improved for {TORCH_CFG['patience']} epochs, the network has "
             "started to overfit or has stopped learning, so training stops "
             "and the weights of the best validation epoch are restored. They solve exactly the same task on exactly the same rows as "
             "the Spark models.")

    # ================================================================== 9 algorithm
    s = prs.slides.add_slide(blank)
    header(s, 9, "Big Data Analytics algorithm", "Dimensionality reduction: PCA in Spark ML")
    pick = [["Course algorithm", "Needs", "Fit to our task"],
            ["Locality Sensitive Hashing", "similarity search", "no retrieval task"],
            ["PageRank", "a link graph", "orders are not linked"],
            ["Community detection", "a graph", "not per-order risk"],
            ["Dimensionality reduction", "many correlated columns", f"{D} one-hot columns ✓"]]
    table(s, 0.6, 1.95, [2.6, 1.9, 2.2], pick, row_h=0.44, size=14,
          styles=lambda r, c: {"bold": True, "fill": NAVY, "color": WHITE} if r == 0 else
          ({"bold": True, "fill": "FFE8A3"} if r == 4 else {}))
    text(s, 0.6, 4.4, 6.65, 2.6, [
        ([("How Spark runs it: ", {"bold": True, "color": NAVY}),
          ("one distributed pass over the rows builds the D × D covariance matrix; the small matrix is then "
           "eigen-decomposed on the driver. Cost: O(n·D²) spread over executors, plus O(D³) once.", {})],
         {"space_after": 12}),
        ([("Choosing k: ", {"bold": True, "color": NAVY}),
          ("the smallest k whose components keep at least 95% of the variance, decided on training rows.", {})],
         {}),
    ], size=16)
    box(s, 7.6, 1.95, 5.15, 4.6, fill=NAVY)
    text(s, 7.95, 2.2, 4.5, 4.2, [
        ("The maths", {"size": 20, "bold": True, "color": AMBER}),
        ("Standardised training rows X (n × D)", {"size": 15, "color": "C9D2DE"}),
        ("Σ = XᵀX / (n − 1)", {"size": 22, "color": WHITE, "font": HEAD_FONT}),
        ("Σ = V Λ Vᵀ,  λ₁ ≥ λ₂ ≥ … ≥ 0", {"size": 22, "color": WHITE, "font": HEAD_FONT}),
        ("Z = X Vₖ  (first k eigenvectors)", {"size": 22, "color": WHITE, "font": HEAD_FONT}),
        ("min k :  (λ₁ + … + λₖ) / Σλ ≥ 0.95", {"size": 20, "color": WHITE, "font": HEAD_FONT}),
    ], space_after=14)
    notes(s, "From the four course algorithms we chose dimensionality reduction with PCA. LSH answers similarity "
             "search questions, and PageRank and community detection need a graph; our task is a per-order "
             f"classification with no links between orders. What we do have is {D} one-hot columns, many of them "
             "redundant, which is exactly the setting PCA addresses. Spark computes the covariance matrix in one "
             "distributed pass, then eigen-decomposes the small matrix on the driver. We project onto the top k "
             "eigenvectors, with k the smallest number that keeps 95 percent of the variance.")

    # ================================================================== 10 adaptation
    s = prs.slides.add_slide(blank)
    header(s, 10, "Adaptation to our project", "Block PCA: compress only the redundant hierarchies")
    node(s, 0.6, 1.95, 2.85, 1.05, [(f"{n_blk} one-hot columns", {"size": 15}),
                                     ("market › region › country, customer state, department › category",
                                      {"size": 12, "bold": False, "color": MUTED_H})], line=C_BLOCK[1:], fill=WHITE)
    arrow(s, 3.47, 2.47, 3.93, 2.47)
    node(s, 3.95, 1.95, 1.4, 1.05, [("PCA", {"size": 16}), ("95%", {"size": 13, "bold": False,
                                                                     "color": "C9D2DE"})], fill=NAVY, color=WHITE)
    arrow(s, 5.37, 2.47, 5.83, 2.47)
    node(s, 5.85, 1.95, 1.35, 1.05, [(f"{kb}", {"size": 18}), ("components", {"size": 12, "bold": False,
                                                                             "color": MUTED_H})])
    node(s, 0.6, 3.3, 2.85, 1.05, [(f"{n_keep} columns kept as is", {"size": 15}),
                                    ("shipping mode, payment, segment, 15 numeric",
                                     {"size": 12, "bold": False, "color": MUTED_H})], fill=WHITE, line=LINE)
    arrow(s, 3.47, 3.82, 5.83, 3.82)
    node(s, 5.85, 3.3, 1.35, 1.05, [(f"{n_keep}", {"size": 18}), ("columns", {"size": 12, "bold": False,
                                                                             "color": MUTED_H})])
    text(s, 0.6, 4.65, 6.6, 2.4, [
        ([("Why: ", {"bold": True, "color": NAVY}),
          ("PCA keeps variance, not signal. Shipping mode carries most of the signal but is 3 of "
           f"{D} unit-variance columns, so a global PCA can blur it.", {})], {"space_after": 8}),
        ([("Result: ", {"bold": True, "color": NAVY}),
          (f"{D} → {nb} features ({100 * (1 - nb / D):.0f}% fewer) vs {k} for global PCA. Same 95% rule, "
           "fitted on training rows only; nothing was tuned on the test set.", {})], {"space_after": 8}),
        ([("In Spark: ", {"bold": True, "color": NAVY}),
          ("VectorSlicer → PCA → VectorAssembler.", {})], {}),
    ], size=15)
    s.shapes.add_picture(str(FIG_PCA), Inches(7.55), Inches(1.95), width=Inches(5.2))
    notes(s, "This is our adaptation. Textbook PCA runs over all columns, and its only goal is to keep variance. "
             "But variance is not signal: shipping mode carries most of the predictive signal, yet after "
             f"standardising it is only three of {D} equal-variance columns, so a global PCA can mix it into "
             "components dominated by geography. Our data has a known structure we can use: every country lies in "
             "one region and one market, and every category in one department, so their one-hot columns are "
             f"linearly redundant. Block PCA compresses only those {n_blk} columns, to {kb} components, and passes "
             f"the {n_keep} informative columns through untouched, {nb} features in total. It uses the same 95 "
             "percent rule, fitted on training rows only, built from Spark's VectorSlicer, PCA and VectorAssembler. "
             f"The chart shows the two variance curves: global PCA needs {k} of {D} components, block PCA {kb} of "
             f"{n_blk}.")

    # ================================================================== 11 methodology
    s = prs.slides.add_slide(blank)
    header(s, 11, "Experimental methodology", "Same rows, same preprocessing, test set scored once")
    total = meta["train_rows"] + meta["val_rows"] + meta["test_rows"]
    x0, wbar = 0.6, 12.13
    segs = [("Train", meta["train_rows"], NAVY, WHITE), ("Val.", meta["val_rows"], AMBER, NAVY),
            ("Test", meta["test_rows"], "8FA3BF", NAVY)]
    x = x0
    for lab, n, fill, col in segs:
        wseg = wbar * n / total
        detail = f"{n:,} rows · {n / total * 100:.0f}%" if wseg > 2 else f"{n / total * 100:.0f}%"
        node(s, x, 1.95, wseg - 0.04, 0.8, [[(f"{lab}  ", {"size": 16}), (detail, {"size": 14, "bold": False})]],
             fill=fill, color=col)
        x += wseg
    text(s, 0.6, 2.85, 12.1, 0.4, [f"Split by order (all items of an order stay together), stratified by label, "
                                   f"seed {meta['seed']}; validation {meta['val_rows']:,} rows. Late rate: train {meta['late_rate']['train']:.3f}, "
                                   f"validation {meta['late_rate']['val']:.3f}, test {late_test:.3f}."],
         size=14, color=MUTED_H)
    proto = [("1", "Fit on train only", "indexers, encoder, scaler and both PCAs see training rows only"),
             ("2", "Validation for stopping only", "GBT, LightGBM and the five networks stop at the best "
                                                    "validation loss; LR and RF never see it"),
             ("3", "Settings fixed in advance", "no tuning on the test set; LR / RF / GBT reuse mid-term grid "
                                                "winners"),
             ("4", "Score the test set once", "threshold 0.5 for every model; one metrics function for all 27 runs"),
             ("5", "Report validation apart", "validation metrics are saved in their own columns, never "
                                              "mixed with test"),
             ("6", "Time on one laptop", "4 cores / 8 threads, 15.7 GB RAM; fit time only, data already cached")]
    for i, (n, h, d) in enumerate(proto):
        x, y = 0.6 + (i % 2) * 6.15, 3.5 + (i // 2) * 1.15
        box(s, x, y, 5.95, 1.0, fill=TINT)
        node(s, x + 0.2, y + 0.22, 0.56, 0.56, [n], fill=NAVY, color=AMBER, size=16, shape=MSO_SHAPE.OVAL)
        text(s, x + 0.95, y + 0.1, 4.85, 0.85, [(h, {"size": 16, "bold": True, "color": NAVY}),
                                                (d, {"size": 13, "color": INK_H})], space_after=1)
    notes(s, f"Every model sees the same {meta['train_rows']:,} training rows, the same {meta['val_rows']:,} "
             f"validation rows and the same {meta['test_rows']:,} test rows. The split is by order and stratified "
             "by the label, with a fixed seed, so it is identical on every run. All preprocessing, including both "
             "PCAs, is fitted on training rows only. The validation slice is only used for early stopping. "
             "Hyper-parameters were fixed before this run, the logistic regression, random forest and GBT values "
             "from the mid-term validation grid, so the test set is scored exactly once per model and never used "
             "for any choice. We also save validation metrics, in separate columns.")

    # ================================================================== 12 metrics
    s = prs.slides.add_slide(blank)
    header(s, 12, "Evaluation measures", "Five quality measures plus training time")
    cards = [("Accuracy", "(TP + TN) / N", "Share of items classified correctly"),
             ("Precision", "TP / (TP + FP)", "Of items flagged late, how many were late"),
             ("Recall", "TP / (TP + FN)", "Of late items, how many we caught"),
             ("F1", "2 · P · R / (P + R)", "Balance of precision and recall"),
             ("ROC-AUC", "P(score_late > score_on-time)", "Ranking quality, threshold-free: main metric"),
             ("Training time", "wall-clock fit, seconds", "Same laptop for every run")]
    for i, (head, formula, what) in enumerate(cards):
        x, y = 0.6 + (i % 3) * 4.1, 1.95 + (i // 3) * 2.45
        box(s, x, y, 3.85, 2.15, fill=TINT)
        text(s, x + 0.3, y + 0.25, 3.3, 1.8, [(head, {"size": 22, "bold": True, "color": NAVY, "font": HEAD_FONT}),
                                              (formula, {"size": 17, "color": "B07900", "bold": True}),
                                              (what, {"size": 16, "color": INK_H})], space_after=8)
    notes(s, "We report five quality measures and training time. The positive class is 'late'. Accuracy, "
             "precision, recall and F1 use a fixed 0.5 probability threshold for every model; ROC-AUC uses the raw "
             "scores and is threshold-free, so it is our main ranking metric. All are computed by one function "
             "from each model's test-set scores, so they are comparable. Training time is wall-clock fitting "
             "time on one laptop, measured after the data is cached.")

    # ================================================================== 13 results table
    s = prs.slides.add_slide(blank)
    top = auc_full.sort_values(ascending=False)
    header(s, 13, "Results · test set, full features",
           f"All nine within {top.iloc[0] - top.iloc[-1]:.3f} ROC-AUC; {short(best_m)} ranks first "
           f"({top.iloc[0]:.3f})")
    cols = ["accuracy", "precision", "recall", "f1", "roc_auc", "val_roc_auc", "train_seconds"]
    heads = ["Model", "Framework", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "Val. AUC", "Time (s)"]
    best = {c: (full[c].reindex(ok).min() if c == "train_seconds" else full[c].reindex(ok).max()) for c in cols}
    rows = [heads]
    for m in MODELS:
        r = full.loc[m]
        rows.append([short(m), "PySpark" if m in SPARK_MODELS else "PyTorch"] +
                    [f"{r[c]:.0f}" if c == "train_seconds" else f"{r[c]:.3f}" for c in cols])
    for m, lab in (("shipping_mode_rule", "Shipping-mode rule"), ("majority_class", "Majority class")):
        r = refi.loc[m]
        rows.append([lab, "reference"] + [f"{r[c]:.3f}" for c in cols[:5]] + ["–", "–"])

    def res_style(r, c):
        if r == 0:
            return {"bold": True, "fill": NAVY, "color": WHITE}
        if r > len(MODELS):
            return {"color": MUTED_H, "fill": WHITE}
        if c >= 2:
            m, col = list(MODELS)[r - 1], cols[c - 2]
            if np.isclose(full.loc[m, col], best[col]):
                return {"bold": True, "fill": "FFE8A3"}
        if c == 1 and list(MODELS)[r - 1] in SPARK_MODELS:
            return {"color": "B07900", "bold": True}
        return {}
    table(s, 0.6, 1.8, [2.45, 1.25, 1.12, 1.12, 1.02, 0.95, 1.12, 1.12, 1.0], rows, row_h=0.37, size=14,
          styles=res_style)
    text(s, 0.6, 1.8 + 0.37 * len(rows) + 0.15, 12.1, 0.5, [
        f"Highlighted = best per column. Test set: {meta['test_rows']:,} rows. Val. AUC = validation slice, "
        "shown apart (GBT, LightGBM and the networks also used it for early stopping)."],
        size=13, color=MUTED_H)
    notes(s, f"The full test-set table on the {meta['test_rows']:,} test rows, full feature set. Ranked by "
             "ROC-AUC: " + "; ".join(f"{short(m)} {v:.3f}" for m, v in top.items()) + ". The spread between the "
             f"best and the worst is only {top.iloc[0] - top.iloc[-1]:.3f}. "
             + (f"Logistic regression and random forest form a lower tier near {lin.mean():.3f}; the boosted trees "
                f"and the deep networks sit between {rest.min():.3f} and {rest.max():.3f}, close to tied. "
                if two_tier else "")
             + ("LightGBM is also the fastest to train. " if lgbm_fastest else "")
             + f"The shipping-mode rule reaches ROC-AUC {rule['roc_auc']:.3f}; the best model adds "
               f"{top.iloc[0] - rule['roc_auc']:.3f}. Validation AUC is shown separately; on average it is "
               f"{(full['roc_auc'] - full['val_roc_auc']).reindex(ok).mean():.3f} below the test AUC.")

    # ================================================================== 14 feature sets
    s = prs.slides.add_slide(blank)
    g, b = d_auc["pca"].mean(), d_auc["pca_block"].mean()
    header(s, 14, "Results · PCA vs adapted PCA",
           f"Block PCA: {len(blk_in)} of {len(blk)} within {blk_tol:.3f} AUC; global PCA lowers all {len(glb)}"
           if glb_all_lose else f"Mean change in ROC-AUC: global PCA {g:+.3f}, block PCA {b:+.3f}")
    s.shapes.add_picture(str(FIG_METRICS), Inches(0.6), Inches(1.75), width=Inches(12.13))
    text(s, 0.6, 6.95, 12.1, 0.4, [
        f"ROC-AUC change vs full ({D} features): global PCA ({k}) {glb_rng.replace('–', ' to ')} lower, mean "
        f"{g:+.3f}; block PCA ({nb}) mean {b:+.3f}, median {blk.median():+.3f}"
        + (f", the mean pulled down by {out_txt}" if len(blk_out) else "") + ". Dashed line = shipping-mode rule."],
        size=13, color=MUTED_H)
    notes(s, "Each row is one model; blue is the full feature set, orange global PCA, green our block PCA. Left is "
             "ROC-AUC, right F1. Change in ROC-AUC with global PCA, per model: "
             + "; ".join(f"{short(m)} {d_auc['pca'][m]:+.3f}" for m in ok)
             + ". With block PCA: " + "; ".join(f"{short(m)} {d_auc['pca_block'][m]:+.3f}" for m in ok)
             + f". On average global PCA changes ROC-AUC by {g:+.3f} and block PCA by {b:+.3f}. "
             + (f"The block-PCA mean is dominated by one run, {out_txt}: its validation loss stopped improving after "
                "a few epochs, and its validation AUC was just as low, so this is a failed training run, not a "
                "test-set accident. We report it as it is rather than re-running until it looks better. "
                if len(blk_out) else "")
             + "Both PCAs used the same 95 percent rule and the same test rows, so the difference comes from what "
               "is compressed.")

    # ================================================================== 15 training time
    s = prs.slides.add_slide(blank)
    tr = {f: (by[f]["train_seconds"] / full["train_seconds"]).reindex(ok) for f in ("pca", "pca_block")}
    header(s, 15, "Results · training cost",
           f"Deep models took {deep_mean_t / lgbm_t:.0f}× longer than LightGBM for a similar score")
    s.shapes.add_picture(str(FIG_TIME), Inches(0.6), Inches(1.8), width=Inches(12.13))
    text(s, 0.6, 6.85, 12.1, 0.5, [
        f"Full features: LightGBM {lgbm_t:.0f} s; mean of the five networks {deep_mean_t:.0f} s. PCA fit itself: "
        f"global {meta['pca_fit_seconds']:.0f} s, block {meta['block_fit_seconds']:.0f} s (all k, training rows)."],
        size=13, color=MUTED_H)
    notes(s, "Training time per model on a log scale, for the three feature sets. Ratios of PCA time to full time, "
             "global: " + "; ".join(f"{short(m)} {tr['pca'][m]:.2f}x" for m in ok)
             + ". Block: " + "; ".join(f"{short(m)} {tr['pca_block'][m]:.2f}x" for m in ok)
             + f". The deep networks dominate the cost; each transformer run took {tr_min} on CPU. "
               "PCA does not reliably save time. "
             + ("With global PCA all three tree models train slower, because dense components replace sparse "
                "one-hot columns. "
                if all(tr["pca"][m] > 1 for m in ("random_forest", "gbt", "lightgbm")) else "")
             + "Logistic regression and the networks change mostly with how many iterations or epochs pass "
               "before convergence or early stopping. Times are from one laptop, so they compare models with each other, not absolute "
               "cluster speed.")

    # ================================================================== 15b rolling window (with --rolling results)
    extra = 0
    if roll is not None and len(roll):
        extra = 1
        rr = roll.set_index("model")
        r_ok = [m for m in ok if m in rr.index]
        dr = rr["roc_auc"].reindex(r_ok) - full["roc_auc"].reindex(r_ok)
        chart_rolling(dr, FIG_ROLLING)
        st = rinfo["rolling_train_stats"]
        flat = ["roll_orders_1d", "roll_orders_7d", "roll_orders_1d_same_market", "roll_orders_7d_same_market"]
        modec = ["roll_orders_1d_same_mode", "roll_orders_7d_same_mode"]
        flat_r = max(abs(st[c]["corr_label"]) for c in flat)
        mode_r = [st[c]["corr_label"] for c in modec]
        best_r = rr["roc_auc"].reindex(r_ok).idxmax()
        n_up = int((dr > 0).sum())
        s = prs.slides.add_slide(blank)
        header(s, 16, "Results · rolling-window features",
               (f"Rolling-window counts shift ROC-AUC by only {dr.min():+.4f} to {dr.max():+.4f}"
                if dr.abs().max() < 0.01 else
                f"Rolling-window counts change ROC-AUC by {dr.min():+.3f} to {dr.max():+.3f}").replace("-", "−"))
        s.shapes.add_picture(str(FIG_ROLLING), Inches(0.6), Inches(1.8), width=Inches(7.0))
        cards = [("What we added",
                  f"{len(ROLLING)} counts of earlier orders per order: last 1 and 7 days; all orders, same shipping "
                  "mode, same market. Spark window rangeBetween(−days, −1 s): the order itself never counts, no "
                  "labels used."),
                 ("Result",
                  (f"{n_up} of {len(dr)} models gain; mean change {dr.mean():+.4f}. Best: {short(best_r)} "
                   f"{rr.loc[best_r, 'roc_auc']:.3f} (without them: {short(best_m)} {auc_full.max():.3f}).")
                  .replace("-", "−")),
                 ("Why so little",
                  f"Orders arrive evenly (about {st['roll_orders_1d']['mean']:.0f} a day), so overall and "
                  f"same-market counts barely relate to lateness (|r| ≤ {flat_r:.3f}). Same-mode counts do "
                  f"(r = {min(mode_r):.2f}), but only because they echo shipping mode, already a feature."
                  .replace("-", "−"))]
        for i, (h, d) in enumerate(cards):
            y = 1.85 + i * 1.62
            box(s, 7.95, y, 4.78, 1.47, fill=TINT)
            text(s, 8.2, y + 0.14, 4.3, 1.25, [(h, {"size": 17, "bold": True, "color": NAVY}),
                                               (d, {"size": 14, "color": INK_H})], space_after=2)
        text(s, 0.6, 6.95, 12.1, 0.4, [
            f"Same split, rows and preprocessing as the main run (checked); {D} + {len(ROLLING)} = "
            f"{rinfo['rolling_n_features']} features. Main results unchanged; extra run in rolling_results.csv."],
            size=13, color=MUTED_H)
        notes(s, "This is an extra experiment: rolling-window features in the final pipeline. For every order we "
                 "count how many orders were placed in the one day and the seven days before it, overall, with the "
                 "same shipping mode and in the same market. The Spark window ends one second before the order, so "
                 "the order itself is never counted, and no labels are used, so there is no leakage. We added these "
                 f"six numbers to the {D} full features and retrained all nine models on the same split. Change in "
                 "ROC-AUC per model: " + "; ".join(f"{short(m)} {dr[m]:+.4f}" for m in r_ok)
                 + f". The mean change is {dr.mean():+.4f}. The reason: in this synthetic data orders arrive at an "
                   f"even rate, about {st['roll_orders_1d']['mean']:.0f} a day, so the overall and same-market counts "
                   f"are unrelated to lateness, with correlations of at most {flat_r:.3f}. The same-mode counts do "
                   f"correlate, at {min(mode_r):.2f}, but only because a busy shipping mode is usually Standard Class, "
                   "and shipping mode is already a feature. So rolling windows add no new information here; they "
                   "would matter in real data where warehouse congestion delays deliveries.")

    # ================================================================== 16 discussion
    s = prs.slides.add_slide(blank)
    header(s, 16 + extra, "Analysis and discussion", "The data, not the model, sets the ceiling")
    finds = [("Two tiers, small gaps" if two_tier else "Models are close together",
              f"LR and RF {lin.min():.3f}–{lin.max():.3f}; boosted trees and networks {rest.min():.3f}–"
              f"{rest.max():.3f} ROC-AUC." if two_tier else
              f"Best {short(best_m)} {top.iloc[0]:.3f}, worst {short(top.index[-1])} {top.iloc[-1]:.3f} ROC-AUC."),
             ("Small gain over the rule",
              f"+{top.iloc[0] - rule['roc_auc']:.3f} ROC-AUC over shipping mode alone: in this synthetic data, real "
              "shipping days are random within a mode."),
             ("Deep models tie, at a cost" if abs(deep_gap) < 0.005 else
              ("Deep models lead slightly" if deep_gap > 0 else "Deep models trail"),
              f"Best network {short(deep_best)} {auc_full[deep_best]:.3f} vs {short(spark_best)} "
              f"{auc_full[spark_best]:.3f}, at {deep_mean_t / lgbm_t:.0f}× LightGBM's time on average."),
             ("Adapt PCA to the data",
              (f"Global PCA lowered every model ({glb_rng}). " if glb_all_lose else f"Global PCA: {g:+.3f} mean. ")
              + f"Block PCA: {len(blk_in)} of {len(blk)} within {blk_tol:.3f}, {100 * (1 - nb / D):.0f}% fewer "
                "features" + (f"; {out_txt}." if len(blk_out) else "."))]
    for i, (h, d) in enumerate(finds):
        y = 1.9 + i * 1.27
        box(s, 0.6, y, 6.3, 1.12, fill=TINT)
        node(s, 0.8, y + 0.28, 0.56, 0.56, [str(i + 1)], fill=NAVY, color=AMBER, size=16, shape=MSO_SHAPE.OVAL)
        text(s, 1.55, y + 0.1, 5.2, 1.0, [(h, {"size": 17, "bold": True, "color": NAVY}),
                                          (d, {"size": 14, "color": INK_H})], space_after=2)
    s.shapes.add_picture(str(FIG_MID), Inches(7.45), Inches(1.85), width=Inches(5.25))
    mid_auc = midi.loc[list(SPARK_MODELS), "roc_auc"].astype(float)
    fin_auc = full["roc_auc"].reindex(list(SPARK_MODELS))
    mid_rank, fin_rank = list(mid_auc.sort_values(ascending=False).index), list(fin_auc.sort_values(ascending=False).index)
    gain_mid = mid_auc.max() - float(midi.loc["shipping_mode_rule", "roc_auc"])
    gain_fin = fin_auc.max() - rule["roc_auc"]
    if mid_rank == fin_rank:
        rank_txt = "The PySpark ranking is the same on both."
    else:
        rank_txt = f"{short(mid_rank[0])} led at mid-term, {short(fin_rank[0])} leads now"
        rank_txt += f"; {short(fin_rank[-1])} is last on both." if mid_rank[-1] == fin_rank[-1] else "."
    text(s, 7.3, 5.82, 5.45, 1.35, [
        ("Mid-term vs final, PySpark models", {"size": 15, "bold": True, "color": NAVY}),
        (f"Different test rows (time vs random split): a consistency check, not an improvement. {rank_txt} "
         f"Best gain over the rule: +{gain_mid:.3f} mid-term, +{gain_fin:.3f} final.",
         {"size": 13, "color": MUTED_H})], space_after=3)
    mid_lines = "; ".join(f"{short(m)} mid {midi.loc[m, 'roc_auc']:.3f}, final {full.loc[m, 'roc_auc']:.3f}"
                          for m in SPARK_MODELS)
    notes(s, "Four findings. One: "
             + (f"there are two tiers. Logistic regression and random forest reach about {lin.mean():.3f}; the "
                f"boosted trees and all five networks reach {rest.min():.3f} to {rest.max():.3f}. Within the top "
                "tier the gaps are tiny, so model choice matters less than the data. " if two_tier else
                "the nine models are close together, so model choice matters less than the data. ")
             + "Two: the best model adds only a few points of ROC-AUC over the shipping-mode rule, because in this "
               "generated data the actual shipping time is random within a shipping mode. Three: the best network, "
               f"{short(deep_best)}, scores {auc_full[deep_best]:.3f} against {auc_full[spark_best]:.3f} for "
               f"{short(spark_best)}, at many times the cost; tabular rows have no natural sequence for them to "
               "exploit. Four: PCA works better when adapted. "
             + (f"Global PCA lowered every model, by {glb_rng.replace('–', ' to ')}. " if glb_all_lose else "")
             + f"Block PCA kept {len(blk_in)} of {len(blk)} models within {blk_tol:.3f}"
             + (f"; the exception is {out_txt}, a training run that failed on validation as well. " if len(blk_out)
                else ". ")
             + "On the right, the PySpark models on the mid-term time split versus the final random split: "
             + f"{mid_lines}. These are different test sets, so we read this as a consistency check only. "
             + rank_txt + " The gain of the best model over the shipping-mode rule is similar on both, "
             + f"{gain_mid:.3f} and {gain_fin:.3f}. One possible reason for the change in order: the random-forest "
               "settings came from the time-split validation grid and were not re-tuned for the new split.")

    # ================================================================== 17 limitations
    s = prs.slides.add_slide(blank)
    header(s, 17 + extra, "Challenges and limitations", "What we hit, and what still limits the results")
    lims = [("Leakage", "Four columns reveal the outcome (diagnostic AUC 1.000). Fixed with a code guard."),
            ("Spark 4 on Windows", "Hadoop winutils, a Windows-1252 charset flag, and SynapseML only for Spark "
                                   "4.0 / 4.1, so PySpark is pinned to 4.1.4."),
            ("Early stopping bug", "Spark GBT's default validationTol (0.01) stopped after one tree; set to "
                                   "1e-4."),
            ("CPU-only compute", f"Transformers take {tr_min} per run; networks untuned, one seed each"
                                 + (f" ({short(blk_out.index[0])} failed on block PCA)." if len(blk_out) else ".")),
            ("Scale and realism", "180k synthetic rows, not millions; random delivery times cap every model."),
            ("Split choice", "Final results use a random split; markets rotate over time, so a time split is "
                             "the stricter test.")]
    for i, (h, d) in enumerate(lims):
        x, y = 0.6 + (i % 3) * 4.1, 1.95 + (i // 3) * 2.45
        box(s, x, y, 3.85, 2.15, fill=TINT)
        text(s, x + 0.3, y + 0.25, 3.3, 1.8, [(h, {"size": 19, "bold": True, "color": NAVY, "font": HEAD_FONT}),
                                              (d, {"size": 15, "color": INK_H})], space_after=8)
    notes(s, "Challenges and limitations. Leakage was the biggest trap: four columns reveal the outcome, and a "
             "diagnostic run with them scored a perfect 1.0. Running Spark 4 on Windows needed Hadoop binaries "
             "and a charset flag, and SynapseML exists only for Spark 4.0 and 4.1. Spark's GBT early stopping "
             "stopped after a single tree with the default tolerance, which we found and fixed. Compute was a "
             "laptop CPU, so the deep models were not tuned and each ran with a single seed"
             + (f"; the {short(blk_out.index[0])} on block-PCA features stopped learning after a few epochs, which "
                "several seeds would show as noise or as a real weakness" if len(blk_out) else "")
             + ". The data is 180 thousand synthetic rows, and the "
             "final comparison uses a random split, while a time split is the stricter test.")

    # ================================================================== 18 conclusion
    s = prs.slides.add_slide(blank)
    dark(s)
    text(s, 0.8, 0.55, 11.5, 0.4, [f"{18 + extra}   CONCLUSION AND FUTURE WORK"], size=14, color=AMBER, bold=True)
    text(s, 0.8, 0.9, 11.8, 0.9, [f"{short(best_m)} leads, and block PCA keeps the score"
                                  if len(blk_in) >= len(blk) - 1 else f"{short(best_m)} leads on all nine baselines"],
         size=34, color=WHITE, font=HEAD_FONT, bold=True, name="Title")
    lgbm_txt = ("LightGBM on Spark is both the best and the fastest model" if best_m == "lightgbm" and lgbm_fastest
                else "LightGBM on Spark is near the top")
    concl = [f"All nine baselines ran on one split: best ROC-AUC {top.iloc[0]:.3f} ({short(best_m)}), "
             f"+{top.iloc[0] - rule['roc_auc']:.3f} over the shipping-mode rule.",
             f"{lgbm_txt} ({lgbm_t:.0f} s). The networks reach {auc_full[TORCH_MODELS].max():.3f} at "
             f"{deep_mean_t / lgbm_t:.0f}× the time.",
             f"Block PCA cuts {D} → {nb} features; {len(blk_in)} of {len(blk)} models stay within {blk_tol:.3f} "
             f"ROC-AUC" + (f" ({out_txt})" if len(blk_out) else "")
             + (". Global PCA lowered all nine." if glb_all_lose else f". Global PCA: {g:+.3f} mean.")]
    text(s, 0.8, 2.05, 5.4, 0.4, ["Conclusion"], size=20, bold=True, color=AMBER)
    for i, c in enumerate(concl):
        box(s, 0.8, 2.6 + i * 1.4, 5.4, 1.22, fill="1E3054")
        text(s, 1.05, 2.72 + i * 1.4, 4.95, 1.05, [c], size=15, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
    steps = [("Time-based re-run", "All nine on the month-based split, the stricter test."),
             ("Cost-aware threshold", "Pick the threshold from the cost of a missed late order."),
             ("Tune the networks", "Search depth, width and token size on validation, on a GPU."),
             ("Scale out", "Run the pipeline on a multi-node cluster with 10× replicated data.")]
    text(s, 6.75, 2.05, 5.8, 0.4, ["Next steps"], size=20, bold=True, color=AMBER)
    for i, (h, d) in enumerate(steps):
        y = 2.6 + i * 1.05
        box(s, 6.75, y, 5.8, 0.9, fill="1E3054")
        text(s, 7.0, y + 0.1, 5.35, 0.75, [(h, {"size": 16, "bold": True, "color": AMBER}),
                                           (d, {"size": 14, "color": WHITE})], space_after=1)
    notes(s, "To conclude. All nine required baselines ran on one shared split with consistent metrics. "
             f"{short(best_m)} ranks first with ROC-AUC {top.iloc[0]:.3f}"
             + (" and trains in seconds" if best_m == "lightgbm" and lgbm_fastest else "")
             + "; the deep networks come close but add cost, not accuracy, on this tabular task. PCA works better "
               f"when adapted: block PCA cuts the features from {D} to {nb} and keeps {len(blk_in)} of {len(blk)} "
               f"models within {blk_tol:.3f} ROC-AUC"
             + (f", with the {short(blk_out.index[0])} as the one failure" if len(blk_out) else "")
             + (", while global PCA lowered every model. " if glb_all_lose else ". ")
             + "Next, we would re-run all nine "
             "on the time-based split, choose the decision threshold from business cost, tune the networks on a "
             "GPU, and run the pipeline on a real multi-node cluster. Thank you; we are happy to take questions.")

    deck.parent.mkdir(parents=True, exist_ok=True)
    prs.save(deck)
    log(f"Saved {deck}")


def _num(text: str, key: str) -> str:
    """Number after 'key=' in an iterations string such as 'trees=21 (early stopping)'."""
    import re
    m = re.search(rf"{key}=(\d+)", str(text))
    return m.group(1) if m else "?"


# ============================================================================ main
def load_mid_results() -> pd.DataFrame:
    """Mid-presentation results (time split), from the earlier run_baselines.py output.

    LightGBM finished on the time split only in the Docker re-run, whose CSV was not written; its
    test metrics are copied from logs/baselines_docker.log (line '[time] lightgbm ...') and marked."""
    mid = pd.read_csv(MID_CSV)
    mid = mid[(mid.split == "time") & mid.kind.isin(["model", "reference"])].copy()
    mid["source"] = "results/classification/metrics_all.csv"
    lgbm = {"split": "time", "model": "lightgbm", "kind": "model", "accuracy": 0.7212, "f1": 0.7087,
            "roc_auc": 0.7758, "pr_auc": 0.8400, "source": "logs/baselines_docker.log"}
    return pd.concat([mid, pd.DataFrame([lgbm])], ignore_index=True)


def report(deck: Path) -> None:
    allres = pd.read_csv(RESULTS_CSV, keep_default_na=False, na_values=[""])
    ref = allres[allres.family == "reference"]
    res = allres[(allres.family != "reference") & (allres.status == "ok")]
    meta = json.loads(RUN_INFO.read_text(encoding="utf-8"))
    pcs = pd.read_csv(PCA_CSV)
    chart_pca(pcs, meta, FIG_PCA)
    chart_metrics(res, ref, FIG_METRICS)
    chart_time(res, FIG_TIME)
    mid = load_mid_results()
    chart_mid(mid, res, ref, FIG_MID)
    roll = rinfo = None
    if ROLLING_CSV.exists() and ROLLING_INFO.exists():  # extra comparison from --rolling
        roll = pd.read_csv(ROLLING_CSV, keep_default_na=False, na_values=[""])
        roll = roll[roll.status == "ok"]
        rinfo = json.loads(ROLLING_INFO.read_text(encoding="utf-8"))
    build_deck(res, ref, meta, mid, deck, roll, rinfo)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", action="store_true", help="rebuild charts and slides from the saved results only")
    ap.add_argument("--no-report", action="store_true", help="train and save results, skip charts and slides")
    ap.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS),
                    help="run only these models and replace their rows in the existing CSV")
    ap.add_argument("--deck", type=Path, default=DECK, help=f"where to save the slides (default {DECK.name})")
    ap.add_argument("--rolling", action="store_true",
                    help="extra comparison: the models on full + rolling-window features; writes "
                         f"{ROLLING_CSV.name} and {ROLLING_INFO.name} only (main results untouched)")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.rolling and not args.report:
        rolling_run(args.models)
    elif not args.report:
        t0 = time.perf_counter()
        rows: list[dict] = []
        fsets = list(FEATURE_SETS)
        out = spark_stage(rows, args.models, fsets)
        info = out["info"]
        torch_stage(out["arrays"], rows, args.models, fsets)
        res = pd.DataFrame(rows)
        num = res.select_dtypes("number").columns
        res[num] = res[num].round(4)
        if set(args.models) != set(MODELS) and RESULTS_CSV.exists():  # partial run: merge by (model, feature set)
            old = pd.read_csv(RESULTS_CSV, keep_default_na=False, na_values=[""])
            key = lambda d: d["model"] + "/" + d["feature_set"].astype(str)  # noqa: E731
            res = pd.concat([old[~key(old).isin(set(key(res)))], res], ignore_index=True)
        order = {m: i for i, m in enumerate(["majority_class", "shipping_mode_rule", *MODELS])}
        fs_order = {"n/a": 0, **{f: i + 1 for i, f in enumerate(FEATURE_SETS)}}
        res = res.sort_values(["feature_set", "model"], kind="stable",
                              key=lambda c: c.map(order) if c.name == "model" else c.map(fs_order))
        res.to_csv(RESULTS_CSV, index=False)
        # Explained-variance curves (one row per k) so --report can redraw the PCA chart.
        cum, cum_b = info.pop("cum_variance"), info.pop("cum_variance_block")
        for key in [k for k in info if k.startswith("rolling_")]:  # recorded by --rolling only
            info.pop(key)
        pcs = pd.DataFrame({"k": np.arange(1, len(cum) + 1), "global_cumulative": cum.round(6)})
        pcs["block_cumulative"] = pd.Series(cum_b.round(6))  # shorter curve: NaN past the block size
        pcs.to_csv(PCA_CSV, index=False)
        info.update(run_environment(), seed=SEED, test_fraction=TEST_FRACTION,
                    val_fraction_of_train=VAL_FRACTION_OF_TRAIN, pca_variance_target=PCA_VARIANCE,
                    categorical=CATEGORICAL, numeric=NUMERIC, leaky_dropped=LEAKY_DROPPED,
                    spark_params=SPARK_PARAMS, torch_cfg=TORCH_CFG, models_run=args.models,
                    total_seconds=round(time.perf_counter() - t0, 1),
                    finished=time.strftime("%Y-%m-%d %H:%M:%S"))
        if set(args.models) != set(MODELS) and RUN_INFO.exists():  # partial run: keep the full-run record
            prev = json.loads(RUN_INFO.read_text(encoding="utf-8"))
            rerun = {k: info[k] for k in ("models_run", "total_seconds", "finished")}
            info.update({k: prev[k] for k in ("models_run", "total_seconds", "finished") if k in prev},
                        reruns=prev.get("reruns", []) + [rerun])
        RUN_INFO.write_text(json.dumps(info, indent=2, default=float), encoding="utf-8")
        log(f"Saved {RESULTS_CSV.relative_to(ROOT)} ({len(res)} rows); total {time.perf_counter() - t0:.0f} s")
    if not args.no_report:
        report(args.deck)


def rolling_run(selected: list[str]) -> None:
    """--rolling: the models on full + rolling-window features. Saved beside the main results, never over them."""
    t0 = time.perf_counter()
    rows: list[dict] = []
    out = spark_stage(rows, selected, [ROLLING_SET])
    info = out["info"]
    torch_stage(out["arrays"], rows, selected, [ROLLING_SET])
    res = pd.DataFrame([r for r in rows if r["family"] != "reference"])  # reference rows are in final_results.csv
    num = res.select_dtypes("number").columns
    res[num] = res[num].round(4)
    partial = set(selected) != set(MODELS)
    if partial and ROLLING_CSV.exists():  # partial run: replace only the models that ran
        old = pd.read_csv(ROLLING_CSV, keep_default_na=False, na_values=[""])
        res = pd.concat([old[~old["model"].isin(set(res["model"]))], res], ignore_index=True)
    order = {m: i for i, m in enumerate(MODELS)}
    res = res.sort_values("model", key=lambda c: c.map(order), kind="stable")
    res.to_csv(ROLLING_CSV, index=False)
    # Like-for-like check: same rows, same split and the same full vector as the run in final_results.csv.
    main_info = json.loads(RUN_INFO.read_text(encoding="utf-8")) if RUN_INFO.exists() else {}
    same = {k: info[k] == main_info.get(k)
            for k in ("n_rows", "train_rows", "val_rows", "test_rows", "late_rate", "n_full_features")}
    if not all(same.values()):
        log(f"WARNING: split or feature vector differs from {RUN_INFO.name}: {same}")
    rinfo = {k: info[k] for k in ("n_rows", "train_rows", "val_rows", "test_rows", "late_rate", "n_full_features",
                                  "rolling_columns", "rolling_n_features", "rolling_windows", "rolling_train_stats")}
    rinfo.update(run_environment(), same_split_as_main_run=same, seed=SEED, spark_params=SPARK_PARAMS,
                 torch_cfg=TORCH_CFG, models_run=selected, total_seconds=round(time.perf_counter() - t0, 1),
                 finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    if partial and ROLLING_INFO.exists():  # partial run: keep the full-run record
        prev = json.loads(ROLLING_INFO.read_text(encoding="utf-8"))
        rerun = {k: rinfo[k] for k in ("models_run", "total_seconds", "finished")}
        rinfo.update({k: prev[k] for k in ("models_run", "total_seconds", "finished") if k in prev},
                     reruns=prev.get("reruns", []) + [rerun])
    ROLLING_INFO.write_text(json.dumps(rinfo, indent=2, default=float), encoding="utf-8")
    log(f"Saved {ROLLING_CSV.relative_to(ROOT)} ({len(res)} rows); total {time.perf_counter() - t0:.0f} s")


def run_environment() -> dict:
    import platform
    versions = {"python": platform.python_version(), "os": platform.platform(), "cpu_count": os.cpu_count()}
    for mod in ("pyspark", "torch", "numpy", "pandas"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001 - informational only
            versions[mod] = "not installed"
    versions["synapseml"] = "com.microsoft.azure:synapseml_2.13:1.1.3-spark4.1 (configs/config.yaml)"
    return {"environment": versions}


if __name__ == "__main__":
    main()
