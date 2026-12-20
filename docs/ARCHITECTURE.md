# Architecture

> **Status (2026-12-19):** every module has been executed; results are in `results/<module>/`
> (exception: the optional IsolationForest scorer of the fraud module left no result row).
> The final update (nine baselines × three feature sets, PCA and its adaptation) is
> `scripts/final_pipeline.py`, documented in [FINAL_UPDATE.md](FINAL_UPDATE.md). The sections
> below describe the mid-term design and are unchanged.

## 1. Goal

**Primary problem:** predict, at order-placement time, whether an order item will be delivered late
(`Late_delivery_risk`, binary) on the DataCo Smart Supply Chain dataset, using PySpark end to end.
Three further subproblems give each of the 4 team members a distinct, independently runnable module (§8).

Research arc: Problem → Literature → Baselines → Method → Experiments → Results. The mid-semester milestone
covers the PySpark baselines (LR, RF, GBT, LightGBM). The final update adds the deep-learning baselines (LSTM,
CNN, three transformer variants) and PCA in `scripts/final_pipeline.py` (see FINAL_UPDATE.md).

## 2. Data flow

```mermaid
flowchart LR
    A[data/raw/DataCoSupplyChainDataset.csv<br/>windows-1252 · 180,519 rows · 53 cols] -->|read ONCE<br/>explicit schema · FAILFAST| B[src/ingestion/clean.py<br/>rename · trim · parse NTZ timestamps<br/>drop PII / constant / duplicate cols]
    B -->|repartition + partitionBy<br/>order_year, order_month| C[(data/processed/order_items<br/>Parquet fact table)]
    B --> D[(data/processed/dim_product<br/>118 rows)]
    C --> E[src/features/*<br/>Spark SQL · window functions]
    D -->|broadcast join| E
    E --> S[src/common/splits.py<br/>time split · order-grouped stratified split]
    L[src/common/leakage.py<br/>assert_no_leakage] -. checked before every fit .-> M
    S --> M[src/models/*<br/>classification · anomaly · clustering<br/>association · forecasting]
    M --> V[src/evaluation<br/>metrics · tables · plots]
    V --> R[(results/&lt;module&gt;/ CSV · JSON · summary.md<br/>results/figures/*.png)]
    C -->|x10, x50 replication<br/>SYNTHETIC| BM[src/benchmarks/scalability.py] --> R
```

## 3. Repository structure

```
configs/
  config.yaml            shared: paths, Spark, seed, split dates, regime-break date
  classification.yaml    Member 1: features, grids, diagnostics switches
  anomaly.yaml           Member 2: populations, strategies, unsupervised scorers
  clustering.yaml        Member 3: RFM features, algorithms, k range
  association.yaml       Member 3: FPGrowth levels and thresholds
  forecasting.yaml       Member 4: series definition, lags, test start, grids
  benchmark.yaml         Member 4: scales, cores, shuffle partitions
data/raw/                Kaggle CSVs (git-ignored, never modified)
data/processed/          Parquet written by ingestion (git-ignored)
docs/                    ARCHITECTURE.md, DATA_PROFILE.md
src/common/              config.py · spark_session.py · io.py · logging_utils.py · splits.py · leakage.py
src/ingestion/           profiling.py (Phase 1) · clean.py (raw CSV -> Parquet)
src/features/            preprocessing.py (shared MLlib stages) · base.py · late_delivery.py · fraud.py
                         customer_rfm.py · demand.py
src/models/tuning.py     validation-set grid search shared by all supervised modules
src/models/classification/  estimators.py · baselines.py · train.py
src/models/anomaly/         unsupervised.py · train.py
src/models/clustering/      train.py
src/models/association/     train.py
src/models/forecasting/     train.py
src/models/deep/            README.md: where the deep baselines live (scripts/final_pipeline.py) and their settings
src/evaluation/          metrics.py · reporting.py · plots.py
src/benchmarks/          scalability.py
scripts/                 run_profile · run_ingestion · run_baselines · run_fraud · run_segmentation
                         run_basket · run_forecasting · run_benchmark   (thin argparse wrappers)
tests/                   splits · leakage guard · feature pipeline · metrics · ingestion cleaning
results/                 profile/ ingestion/ classification/ anomaly/ clustering/ association/
                         forecasting/ benchmarks/ figures/
```

## 4. Module responsibilities

| Module | Responsibility |
|---|---|
| `common/spark_session.py` | The only `SparkSession` builder. Reads the `spark:` config, wires `HADOOP_HOME` on Windows, adds the SynapseML jar on request, logs versions. |
| `common/config.py` | `load_config()` (shared YAML, absolute paths) and `load_task_config(task)`. |
| `common/io.py` | Raw CSV readers (encoding, explicit schema, FAILFAST). Parquet writer that turns the Windows/Hadoop failure into an actionable message. |
| `common/splits.py` | `time_split` on `order_date`. `random_split_by_group`: stratified by label, whole orders kept together, deterministic (seeded `xxhash64`, not `rand()`). |
| `common/leakage.py` | Forbidden columns per task (target-derived, post-placement, profit, IDs). `assert_no_leakage` also catches derived names (`delivery_status_idx`). Explicit `allow=` only for labelled diagnostics. |
| `ingestion/clean.py` | `clean_raw` (pure, unit-tested) + `ingest` (I/O). Writes the fact table partitioned by year/month and the product dimension. Validates row count, timestamp parsing and dimension uniqueness. Writes `results/ingestion/ingestion_report.json`. |
| `features/preprocessing.py` | `FeatureSpec`. `build_preprocessing_stages` (`onehot` + scaler for LR/GLR/KMeans; `index` for trees/LightGBM). `PreparedSplits` fits preprocessing on train only. Also `max_bins_for` and `slot_names` (feature names for importances). |
| `features/*.py` | One builder per subproblem; see §7. |
| `models/tuning.py` | Grid search on a fixed (later-period) validation set. |
| `evaluation/metrics.py` | Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, confusion matrix. Curve points and F1-optimal threshold. RMSE, MAE, R², sMAPE, MAPE. Silhouette. All aggregated in Spark. |
| `evaluation/reporting.py`, `plots.py` | CSV/JSON/markdown tables and PNG figures for the slides. |
| `benchmarks/scalability.py` | Synthetic replication and the timing grid (§9). |

## 5. Spark configuration

Single source: `configs/config.yaml → spark:`. Detected in Phase 1: Python 3.13.14, Java 17.0.12, Spark 4.1.4,
Scala 2.13.17, Hadoop client 3.4.2. Laptop: i5-1135G7 (4 cores / 8 threads), 15.7 GB RAM, about 10 GB free disk.

| Setting | Value | Why |
|---|---|---|
| PySpark | **4.1.4** (pinned in `requirements.txt`) | Newest Spark with a SynapseML build (`1.1.3-spark4.1`, Scala 2.13). PySpark 4.2/4.3 has none. |
| `master` | `local[*]` | Laptop. The benchmark overrides it with `local[1|2|4|8]`. |
| `spark.driver.memory` | 6g | In local mode the driver is the executor. Leaves room for the OS and Python workers. |
| `spark.sql.shuffle.partitions` | 16 | The default of 200 makes hundreds of tiny tasks for 180k rows. 16 ≈ 2× threads. Swept in the benchmark. |
| `spark.sql.adaptive.enabled` | true | AQE coalesces small shuffle partitions at runtime. |
| `spark.sql.legacy.javaCharsets` | true | Spark 4 otherwise rejects `windows-1252` for CSV (verified error). |
| `spark.sql.timestampType` | TIMESTAMP_NTZ | Source timestamps have no zone. The LTZ default shifted them +5h on `collect()` (verified). |
| `spark.sql.session.timeZone` | UTC | Deterministic date functions. |
| Arrow `toPandas` | on | Only used for small result tables. |
| ANSI mode | left on (Spark 4 default) | Bad casts fail loudly. Code uses `try_to_timestamp` / `try_divide` where NULLs are expected. |
| `spark.hadoop_home` | `C:/hadoop` | Windows needs `winutils.exe` + `hadoop.dll` to **write** files (verified failure without them). Applied before the JVM starts. |
| SynapseML | `com.microsoft.azure:synapseml_2.13:1.1.3-spark4.1` from `https://mmlspark.blob.core.windows.net/maven` | Loaded only when LightGBM / IsolationForest is requested. The Python package `synapse.ml` is bundled in the jar. |

Big-data techniques used, and where:

| Technique | Where |
|---|---|
| Partitioned Parquet + partition pruning on date filters | `ingestion/clean.py`, `common/splits.py` |
| Broadcast joins | product dimension (`features/base.py`), split-assignment table (`common/splits.py`), group rates (`baselines.py`), replication factor (`benchmarks`) |
| Window functions | basket aggregates per order (`late_delivery.py`), customer history (`fraud.py`), lags / rolling stats (`demand.py`), stratified ranking (`splits.py`) |
| Caching | reused feature frames and prepared splits, unpersisted when done |
| ML Pipelines | `StringIndexer` → `OneHotEncoder` → `VectorAssembler` → `StandardScaler`, fitted on train only |
| Higher-order SQL functions instead of Python UDFs | KMeans distance scoring (`anomaly/unsupervised.py`) |

## 6. Experiment settings

### Late delivery (primary)

- **Time split (primary)** on `order_date` (`configs/config.yaml → splits`). Profiled sizes:

  | Split | Dates | Rows |
  |---|---|---|
  | Train | 2015-01-01 → 2016-12-31 | 125,200 |
  | Validation | 2017-01-01 → 2017-06-30 | 30,950 |
  | Test | 2017-07-01 → 2018-01-31 | 24,369 |

  Late rates are 0.550 / 0.541 / 0.551. Each order has one date, so orders never straddle splits.
  Caveat: the test window contains only Europe and Pacific Asia (market rotation) and the post-2017-10 regime.
- **Random split (secondary):** 70/15/15, stratified by label, grouped by `order_id`. It reuses the time-split best parameters.
- **Tuning:** each grid is scored on the validation months (ROC-AUC). The best setting is refit on
  train+validation and the test set is scored once. Seed 42 everywhere.
- **Grids (`configs/classification.yaml`):**
  - LR: `regParam {0, 0.01, 0.1} × elasticNetParam {0, 0.5}`
  - RF: `numTrees {50, 150} × maxDepth {5, 10}`
  - GBT: `maxIter {50, 100} × maxDepth {3, 5}`
  - LightGBM: `numLeaves {15, 31} × learningRate {0.05, 0.1}`, 200 iterations
  - RF/GBT `maxBins` is set from the data (≥ largest category count).
- **Metrics:** Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, confusion matrix, training and tuning time.
  Feature importance for RF/GBT/LightGBM, and |coefficient| for LR.
- **Reference rows:** majority class, and the shipping-mode majority rule (0.6953 accuracy on the full data in Phase 1).
- **Diagnostics (labelled, excluded from the comparison):**
  - LEAKY GBT: adds `real_shipping_days`, `delivery_status`, `order_status`.
  - Profit ablation: adds `order_item_profit_ratio`, `order_profit`.

### Other subproblems

| Subproblem | Unit | Split | Selection / threshold | Metrics |
|---|---|---|---|---|
| Fraud | order | order-level stratified 70/15/15 (time split would leave ~300 positives in test) | grid on val PR-AUC; F1-optimal threshold on val | PR-AUC (vs prevalence), ROC-AUC, P/R/F1 at threshold |
| Segmentation | customer | none (unsupervised) | k by silhouette (k ≥ 3) or `final_k` | silhouette, WSSSE, GMM log-likelihood |
| Market basket | order basket (pre-break) | none | `min_support`, `min_confidence` | support, confidence, lift, rule counts |
| Forecasting | department × week (pre-break) | train < 2017-04-01 ≤ test < 2017-10-01; val = last 13 train weeks | grid on val RMSE | RMSE, MAE, R², sMAPE, MAPE vs naive baselines |

## 7. Algorithm selection

### 7.1 Required PySpark baselines (late delivery)

| Model | Class | Encoding |
|---|---|---|
| Logistic Regression | `pyspark.ml.classification.LogisticRegression` | one-hot + standardised |
| Random Forest | `RandomForestClassifier` | indexed categoricals (nominal metadata) |
| Gradient-Boosted Trees | `GBTClassifier` | indexed categoricals |
| LightGBM | `synapse.ml.lightgbm.LightGBMClassifier` | indexed, `categoricalSlotIndexes` passed explicitly |

**Expectation stated up front:** the only strong order-time signal is shipping mode (DATA_PROFILE §6).
Models should land near the 0.695 shipping-mode rule. The leaky run shows why near-perfect published numbers are misleading.
**LightGBM fallback:** if SynapseML truly cannot run, the plan is native `lightgbm` on a Spark-collected sample,
flagged as a deviation. That code is not written yet; it waits for the first run's outcome.

### 7.2 Additional candidates (assessed against the profile)

| Candidate | Verdict | Implementation / reasoning |
|---|---|---|
| Suspected-fraud detection | **Accept, with caveat** | `models/anomaly/`. Two populations (`all_orders`, `transfer_only`). LR/RF/GBT with class weights and with undersampling. Reference scorers: prior-constant and payment-type rule. Unsupervised: KMeans distance and SynapseML IsolationForest (skipped with a logged reason if unavailable). Caveat: fraud occurs only for TRANSFER and is flat across all other features checked. |
| Customer segmentation | **Accept** | `models/clustering/`. RFM + behaviour + department-share features, log-transformed and standardised. KMeans / BisectingKMeans / GMM for k = 2…10. Elbow + silhouette, segment profiles, PCA view. |
| Market basket (FPGrowth) | **Accept as a small component** | `models/association/`, product and category level, pre-break baskets. Phase 1 already found max lift 0.96 among frequent category pairs, so rule counts with lift > 1 are reported explicitly. |
| Demand forecasting | **Accept, with caveat** | `models/forecasting/`. Department × week, lags 1–4 & 52, rolling mean/std (4, 12). GBT / RF / GLR vs naive, seasonal-naive and rolling-mean baselines. Caveat: series are near white noise (CV 5.7%). |
| ALS recommendation | **Reject** | Top-10 products = 77% of customer–product pairs. 43% of customers buy once. Repeat-purchase share (23%) ≈ popularity. 99% of post-break customers are new. |
| PrefixSpan | **Reject** | Median 3 orders per customer and no repeat or complementarity structure. |
| Profit regression | **Reject** | Profit = order total × profit ratio (to rounding); either an identity or redundant. |
| Shipping-days regression | **Reject** | Same mechanism as late delivery; it would duplicate Member 1. |
| Access-log click-stream | **Optional extension** | Product/date join only; window overlaps the regime break. |

### 7.3 Deep-learning baselines

Implemented for the final update on the late-delivery task (all five on the same rows as the PySpark models):
see `src/models/deep/README.md` and FINAL_UPDATE.md. Scope decision: they were applied to the primary task
only; the forecasting module keeps its mid-term models.

## 8. Team split

| Member | Subproblem | Code owned | Config | Results |
|---|---|---|---|---|
| 1 | Late-delivery classification (LR, RF, GBT, LightGBM), leakage diagnostics | `features/late_delivery.py`, `models/classification/` | `classification.yaml` | `results/classification/` |
| 2 | Suspected-fraud detection | `features/fraud.py`, `models/anomaly/` | `anomaly.yaml` | `results/anomaly/` |
| 3 | Segmentation + market basket | `features/customer_rfm.py`, `models/clustering/`, `models/association/` | `clustering.yaml`, `association.yaml` | `results/clustering/`, `results/association/` |
| 4 | Demand forecasting + data engineering (ingestion, Parquet, benchmark) | `ingestion/clean.py`, `features/demand.py`, `models/forecasting/`, `benchmarks/` | `forecasting.yaml`, `benchmark.yaml` | `results/forecasting/`, `results/benchmarks/` |

Shared, reviewed by all: `src/common/`, `src/features/preprocessing.py`, `src/features/base.py`, `src/models/tuning.py`,
`src/evaluation/`, `configs/config.yaml`, `tests/`.

## 9. Scalability approach

1. Ingestion writes the fact table partitioned by `order_year/order_month`. Date filters read only the matching
   directories, and the 118-row product dimension is broadcast.
2. `benchmarks/scalability.py` replicates the fact table with one cross join against `broadcast(range(N))`.
   Copy k offsets order/item/customer IDs by k × max(id), applies one ±1% multiplier per row to all monetary
   columns (so derived identities still hold), and sets `is_synthetic`. Output goes to `data/processed/synthetic/xN`,
   after checking free disk space first. The data is deleted afterwards.
3. Grid (`configs/benchmark.yaml`):
   - data scaling: 1×, 10×, 50× at `local[*]`
   - core scaling: `local[1, 2, 4, 8]` at 10×
   - shuffle partitions: 8, 16, 64, 200 at 10×
   - Each run, in a fresh SparkSession, times read + features (forced `count()`), one-hot prep + LR fit, and index prep + GBT fit.
4. Outputs: `results/benchmarks/scaling_results.csv`, `synthetic_datasets.csv`, plus figures
   (`benchmark_data_scaling.png`, `benchmark_core_speedup.png`, `benchmark_core_runtime.png`,
   `benchmark_shuffle_partitions.png`). AUCs measured on synthetic data are labelled `_SYNTHETIC` and are never results.

## 10. Known limitations and risks

- **Small and synthetic data.** Model ceilings are low and stated up front (DATA_PROFILE §6).
- **Regime break 2017-10-01.** It is in the late-delivery test window and excluded from forecasting and baskets.
- **Not yet executed.** Ingestion, all models and the benchmark were written without running (no Hadoop binaries on
  the development machine). Unit tests cover the splits, the guard, preprocessing, metrics and cleaning logic, but
  first-run bugs are expected and will be fixed from the reported errors.
- **SynapseML on Windows** (LightGBM native library, network ports used by LightGBM workers) is the main technical
  risk. `lightgbm_extra_params` in `classification.yaml` exists for debugging (e.g. `dataTransferMode: bulk`).
  `run_baselines.py --models logistic_regression random_forest gbt` works without it.
- **Spark 4 ANSI mode** turns silent NULLs into errors. Functions that may hit bad values use `try_*` variants.
- **Disk:** about 10 GB free on the development laptop. The benchmark checks free space before writing.
