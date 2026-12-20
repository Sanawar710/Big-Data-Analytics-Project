# Big-Data-Analytics-Project

PySpark analytics on the DataCo Smart Supply Chain dataset (GIKI Big Data Analytics, team of 4).
Primary task: late-delivery risk prediction from order-time information, plus fraud detection,
customer segmentation / market basket, and demand forecasting. See
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/DATA_PROFILE.md](docs/DATA_PROFILE.md).

## Setup

Requirements: Python 3.13 (3.10+ should work), Java 17 on PATH, internet on the first LightGBM /
IsolationForest run (Spark downloads the SynapseML jar and its dependencies into `~/.ivy2*`).
The final-update pipeline also uses PyTorch (CPU build is enough) and python-pptx, both in
`requirements.txt`.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt     # Windows (Linux/macOS: .venv/bin/python)
```

**Windows only: Hadoop binaries (needed to write Parquet).** Put `winutils.exe` and `hadoop.dll`
built for Hadoop 3.4.x into `C:\hadoop\bin`. Then either set `HADOOP_HOME=C:\hadoop` or keep
`spark.hadoop_home: "C:/hadoop"` in `configs/config.yaml`. Without them, reading and the unit tests
work, but `run_ingestion.py` stops with an explanatory error.

**Data:** download Kaggle `shashwatwork/dataco-smart-supply-chain-for-big-data-analysis` and extract
the three CSVs into `data/raw/` (git-ignored, never modified).

## Run (from the repository root, in this order)

| # | Stage | Command | Owner |
|---|---|---|---|
| 0 | Unit tests (no data needed) | `.venv/Scripts/python -m pytest -q` | all |
| 1 | Profile raw data | `.venv/Scripts/python scripts/run_profile.py` | all |
| 2 | Ingestion → Parquet | `.venv/Scripts/python scripts/run_ingestion.py` | Member 4 |
| 3 | Late-delivery baselines (LR, RF, GBT, LightGBM) | `.venv/Scripts/python scripts/run_baselines.py` | Member 1 |
| 4 | Suspected-fraud detection | `.venv/Scripts/python scripts/run_fraud.py` | Member 2 |
| 5 | Customer segmentation | `.venv/Scripts/python scripts/run_segmentation.py` | Member 3 |
| 6 | Market basket (FPGrowth) | `.venv/Scripts/python scripts/run_basket.py` | Member 3 |
| 7 | Demand forecasting | `.venv/Scripts/python scripts/run_forecasting.py` | Member 4 |
| 8 | Scalability benchmark (synthetic data) | `.venv/Scripts/python scripts/run_benchmark.py` | Member 4 |

Steps 3–8 need step 2. Useful options:
- `run_baselines.py --models logistic_regression random_forest gbt` runs without SynapseML.
- `--skip-random-split` / `--skip-diagnostics` give a faster first run.
- Every script accepts `--config` / `--task-config` to point at another YAML.

Outputs: `results/<module>/` (CSV / JSON / `summary.md`) and `results/figures/*.png`.

## Final update: nine baselines × three feature sets (late-delivery risk)

`scripts/final_pipeline.py` is the final-update experiment. It needs only the raw CSV (step 2 is
not required), Spark with SynapseML (as for step 3), and PyTorch + python-pptx from `requirements.txt`.

| Command | What it does | Time (4-core laptop) |
|---|---|---|
| `.venv/Scripts/python scripts/final_pipeline.py` | full run: 4 PySpark + 5 PyTorch models on full / global-PCA / block-PCA features, then charts and slides | about 3 h |
| `.venv/Scripts/python scripts/final_pipeline.py --report` | charts and slides only, from the saved results | seconds |
| `.venv/Scripts/python scripts/final_pipeline.py --models gbt lstm` | re-run some models, merge their rows into the CSV | varies |
| `... --deck C:/Users/<you>/Downloads/Project_Final_Update.pptx` | save the slides somewhere else (default `BDA_Final_Update.pptx` in the repo root) | |
| `... --no-report` | train and save results only | |

Outputs in `results/final/`: `final_results.csv` (test and validation metrics, one row per model and
feature set), `run_info.json` (split sizes, PCA sizes, all settings, library versions),
`pca_variance.csv`, and four charts. Logs (git-ignored): `logs/final_pipeline.log` (full run),
`logs/final_pipeline_spark_rerun.log` (idle-machine re-run of the four Spark models; gives the
reported Spark times) and `logs/final_pipeline_deep_rerun.log` (the five networks re-trained with the
learning-rate schedule and overfitting stop; gives the reported network rows).
Method, settings and results are documented in [docs/FINAL_UPDATE.md](docs/FINAL_UPDATE.md).

Headline (test set, full features): LightGBM on Spark ranks first, ROC-AUC 0.7710, against 0.7248
for the shipping-mode rule. Global PCA lowered all nine models. Block PCA, the adaptation, kept 8 of 9
within 0.006 with 18% fewer features; the exception is the LSTM. The networks use a
`ReduceLROnPlateau` schedule and stop early once the validation loss stops improving (overfitting);
adding these changed their scores by less than 0.003 ROC-AUC (FINAL_UPDATE.md section 7.5).
