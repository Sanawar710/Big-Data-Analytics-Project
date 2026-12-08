# Big-Data-Analytics-Project

PySpark analytics on the DataCo Smart Supply Chain dataset (GIKI Big Data Analytics, team of 4).
Primary task: late-delivery risk prediction from order-time information, plus fraud detection,
customer segmentation / market basket, and demand forecasting. See
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/DATA_PROFILE.md](docs/DATA_PROFILE.md).

## Setup

Requirements: Python 3.13 (3.10+ should work), Java 17 on PATH, internet on the first LightGBM /
IsolationForest run (Spark downloads the SynapseML jar and its dependencies into `~/.ivy2*`).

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
