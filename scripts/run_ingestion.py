"""Entry point: raw CSV -> cleaned, partitioned Parquet (fact + product dimension).

Usage:  python scripts/run_ingestion.py [--config configs/config.yaml]
Needs (Windows): winutils.exe + hadoop.dll, see configs/config.yaml -> spark.hadoop_home.
"""
import argparse
import sys
from pathlib import Path

# Make `import src...` work when the script is run directly from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import load_config  # noqa: E402
from src.common.spark_session import get_spark  # noqa: E402
from src.ingestion.clean import ingest  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    spark = get_spark(cfg, app_suffix="ingestion")
    try:
        ingest(spark, cfg)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
