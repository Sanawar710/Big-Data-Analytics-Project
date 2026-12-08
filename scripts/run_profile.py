"""Entry point: profile the raw DataCo CSVs and write results/profile/*.

Usage:  python scripts/run_profile.py [--config configs/config.yaml]
"""
import argparse
import sys
from pathlib import Path

# Make `import src...` work when the script is run directly from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import load_config  # noqa: E402
from src.common.spark_session import get_spark  # noqa: E402
from src.ingestion.profiling import run_profile  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    spark = get_spark(cfg, app_suffix="profile")
    try:
        run_profile(spark, cfg)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
