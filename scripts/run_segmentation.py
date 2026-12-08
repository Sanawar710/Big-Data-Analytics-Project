"""Entry point (Member 3): customer segmentation (KMeans / BisectingKMeans / GMM + PCA)

Usage:  python scripts/run_segmentation.py [--config configs/config.yaml] [--task-config configs/clustering.yaml]
Outputs: results/clustering/ and results/figures/
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import load_config, load_task_config  # noqa: E402
from src.models.clustering.train import run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--task-config", default=None, help="default: configs/clustering.yaml")
    args = ap.parse_args()

    result = run(load_config(args.config), load_task_config("clustering", args.task_config))
    print(result.to_string(index=False) if hasattr(result, "to_string") else result)


if __name__ == "__main__":
    main()
