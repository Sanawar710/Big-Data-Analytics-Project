"""Entry point (Member 1): late-delivery classification with LR, RF, GBT, LightGBM.

Usage:
  python scripts/run_baselines.py                                  # all four models + random split + diagnostics
  python scripts/run_baselines.py --models logistic_regression gbt # subset (no SynapseML jar needed)
  python scripts/run_baselines.py --skip-random-split --skip-diagnostics
Outputs: results/classification/, results/figures/classification_*.png
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import load_config, load_task_config  # noqa: E402
from src.models.classification.train import run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--task-config", default=None, help="default: configs/classification.yaml")
    ap.add_argument("--models", nargs="+", default=None,
                    help="subset of: logistic_regression random_forest gbt lightgbm")
    ap.add_argument("--skip-random-split", action="store_true")
    ap.add_argument("--skip-diagnostics", action="store_true", help="skip the leaky run and the profit ablation")
    args = ap.parse_args()

    metrics = run(load_config(args.config), load_task_config("classification", args.task_config),
                  models=args.models, skip_random=args.skip_random_split, skip_diagnostics=args.skip_diagnostics)
    cols = ["split", "model", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
    print(metrics[cols].to_string(index=False))


if __name__ == "__main__":
    main()
