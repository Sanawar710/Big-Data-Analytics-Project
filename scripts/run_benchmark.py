"""Entry point (Member 4): scalability benchmark on SYNTHETIC replicated data.

Usage:  python scripts/run_benchmark.py [--config ...] [--task-config configs/benchmark.yaml]
Requires scripts/run_ingestion.py to have run first. Synthetic data is deleted afterwards
(cleanup_synthetic in configs/benchmark.yaml).
Outputs: results/benchmarks/, results/figures/benchmark_*.png
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.benchmarks.scalability import run  # noqa: E402
from src.common.config import load_config, load_task_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--task-config", default=None, help="default: configs/benchmark.yaml")
    args = ap.parse_args()

    df = run(load_config(args.config), load_task_config("benchmark", args.task_config),
             load_task_config("classification"))
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
