"""Configuration loader.

Shared settings (paths, Spark, seed, split dates) live in configs/config.yaml.
Each subproblem has its own file (configs/<task>.yaml) so team members can tune
their module without touching anyone else's settings.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# src/common/config.py -> repo root is two levels above src/
REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
DEFAULT_CONFIG_PATH = CONFIG_DIR / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the shared YAML config and turn every entry under `paths:` into an absolute path string."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    cfg["paths"] = {k: str((REPO_ROOT / v).resolve()) for k, v in cfg.get("paths", {}).items()}
    cfg["_config_path"] = str(cfg_path.resolve())
    return cfg


def load_task_config(task: str, path: str | Path | None = None) -> dict[str, Any]:
    """Load configs/<task>.yaml (e.g. task='classification')."""
    cfg_path = Path(path) if path else CONFIG_DIR / f"{task}.yaml"
    with open(cfg_path, "r", encoding="utf-8") as fh:
        task_cfg = yaml.safe_load(fh) or {}
    task_cfg["_config_path"] = str(cfg_path.resolve())
    return task_cfg
