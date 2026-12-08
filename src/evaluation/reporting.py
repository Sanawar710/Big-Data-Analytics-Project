"""Writing result tables (CSV/JSON) in a slide-ready layout under results/."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


def task_results_dir(cfg: dict[str, Any], task: str) -> Path:
    p = Path(cfg["paths"]["results_dir"]) / task
    p.mkdir(parents=True, exist_ok=True)
    return p


def figures_dir(cfg: dict[str, Any]) -> Path:
    p = Path(cfg["paths"]["figures_dir"])
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(obj: Any, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=str, ensure_ascii=False)


def save_csv(rows: Iterable[dict] | pd.DataFrame, path: str | Path) -> pd.DataFrame:
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def markdown_table(df: pd.DataFrame, float_fmt: str = "{:.4f}") -> str:
    """Minimal GitHub-markdown table (avoids an extra dependency such as tabulate)."""
    def fmt(v: Any) -> str:
        if isinstance(v, float):
            return "" if pd.isna(v) else float_fmt.format(v)
        return str(v)
    header = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *body])


def run_metadata(environment: dict[str, str], cfg: dict[str, Any], task_cfg: dict[str, Any] | None = None,
                 **extra: Any) -> dict[str, Any]:
    """Stored next to every results table so a number can always be traced to its setup."""
    meta = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "environment": environment,
        "seed": cfg["project"]["seed"],
        "shared_config": cfg.get("_config_path"),
        "splits": cfg.get("splits"),
    }
    if task_cfg is not None:
        meta["task_config"] = {k: v for k, v in task_cfg.items() if not k.startswith("_")}
    meta.update(extra)
    return meta
