"""Hyper-parameter tuning on a FIXED validation set.

This is what Spark's TrainValidationSplit does, except that TrainValidationSplit
draws its validation rows at random. With time-ordered data the validation set must
be a later period, so we loop over the (small) grid ourselves: fit on train,
score on validation, keep the best. The caller then refits the best setting on
train+validation and scores the untouched test set exactly once.
"""
from __future__ import annotations

import itertools
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from pyspark.ml import Estimator
from pyspark.sql import DataFrame

from src.common.logging_utils import get_logger

log = get_logger(__name__)


def expand_grid(grid: dict[str, list] | None) -> list[dict[str, Any]]:
    """{'a': [1, 2], 'b': [3]} -> [{'a': 1, 'b': 3}, {'a': 2, 'b': 3}]; empty grid -> [{}]."""
    if not grid:
        return [{}]
    keys = list(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]


@dataclass
class TuningResult:
    best_params: dict[str, Any]
    best_score: float
    log_rows: list[dict[str, Any]] = field(default_factory=list)
    seconds: float = 0.0


def tune_on_validation(
    make_estimator: Callable[[dict[str, Any]], Estimator],
    grid: dict[str, list] | None,
    train: DataFrame,
    val: DataFrame,
    score_fn: Callable[[DataFrame], float],
    higher_is_better: bool = True,
    name: str = "",
) -> TuningResult:
    t_start = time.perf_counter()
    best_params: dict[str, Any] | None = None
    best_score: float | None = None
    rows = []
    for params in expand_grid(grid):
        t0 = time.perf_counter()
        model = make_estimator(params).fit(train)
        fit_s = time.perf_counter() - t0
        score = score_fn(model.transform(val))
        log.info("[tune %s] %s -> val score %.4f (fit %.1fs)", name, params, score, fit_s)
        rows.append({"model": name, "params": json.dumps(params), "val_score": score, "fit_seconds": round(fit_s, 2)})
        if best_score is None or (score > best_score if higher_is_better else score < best_score):
            best_params, best_score = params, score
    return TuningResult(best_params or {}, float(best_score), rows, time.perf_counter() - t_start)
