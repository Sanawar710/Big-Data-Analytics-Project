"""Leakage guard.

Every training entry point calls `assert_no_leakage(feature_cols, task)` before
fitting. It fails if any feature is (or is derived from) a column that is only
known after the order is placed, encodes the target, or is a time-ordered ID.

Evidence for each column is in docs/DATA_PROFILE.md section 5.
"""
from __future__ import annotations

from typing import Iterable

from src.common.logging_utils import get_logger

log = get_logger(__name__)

# Columns that encode the label or are only known after the order was placed.
LEAKY_COLUMNS: dict[str, set[str]] = {
    "late_delivery": {
        "late_delivery_risk",   # the target itself
        "label",
        "real_shipping_days",   # target = real > scheduled (except cancelled)
        "delivery_status",      # 'Late delivery' <=> target 1
        "shipping_ts",          # ship date - order date = real days
        "order_status",         # post-placement lifecycle; CANCELED/SUSPECTED_FRAUD => target 0
    },
    "fraud": {
        "is_fraud",
        "label",
        "order_status",         # the fraud label is one of its values
        "delivery_status",      # every fraud order is 'Shipping canceled'
        "late_delivery_risk",   # every fraud order has 0
        "real_shipping_days",   # post-placement
        "shipping_ts",          # post-placement
    },
    # Forecasting: the target week's own quantity must never be a feature (only lags of it).
    "demand": {"qty", "label"},
    # Segmentation is unsupervised; the guard still blocks ID columns from the feature vector.
    "segmentation": set(),
}

# Columns whose availability at order time is uncertain: excluded unless a run
# explicitly allows them (the Phase-2 profit ablation).
QUESTIONABLE_COLUMNS: dict[str, set[str]] = {
    "late_delivery": {"order_item_profit_ratio", "order_profit"},
    "fraud": {"order_item_profit_ratio", "order_profit"},
}

# IDs are sequential in time (Order Id vs Order Item Id r = 0.9996) and carry no
# meaning as numbers; they would let a model learn "when", not "what".
ID_COLUMNS: set[str] = {"order_id", "order_item_id", "customer_id", "product_id", "category_id", "department_id"}


class LeakageError(AssertionError):
    pass


def forbidden_columns(task: str) -> set[str]:
    if task not in LEAKY_COLUMNS:
        raise KeyError(f"unknown task '{task}'; known: {sorted(LEAKY_COLUMNS)}")
    return LEAKY_COLUMNS[task] | QUESTIONABLE_COLUMNS.get(task, set()) | ID_COLUMNS


def assert_no_leakage(feature_cols: Iterable[str], task: str, allow: Iterable[str] = ()) -> None:
    """Raise LeakageError if a feature equals a forbidden column or is derived from one
    by suffix (e.g. 'delivery_status_idx', 'order_status_ohe').

    `allow` exists only for clearly labelled diagnostic runs (the leaky run and the
    profit ablation); using it logs a warning.
    """
    allow = set(allow)
    forbidden = forbidden_columns(task) - allow
    features = list(feature_cols)
    hits = sorted({f for f in features for bad in forbidden if f == bad or f.startswith(bad + "_")})
    if hits:
        raise LeakageError(f"[{task}] leaky / forbidden feature columns: {hits}")
    if allow & set(features):
        log.warning("[%s] DIAGNOSTIC RUN: explicitly allowing normally-forbidden columns %s",
                    task, sorted(allow & set(features)))
