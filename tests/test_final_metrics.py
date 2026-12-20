"""score_metrics() in scripts/final_pipeline.py computes every number in the final comparison.

Checked against direct definitions: confusion-matrix counts at threshold 0.5 and ROC-AUC as the
share of (late, on-time) pairs ranked correctly, ties counted as one half. No Spark needed.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "final_pipeline", Path(__file__).resolve().parents[1] / "scripts" / "final_pipeline.py")
final_pipeline = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(final_pipeline)


def _pairwise_auc(y, s):
    pos, neg = s[y == 1], s[y == 0]
    diff = pos[:, None] - neg[None, :]
    return ((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size


def test_small_example_by_hand():
    y = np.array([1, 1, 0, 0, 1])
    s = np.array([0.9, 0.4, 0.6, 0.2, 0.7])
    m = final_pipeline.score_metrics(y, s)
    # predictions at 0.5: 1 0 1 0 1 -> TP=2, FP=1, FN=1, TN=1
    assert m["accuracy"] == pytest.approx(3 / 5)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["roc_auc"] == pytest.approx(_pairwise_auc(y, s))


def test_auc_with_ties_matches_pairwise_definition():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    s = np.round(rng.random(500), 1)  # rounding creates many ties
    assert final_pipeline.score_metrics(y, s)["roc_auc"] == pytest.approx(_pairwise_auc(y, s))


def test_constant_score_gives_auc_one_half():
    y = np.array([0, 1, 1, 0, 1])
    m = final_pipeline.score_metrics(y, np.full(5, 0.55))
    assert m["roc_auc"] == pytest.approx(0.5)
    assert m["recall"] == 1.0 and m["precision"] == pytest.approx(0.6)


# ---------------------------------------------------------------- early stopping and LR schedule
def test_early_stopping_stops_after_patience_and_keeps_best_epoch():
    stopper = final_pipeline.EarlyStopping(patience=3, min_delta=1e-4)
    # validation loss falls, then rises (overfitting) from epoch 4 on
    losses = [0.60, 0.55, 0.53, 0.54, 0.56, 0.58, 0.40]
    stopped_at = None
    for epoch, loss in enumerate(losses, start=1):
        if stopper.step(epoch, loss, snapshot=lambda e=epoch: f"weights@{e}"):
            stopped_at = epoch
            break
    assert stopped_at == 6                      # 3 epochs without gain after the best epoch 3
    assert stopper.best_epoch == 3 and stopper.best == pytest.approx(0.53)
    assert stopper.best_state == "weights@3"    # only snapshotted on improvement


def test_early_stopping_ignores_gains_below_min_delta():
    stopper = final_pipeline.EarlyStopping(patience=2, min_delta=0.01)
    assert not stopper.step(1, 0.500)
    assert not stopper.step(2, 0.495)           # gain 0.005 < min_delta: counts as no gain
    assert not stopper.improved
    assert stopper.step(3, 0.494)
    assert stopper.best_epoch == 1


def test_lr_halves_before_early_stop():
    """With the configured patiences the network always trains at the reduced rate before stopping."""
    torch = pytest.importorskip("torch")
    cfg = final_pipeline.TORCH_CFG
    assert cfg["patience"] > cfg["lr_patience"] + 1
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=cfg["lr_factor"], patience=cfg["lr_patience"],
        threshold=cfg["min_delta"], threshold_mode="abs", min_lr=cfg["min_lr"])
    stopper = final_pipeline.EarlyStopping(cfg["patience"], cfg["min_delta"])
    rates = []
    for epoch, loss in enumerate([0.6, 0.5] + [0.5] * 10, start=1):
        rates.append(opt.param_groups[0]["lr"])
        if stopper.step(epoch, loss):
            break
        sched.step(loss)
    assert rates[0] == cfg["lr"]
    # best epoch 2; the rate is halved after lr_patience + 1 epochs without gain, so it is lower from
    # epoch 2 + lr_patience + 2 on (PyTorch reduces when the bad-epoch count *exceeds* its patience)
    first_low = next(i for i, r in enumerate(rates, start=1) if r < cfg["lr"])
    assert first_low == 2 + cfg["lr_patience"] + 2
    assert rates[-1] == pytest.approx(cfg["lr"] * cfg["lr_factor"])  # stopped while at the lower rate
    assert epoch == 2 + cfg["patience"]
