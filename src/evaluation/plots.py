"""Slide-ready figures (PNG, 150 dpi) written to results/figures/.

Inputs are always small pandas tables (metrics, curve points, samples), never raw data.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")  # no display needed; must be set before pyplot is imported
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def _save(fig: plt.Figure, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def metric_bars(df: pd.DataFrame, metrics: Sequence[str], title: str, path: str | Path,
                name_col: str = "model") -> None:
    """Grouped bars: one group per model, one bar per metric."""
    fig, ax = plt.subplots(figsize=(max(7, 1.3 * len(df)), 4.2))
    x = np.arange(len(df))
    width = 0.8 / len(metrics)
    for i, m in enumerate(metrics):
        bars = ax.bar(x + i * width - 0.4 + width / 2, df[m], width, label=m)
        ax.bar_label(bars, fmt="%.3f", fontsize=6, rotation=90, padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels(df[name_col], rotation=20, ha="right", fontsize=8)
    # Long metric names do not fit on one legend row: use two rows and leave headroom for them.
    one_row = sum(len(m) for m in metrics) <= 40
    ax.set_ylim(0, 1.12 if one_row else 1.3)
    ax.set_title(title)
    ax.legend(ncol=len(metrics) if one_row else 2, fontsize=8, loc="upper left")
    _save(fig, path)


def roc_pr_curves(curves: Mapping[str, pd.DataFrame], title: str, path: str | Path,
                  prevalence: float | None = None) -> None:
    """Side-by-side ROC and precision-recall curves for several models."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, c in curves.items():
        ax1.plot(c["fpr"], c["tpr"], label=name, linewidth=1.3)
        pr = c.iloc[1:]
        ax2.plot(pr["recall"], pr["precision"], label=name, linewidth=1.3)
    ax1.plot([0, 1], [0, 1], "k--", linewidth=0.7)
    ax1.set(xlabel="False positive rate", ylabel="True positive rate", title=f"ROC - {title}")
    if prevalence is not None:
        ax2.axhline(prevalence, color="k", linestyle="--", linewidth=0.7, label=f"prevalence {prevalence:.3f}")
    ax2.set(xlabel="Recall", ylabel="Precision", title=f"Precision-Recall - {title}", ylim=(0, 1.02))
    ax1.legend(fontsize=7)
    ax2.legend(fontsize=7)
    _save(fig, path)


def feature_importance(df: pd.DataFrame, title: str, path: str | Path, top_n: int = 15) -> None:
    top = df.sort_values("importance", ascending=False).head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(top) + 1.2))
    ax.barh(top["feature"], top["importance"])
    ax.set_title(title)
    ax.tick_params(axis="y", labelsize=7)
    _save(fig, path)


def confusion_matrices(cms: Mapping[str, dict], path: str | Path, labels: Sequence[str] = ("0", "1")) -> None:
    n = len(cms)
    cols = n if n <= 5 else int(np.ceil(n / 2))  # one row up to 5 models, else two rows
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.0 * rows), squeeze=False)
    for ax, (name, cm) in zip(axes.flat, cms.items()):
        m = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        ax.imshow(m, cmap="Blues")
        for (i, j), v in np.ndenumerate(m):
            ax.text(j, i, f"{v:,}", ha="center", va="center",
                    color="white" if v > m.max() / 2 else "black", fontsize=9)
        ax.set_xticks([0, 1], labels=[f"pred {l}" for l in labels], fontsize=7)
        ax.set_yticks([0, 1], labels=[f"true {l}" for l in labels], fontsize=7)
        ax.set_title(name, fontsize=8)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    _save(fig, path)


def elbow_silhouette(df: pd.DataFrame, path: str | Path) -> None:
    """df columns: algorithm, k, wssse (may be NaN), silhouette."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for algo, g in df.groupby("algorithm"):
        g = g.sort_values("k")
        if g["wssse"].notna().any():
            ax1.plot(g["k"], g["wssse"], marker="o", label=algo)
        ax2.plot(g["k"], g["silhouette"], marker="o", label=algo)
    ax1.set(xlabel="k", ylabel="WSSSE (within-set sum of squares)", title="Elbow")
    ax2.set(xlabel="k", ylabel="silhouette (squared Euclidean)", title="Silhouette")
    ax1.legend(fontsize=8)
    ax2.legend(fontsize=8)
    _save(fig, path)


def pca_scatter(df: pd.DataFrame, title: str, path: str | Path) -> None:
    """df columns: pc1, pc2, cluster."""
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for c, g in df.groupby("cluster"):
        ax.scatter(g["pc1"], g["pc2"], s=4, alpha=0.5, label=f"segment {c}")
    ax.set(xlabel="PC1", ylabel="PC2", title=title)
    ax.legend(markerscale=4, fontsize=8)
    _save(fig, path)


def forecast_lines(df: pd.DataFrame, group_col: str, path: str | Path, models: Sequence[str]) -> None:
    """df columns: group_col, week, actual, <one column per model>."""
    groups = sorted(df[group_col].unique())
    fig, axes = plt.subplots(len(groups), 1, figsize=(10, 2.3 * len(groups)), sharex=True, squeeze=False)
    for ax, g in zip(axes.flat, groups):
        d = df[df[group_col] == g].sort_values("week")
        ax.plot(d["week"], d["actual"], color="k", linewidth=1.6, label="actual")
        for m in models:
            ax.plot(d["week"], d[m], linewidth=1.0, label=m)
        ax.set_title(str(g), fontsize=9)
    axes.flat[0].legend(ncol=len(models) + 1, fontsize=7)
    _save(fig, path)


def benchmark_lines(df: pd.DataFrame, x: str, ys: Sequence[str], title: str, path: str | Path,
                    xlabel: str, logx: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for y in ys:
        ax.plot(df[x], df[y], marker="o", label=y)
    if logx:
        ax.set_xscale("log")
    ax.set(xlabel=xlabel, ylabel="seconds", title=title)
    ax.legend(fontsize=8)
    _save(fig, path)


def speedup_plot(df: pd.DataFrame, cores_col: str, time_col: str, title: str, path: str | Path) -> None:
    # speed-up(N) = time with the fewest cores / time with N cores; ideal = N / fewest cores.
    d = df.sort_values(cores_col)
    c0, t0 = d[cores_col].iloc[0], d[time_col].iloc[0]
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.plot(d[cores_col], t0 / d[time_col], marker="o", label="measured speed-up")
    ax.plot(d[cores_col], d[cores_col] / c0, "k--", linewidth=0.8, label="ideal (linear)")
    ax.set(xlabel="local[N] cores", ylabel=f"speed-up vs local[{c0}]", title=title)
    ax.legend(fontsize=8)
    _save(fig, path)
