"""Headless plotting helpers (Agg backend, no display required)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # noqa: E402 - must precede pyplot import
import matplotlib.pyplot as plt  # noqa: E402

COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]


def plot_pr_curves(curves: dict[str, dict[str, list[float]]], path: str | Path, title: str) -> Path:
    """Plot one precision-recall curve per detector."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for index, (name, curve) in enumerate(curves.items()):
        if not curve.get("recall"):
            continue
        ax.plot(
            curve["recall"],
            curve["precision"],
            label=name,
            color=COLORS[index % len(COLORS)],
            linewidth=1.6,
        )
    ax.set_xlabel("Recall (fraud caught)")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(target, dpi=140)
    plt.close(fig)
    return target


def plot_curve_over_budget(
    series: dict[str, dict[float, float]],
    path: str | Path,
    *,
    xlabel: str,
    ylabel: str,
    title: str,
) -> Path:
    """Plot attack success rate against a budget parameter."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for index, (name, points) in enumerate(series.items()):
        if not points:
            continue
        xs = sorted(points)
        ys = [points[x] for x in xs]
        ax.plot(xs, ys, marker="o", label=name, color=COLORS[index % len(COLORS)], linewidth=1.6)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(target, dpi=140)
    plt.close(fig)
    return target


def plot_metric_bars(
    values: dict[str, float], path: str | Path, *, title: str, ylabel: str
) -> Path:
    """Simple horizontal bar chart for one metric across detectors."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 0.6 * max(len(values), 2) + 1.2))
    names = list(values)
    scores = [values[name] for name in names]
    positions = range(len(names))
    ax.barh(list(positions), scores, color=[COLORS[i % len(COLORS)] for i in positions])
    ax.set_yticks(list(positions))
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.25)
    for position, value in zip(positions, scores, strict=True):
        if value == value:  # not NaN
            ax.text(value, position, f" {value:.3f}", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(target, dpi=140)
    plt.close(fig)
    return target


def save_json(payload: dict[str, Any], path: str | Path) -> Path:
    """Write a JSON result file with stable formatting."""
    import json

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8")
    tmp.replace(target)
    return target
