from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from ..common.eval import moving_average


def _parse_cell(value: str | None) -> Any:
    if value is None:
        return None
    text = value.strip()
    if text == "":
        return None
    lower = text.lower()
    if lower in {"nan", "na"}:
        return float("nan")
    if lower in {"true", "false"}:
        return lower == "true"

    try:
        if "." not in text and "e" not in lower:
            return int(text)
    except ValueError:
        pass

    try:
        return float(text)
    except ValueError:
        return text


def load_metrics_rows(path: str | Path) -> list[dict[str, Any]]:
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Metrics file not found: {csv_path}")

    rows: list[dict[str, Any]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            parsed = {key: _parse_cell(value) for key, value in row.items()}
            rows.append(parsed)
    return rows


def _numeric_series(rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    if not rows:
        return {}

    keys = list(rows[0].keys())
    numeric: dict[str, np.ndarray] = {}
    for key in keys:
        values: list[float] = []
        has_numeric = False
        for row in rows:
            value = row.get(key)
            if isinstance(value, bool):
                values.append(float(value))
                has_numeric = True
            elif isinstance(value, (int, float)):
                values.append(float(value))
                if not (isinstance(value, float) and math.isnan(value)):
                    has_numeric = True
            else:
                values.append(float("nan"))
        if has_numeric:
            numeric[key] = np.asarray(values, dtype=np.float32)
    return numeric


def latest_snapshot(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    return rows[-1]


def build_training_figure(rows: list[dict[str, Any]], smooth_window: int = 20) -> Figure | None:
    if not rows:
        return None

    series = _numeric_series(rows)
    if not series:
        return None

    if "episode" in series:
        x = series["episode"]
        x_label = "Episode"
    elif "step" in series:
        x = series["step"]
        x_label = "Step"
    else:
        x = np.arange(len(rows), dtype=np.float32)
        x_label = "Index"

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)

    returns = series.get("episode_return")
    if returns is not None:
        axes[0].plot(x, returns, label="episode_return", alpha=0.45, linewidth=1.1)
        smooth = moving_average(returns, window=max(1, int(smooth_window)))
        if smooth.size > 0 and smooth.size < returns.size:
            axes[0].plot(
                x[max(1, int(smooth_window)) - 1 :],
                smooth,
                label=f"moving_avg({smooth_window})",
                linewidth=2.0,
            )
        elif smooth.size == returns.size:
            axes[0].plot(x, smooth, label=f"moving_avg({smooth_window})", linewidth=2.0)
        axes[0].set_ylabel("Return")
        axes[0].legend(loc="best")
    else:
        axes[0].text(0.5, 0.5, "No episode_return column", ha="center", va="center")
        axes[0].set_axis_off()

    aux_keys = ["loss", "epsilon", "entropy_mean", "running_return_mean"]
    plotted_aux = False
    for key in aux_keys:
        values = series.get(key)
        if values is None:
            continue
        if np.all(np.isnan(values)):
            continue
        axes[1].plot(x, values, label=key, linewidth=1.6)
        plotted_aux = True

    if plotted_aux:
        axes[1].set_ylabel("Metric value")
        axes[1].legend(loc="best")
    else:
        axes[1].text(0.5, 0.5, "No auxiliary numeric metrics", ha="center", va="center")
        axes[1].set_axis_off()

    axes[1].set_xlabel(x_label)
    fig.tight_layout()
    return fig


def build_eval_returns_figure(returns: np.ndarray) -> Figure:
    values = np.asarray(returns, dtype=np.float32)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    axes[0].plot(np.arange(values.size), values, linewidth=1.8)
    axes[0].set_title("Eval Returns by Episode")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Return")

    bins = min(20, max(5, values.size // 2))
    axes[1].hist(values, bins=bins)
    axes[1].set_title("Eval Return Distribution")
    axes[1].set_xlabel("Return")
    axes[1].set_ylabel("Count")

    fig.tight_layout()
    return fig
