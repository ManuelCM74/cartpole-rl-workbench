from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.eval import moving_average


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot episodic return curves from metrics.csv.")
    parser.add_argument(
        "--input",
        type=str,
        nargs="+",
        default=["runs"],
        help="Input files or directories to search.",
    )
    parser.add_argument(
        "--glob",
        type=str,
        default="**/metrics.csv",
        help="Glob pattern used for directory inputs.",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=20,
        help="Moving-average window size.",
    )
    parser.add_argument(
        "--show-raw",
        action="store_true",
        help="Also plot raw episodic returns.",
    )
    parser.add_argument("--title", type=str, default="Learning Curves")
    parser.add_argument("--out", type=str, default=None, help="Optional output image path.")
    return parser.parse_args()


def discover_metrics_paths(inputs: list[str], pattern: str) -> list[Path]:
    found: list[Path] = []
    for item in inputs:
        path = Path(item)
        if path.is_file() and path.name.endswith(".csv"):
            found.append(path)
        elif path.is_dir():
            found.extend(sorted(path.glob(pattern)))

    unique: list[Path] = []
    seen: set[Path] = set()
    for p in found:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(p)
    return unique


def load_episode_returns(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    rows: list[tuple[float, float]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if "episode" not in row or "episode_return" not in row:
                continue
            try:
                episode = float(row["episode"])
                episode_return = float(row["episode_return"])
            except (TypeError, ValueError):
                continue
            rows.append((episode, episode_return))

    rows.sort(key=lambda item: item[0])
    if not rows:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

    episodes = np.asarray([r[0] for r in rows], dtype=np.float32)
    returns = np.asarray([r[1] for r in rows], dtype=np.float32)
    return episodes, returns


def main() -> None:
    args = parse_args()
    metrics_paths = discover_metrics_paths(args.input, args.glob)
    if not metrics_paths:
        raise FileNotFoundError("No metrics.csv files found for the provided inputs.")

    plt.figure(figsize=(9, 5))

    plotted = 0
    for metrics_path in metrics_paths:
        episodes, returns = load_episode_returns(metrics_path)
        if episodes.size == 0:
            continue

        label = str(metrics_path.parent)
        if args.show_raw:
            plt.plot(episodes, returns, alpha=0.25, linewidth=1.0)

        if args.window > 1:
            smooth = moving_average(returns, window=args.window)
            if smooth.size == returns.size:
                smooth_x = episodes
            else:
                smooth_x = episodes[args.window - 1 :]
            plt.plot(smooth_x, smooth, label=label, linewidth=1.8)
        else:
            plt.plot(episodes, returns, label=label, linewidth=1.8)
        plotted += 1

    if plotted == 0:
        raise ValueError("No valid episode/return rows found in the discovered CSV files.")

    plt.xlabel("Episode")
    plt.ylabel("Episode Return")
    plt.title(args.title)
    plt.legend(loc="best")
    plt.tight_layout()

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=150)
        print(f"Saved plot: {out_path}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
