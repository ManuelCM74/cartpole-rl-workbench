from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.algos.dqn import train_dqn
from src.common.utils import (
    config_hash,
    ensure_dir,
    load_config,
    make_exp_id,
    resolve_seeds,
    save_config,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DQN on CartPole.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML/JSON config.")
    parser.add_argument("--seed", type=int, default=None, help="Single seed.")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Multiple seeds (overrides --seed).",
    )
    parser.add_argument(
        "--exp-id",
        type=str,
        default=None,
        help="Optional experiment id. Defaults to timestamp.",
    )
    return parser.parse_args()


def write_summary(rows: list[dict[str, object]], path: Path) -> None:
    if not rows:
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["seed", "greedy_mean", "greedy_std", "train_steps", "config_hash"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    seeds = resolve_seeds(
        seed=args.seed,
        seeds=args.seeds,
        default_seed=int(config.get("seed", 0)),
    )
    exp_id = args.exp_id or make_exp_id()
    exp_dir = ensure_dir(Path("runs") / "dqn" / exp_id)
    cfg_hash = config_hash(config)

    summary_rows: list[dict[str, object]] = []
    for seed in seeds:
        run_dir = ensure_dir(exp_dir / f"seed_{seed}")

        run_config = dict(config)
        run_config["seed"] = seed
        save_config(run_config, run_dir / "config.yaml")

        summary = train_dqn(config=run_config, seed=seed, run_dir=run_dir)
        summary_rows.append(
            {
                "seed": seed,
                "greedy_mean": float(summary["greedy_mean"]),
                "greedy_std": float(summary["greedy_std"]),
                "train_steps": int(summary["train_steps"]),
                "config_hash": cfg_hash,
            }
        )
        print(
            f"seed={seed} | greedy_mean={summary['greedy_mean']:.3f} | "
            f"greedy_std={summary['greedy_std']:.3f}"
        )

    summary_path = exp_dir / "summary.csv"
    write_summary(summary_rows, summary_path)
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
