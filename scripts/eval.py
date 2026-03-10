from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.algos.dqn import evaluate_greedy
from src.common.seeding import make_env, set_seed
from src.common.utils import load_config
from src.nets.mlp import MLP


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Greedy evaluation for a trained DQN checkpoint.")
    parser.add_argument("--config", type=str, required=True, help="Path to DQN config.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to q_net.pt.")
    parser.add_argument("--seed", type=int, default=0, help="Evaluation base seed.")
    parser.add_argument("--episodes", type=int, default=30, help="Number of eval episodes.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    set_seed(args.seed)
    env = make_env(seed=args.seed, env_id=str(config.get("env_id", "CartPole-v1")))

    device_name = str(config.get("device", "cpu"))
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        device_name = "cpu"
    device = torch.device(device_name)

    obs_dim = int(env.observation_space.shape[0])
    n_actions = int(env.action_space.n)
    hidden_sizes = tuple(config.get("hidden_sizes", (128, 128)))

    q_net = MLP(
        in_dim=obs_dim,
        out_dim=n_actions,
        hidden_sizes=hidden_sizes,
        activation=nn.ReLU,
    ).to(device)

    checkpoint_path = Path(args.checkpoint)
    state_dict = torch.load(checkpoint_path, map_location=device)
    q_net.load_state_dict(state_dict)

    mean_return, std_return, _ = evaluate_greedy(
        env=env,
        q_net=q_net,
        n_episodes=args.episodes,
        seed=args.seed,
    )
    print(
        f"checkpoint={checkpoint_path} | episodes={args.episodes} | "
        f"greedy_mean={mean_return:.3f} | greedy_std={std_return:.3f}"
    )

    env.close()


if __name__ == "__main__":
    main()
