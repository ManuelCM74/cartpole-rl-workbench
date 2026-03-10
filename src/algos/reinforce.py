from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from ..common.logger import CSVLogger
from ..common.seeding import make_env, set_seed
from ..nets.mlp import MLP


def compute_returns(
    rewards: list[float], gamma: float, device: torch.device
) -> torch.Tensor:
    running = 0.0
    values: list[float] = []
    for reward in reversed(rewards):
        running = float(reward) + float(gamma) * running
        values.append(running)
    values.reverse()
    return torch.tensor(values, dtype=torch.float32, device=device)


def _activation_from_name(name: str) -> type[nn.Module]:
    key = name.strip().lower()
    if key == "relu":
        return nn.ReLU
    if key == "tanh":
        return nn.Tanh
    raise ValueError(f"Unsupported activation: {name}")


def _rollout_episode(
    env,
    policy: nn.Module,
    device: torch.device,
    seed: int | None = None,
) -> dict[str, Any]:
    if seed is None:
        obs, _ = env.reset()
    else:
        obs, _ = env.reset(seed=seed)

    logps: list[torch.Tensor] = []
    rewards: list[float] = []
    entropies: list[torch.Tensor] = []

    done = False
    while not done:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
        logits = policy(obs_t)
        dist = Categorical(logits=logits)

        action = dist.sample()
        logps.append(dist.log_prob(action))
        entropies.append(dist.entropy())

        obs, reward, terminated, truncated, _ = env.step(int(action.item()))
        done = bool(terminated or truncated)
        rewards.append(float(reward))

    entropy_mean = float(torch.stack(entropies).mean().item()) if entropies else 0.0
    episode_return = float(np.sum(rewards, dtype=np.float32))

    return {
        "logps": logps,
        "rewards": rewards,
        "episode_return": episode_return,
        "episode_len": len(rewards),
        "entropy_mean": entropy_mean,
    }


@torch.no_grad()
def evaluate_greedy(
    env,
    policy: nn.Module,
    n_episodes: int = 30,
    seed: int = 0,
) -> tuple[float, float, np.ndarray]:
    was_training = policy.training
    policy.eval()
    device = next(policy.parameters()).device

    returns: list[float] = []
    for ep in range(int(n_episodes)):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        ep_return = 0.0
        while not done:
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            logits = policy(obs_t)
            action = int(torch.argmax(logits, dim=1).item())
            obs, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)
            ep_return += float(reward)
        returns.append(ep_return)

    if was_training:
        policy.train()

    arr = np.asarray(returns, dtype=np.float32)
    return float(arr.mean()), float(arr.std(ddof=0)), arr


def train_reinforce(config: dict[str, Any], seed: int, run_dir: Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    set_seed(seed)

    env_id = str(config.get("env_id", "CartPole-v1"))
    total_episodes = int(config.get("total_episodes", 2_000))
    episodes_per_update = int(config.get("episodes_per_update", 10))
    gamma = float(config.get("gamma", 0.99))
    lr = float(config.get("lr", 1e-3))
    hidden_sizes = tuple(config.get("hidden_sizes", (128, 128)))
    activation = _activation_from_name(str(config.get("activation", "tanh")))
    use_running_mean_baseline = bool(config.get("use_running_mean_baseline", True))
    normalize_returns = bool(config.get("normalize_returns_within_batch", True))
    max_grad_norm = config.get("max_grad_norm", 1.0)
    reseed_each_episode = bool(config.get("reseed_each_episode", False))
    eval_episodes = int(config.get("eval_episodes", 30))
    save_checkpoint = bool(config.get("save_checkpoint", True))

    device_name = str(config.get("device", "cpu"))
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        device_name = "cpu"
    device = torch.device(device_name)

    env = make_env(seed=seed, env_id=env_id)
    obs_dim = int(env.observation_space.shape[0])
    n_actions = int(env.action_space.n)

    policy = MLP(
        in_dim=obs_dim,
        out_dim=n_actions,
        hidden_sizes=hidden_sizes,
        activation=activation,
    ).to(device)
    optimizer = optim.Adam(policy.parameters(), lr=lr)
    logger = CSVLogger(run_dir=run_dir)

    start_time = time.perf_counter()
    episode_idx = 0
    global_step = 0
    running_return_mean = 0.0
    running_return_count = 0
    last_loss = float("nan")

    while episode_idx < total_episodes:
        batch_logps: list[torch.Tensor] = []
        batch_advantages: list[torch.Tensor] = []

        episodes_this_update = min(episodes_per_update, total_episodes - episode_idx)
        for _ in range(episodes_this_update):
            episode_seed = (seed + episode_idx) if reseed_each_episode else None
            traj = _rollout_episode(env=env, policy=policy, device=device, seed=episode_seed)

            returns_t = compute_returns(traj["rewards"], gamma=gamma, device=device)
            baseline = running_return_mean

            if use_running_mean_baseline:
                advantages = returns_t - baseline
            else:
                advantages = returns_t

            if normalize_returns:
                advantages = (advantages - advantages.mean()) / (
                    advantages.std(unbiased=False) + 1e-8
                )

            running_return_count += 1
            running_return_mean += (
                traj["episode_return"] - running_return_mean
            ) / running_return_count

            batch_logps.append(torch.stack(traj["logps"]))
            batch_advantages.append(advantages.detach())

            episode_idx += 1
            global_step += int(traj["episode_len"])

            logger.log(
                {
                    "step": global_step,
                    "episode": episode_idx,
                    "episode_return": traj["episode_return"],
                    "loss": last_loss,
                    "entropy_mean": traj["entropy_mean"],
                    "running_return_mean": running_return_mean,
                    "wall_time_sec": time.perf_counter() - start_time,
                }
            )

        all_logps = torch.cat(batch_logps, dim=0)
        all_advantages = torch.cat(batch_advantages, dim=0)
        loss = -(all_advantages * all_logps).mean()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if max_grad_norm is not None and float(max_grad_norm) > 0.0:
            torch.nn.utils.clip_grad_norm_(
                policy.parameters(), max_norm=float(max_grad_norm)
            )
        optimizer.step()
        last_loss = float(loss.item())

    logger.flush()
    greedy_mean, greedy_std, _ = evaluate_greedy(
        env=env,
        policy=policy,
        n_episodes=eval_episodes,
        seed=seed + 10_000,
    )

    if save_checkpoint:
        torch.save(policy.state_dict(), run_dir / "policy.pt")

    logger.close()
    env.close()

    return {
        "seed": seed,
        "greedy_mean": greedy_mean,
        "greedy_std": greedy_std,
        "train_steps": global_step,
        "episodes": episode_idx,
        "run_dir": str(run_dir),
    }
