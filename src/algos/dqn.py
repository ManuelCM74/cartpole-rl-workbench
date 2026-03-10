from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..common.logger import CSVLogger
from ..common.seeding import make_env, set_seed
from ..nets.mlp import MLP
from ..replay.buffer import ReplayBuffer


def epsilon_by_step(
    step: int,
    eps_start: float = 1.0,
    eps_final: float = 0.05,
    decay_tau: float = 20_000.0,
) -> float:
    tau = max(float(decay_tau), 1e-8)
    t = float(step)
    return float(eps_final + (eps_start - eps_final) * np.exp(-t / tau))


@torch.no_grad()
def evaluate_greedy(
    env,
    q_net: nn.Module,
    n_episodes: int = 20,
    seed: int = 0,
) -> tuple[float, float, np.ndarray]:
    was_training = q_net.training
    q_net.eval()

    device = next(q_net.parameters()).device
    returns: list[float] = []

    for ep in range(int(n_episodes)):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        ep_return = 0.0

        while not done:
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            action = int(q_net(obs_t).argmax(dim=1).item())
            obs, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)
            ep_return += float(reward)

        returns.append(ep_return)

    if was_training:
        q_net.train()

    eval_returns = np.asarray(returns, dtype=np.float32)
    return float(eval_returns.mean()), float(eval_returns.std(ddof=0)), eval_returns


def train_dqn(config: dict[str, Any], seed: int, run_dir: Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    set_seed(seed)

    env_id = str(config.get("env_id", "CartPole-v1"))
    total_steps = int(config.get("total_steps", 30_000))
    gamma = float(config.get("gamma", 0.99))
    lr = float(config.get("lr", 1e-3))
    batch_size = int(config.get("batch_size", 64))
    replay_capacity = int(config.get("replay_capacity", 50_000))
    warmup_steps = int(config.get("warmup_steps", 1_000))
    target_sync_interval = max(1, int(config.get("target_sync_interval", 1_000)))
    eps_start = float(config.get("eps_start", 1.0))
    eps_final = float(config.get("eps_final", 0.05))
    eps_decay_tau = float(config.get("eps_decay_tau", 20_000.0))
    grad_clip_norm = config.get("grad_clip_norm", 10.0)
    hidden_sizes = tuple(config.get("hidden_sizes", (128, 128)))
    eval_episodes = int(config.get("eval_episodes", 30))
    save_checkpoint = bool(config.get("save_checkpoint", True))

    device_name = str(config.get("device", "cpu"))
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        device_name = "cpu"
    device = torch.device(device_name)

    env = make_env(seed=seed, env_id=env_id)
    obs_dim = int(env.observation_space.shape[0])
    n_actions = int(env.action_space.n)

    q_net = MLP(
        in_dim=obs_dim,
        out_dim=n_actions,
        hidden_sizes=hidden_sizes,
        activation=nn.ReLU,
    ).to(device)
    target_net = MLP(
        in_dim=obs_dim,
        out_dim=n_actions,
        hidden_sizes=hidden_sizes,
        activation=nn.ReLU,
    ).to(device)
    target_net.load_state_dict(q_net.state_dict())
    target_net.eval()
    for param in target_net.parameters():
        param.requires_grad = False

    optimizer = torch.optim.Adam(q_net.parameters(), lr=lr)
    replay = ReplayBuffer(capacity=replay_capacity, obs_dim=obs_dim, device=device_name)
    logger = CSVLogger(run_dir=run_dir)

    start_time = time.perf_counter()
    episode_idx = 0
    episode_return = 0.0
    last_loss = float("nan")

    obs, _ = env.reset(seed=seed)

    for step in range(total_steps):
        epsilon = epsilon_by_step(
            step=step,
            eps_start=eps_start,
            eps_final=eps_final,
            decay_tau=eps_decay_tau,
        )

        if np.random.rand() < epsilon:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                action = int(q_net(obs_t).argmax(dim=1).item())

        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = bool(terminated or truncated)
        replay.push(obs, action, reward, next_obs, done)

        episode_return += float(reward)
        obs = next_obs

        if len(replay) >= max(batch_size, warmup_steps):
            states, actions, rewards, next_states, dones = replay.sample(batch_size=batch_size)

            q_sa = q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

            with torch.no_grad():
                max_q_next = target_net(next_states).max(dim=1).values
                td_target = rewards + gamma * (1.0 - dones) * max_q_next

            loss = F.mse_loss(q_sa, td_target)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip_norm is not None and float(grad_clip_norm) > 0.0:
                torch.nn.utils.clip_grad_norm_(q_net.parameters(), max_norm=float(grad_clip_norm))
            optimizer.step()
            last_loss = float(loss.item())
        else:
            last_loss = float("nan")

        if (step + 1) % target_sync_interval == 0:
            target_net.load_state_dict(q_net.state_dict())

        if done:
            episode_idx += 1
            logger.log(
                {
                    "step": step + 1,
                    "episode": episode_idx,
                    "episode_return": episode_return,
                    "epsilon": epsilon,
                    "loss": last_loss,
                    "wall_time_sec": time.perf_counter() - start_time,
                }
            )
            obs, _ = env.reset()
            episode_return = 0.0

    logger.flush()
    greedy_mean, greedy_std, _ = evaluate_greedy(
        env=env,
        q_net=q_net,
        n_episodes=eval_episodes,
        seed=seed + 10_000,
    )

    if save_checkpoint:
        torch.save(q_net.state_dict(), run_dir / "q_net.pt")

    logger.close()
    env.close()

    return {
        "seed": seed,
        "greedy_mean": greedy_mean,
        "greedy_std": greedy_std,
        "train_steps": total_steps,
        "episodes": episode_idx,
        "run_dir": str(run_dir),
    }
