from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..common.logger import CSVLogger
from ..common.seeding import make_env, set_seed


@dataclass
class Discretizer:
    low: np.ndarray
    high: np.ndarray
    n_bins: np.ndarray
    bins: list[np.ndarray]

    @property
    def n_states(self) -> int:
        return int(np.prod(self.n_bins))

    def discretize(self, obs: np.ndarray) -> int:
        clipped = np.clip(obs, self.low, self.high)
        indices = np.array(
            [np.digitize(clipped[d], self.bins[d]) for d in range(len(self.bins))],
            dtype=np.int32,
        )

        flat_index = 0
        for idx, n in zip(indices, self.n_bins):
            flat_index = flat_index * int(n) + int(idx)
        return int(flat_index)


def _build_bins(low: np.ndarray, high: np.ndarray, n_bins: np.ndarray) -> list[np.ndarray]:
    all_bins: list[np.ndarray] = []
    for l, h, n in zip(low, high, n_bins):
        edges = np.linspace(float(l), float(h), int(n) + 1, dtype=np.float32)
        all_bins.append(edges[1:-1])
    return all_bins


def _build_cartpole_discretizer(env, config: dict[str, Any]) -> Discretizer:
    v_max = float(config.get("v_max", 3.0))
    omega_max = float(config.get("omega_max", 3.5))

    obs_low = env.observation_space.low
    obs_high = env.observation_space.high
    x_low = float(obs_low[0]) if np.isfinite(obs_low[0]) else -4.8
    x_high = float(obs_high[0]) if np.isfinite(obs_high[0]) else 4.8
    theta_low = float(obs_low[2]) if np.isfinite(obs_low[2]) else -0.41887903
    theta_high = float(obs_high[2]) if np.isfinite(obs_high[2]) else 0.41887903

    low = np.array([x_low, -v_max, theta_low, -omega_max], dtype=np.float32)
    high = np.array([x_high, v_max, theta_high, omega_max], dtype=np.float32)

    raw_bins = config.get("n_bins", [8, 8, 8, 8])
    if isinstance(raw_bins, int):
        n_bins = np.array([raw_bins, raw_bins, raw_bins, raw_bins], dtype=np.int32)
    else:
        n_bins = np.asarray(raw_bins, dtype=np.int32)
        if n_bins.shape != (4,):
            raise ValueError("n_bins must be an int or a list with exactly 4 values.")

    bins = _build_bins(low=low, high=high, n_bins=n_bins)
    return Discretizer(low=low, high=high, n_bins=n_bins, bins=bins)


def epsilon_by_episode(
    episode_idx: int,
    eps_start: float = 1.0,
    eps_min: float = 0.05,
    eps_decay: float = 0.995,
) -> float:
    eps = float(eps_start) * (float(eps_decay) ** int(episode_idx))
    return float(max(float(eps_min), eps))


def _select_action(state_id: int, q_table: np.ndarray, epsilon: float, n_actions: int) -> int:
    if np.random.rand() < epsilon:
        return int(np.random.randint(n_actions))
    return int(np.argmax(q_table[state_id]))


def evaluate_greedy(
    env,
    q_table: np.ndarray,
    discretizer: Discretizer,
    n_episodes: int = 100,
    seed: int = 0,
) -> tuple[float, float, np.ndarray]:
    returns: list[float] = []
    for ep in range(int(n_episodes)):
        obs, _ = env.reset(seed=seed + ep)
        state = discretizer.discretize(np.asarray(obs, dtype=np.float32))

        done = False
        ep_return = 0.0
        while not done:
            action = int(np.argmax(q_table[state]))
            obs, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)
            state = discretizer.discretize(np.asarray(obs, dtype=np.float32))
            ep_return += float(reward)

        returns.append(ep_return)

    arr = np.asarray(returns, dtype=np.float32)
    return float(arr.mean()), float(arr.std(ddof=0)), arr


def train_qlearn_discrete(
    config: dict[str, Any], seed: int, run_dir: Path
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    set_seed(seed)

    env_id = str(config.get("env_id", "CartPole-v1"))
    n_episodes = int(config.get("n_episodes", 2_000))
    alpha = float(config.get("alpha", 0.1))
    gamma = float(config.get("gamma", 0.99))
    eps_start = float(config.get("eps_start", 1.0))
    eps_min = float(config.get("eps_min", 0.05))
    eps_decay = float(config.get("eps_decay", 0.995))
    eval_episodes = int(config.get("eval_episodes", 100))
    save_q_table = bool(config.get("save_q_table", True))

    env = make_env(seed=seed, env_id=env_id)
    discretizer = _build_cartpole_discretizer(env=env, config=config)
    n_actions = int(env.action_space.n)
    q_table = np.zeros((discretizer.n_states, n_actions), dtype=np.float32)

    logger = CSVLogger(run_dir=run_dir)
    start_time = time.perf_counter()
    global_step = 0

    for episode in range(n_episodes):
        epsilon = epsilon_by_episode(
            episode_idx=episode,
            eps_start=eps_start,
            eps_min=eps_min,
            eps_decay=eps_decay,
        )

        obs, _ = env.reset(seed=seed + episode)
        state = discretizer.discretize(np.asarray(obs, dtype=np.float32))

        done = False
        episode_return = 0.0

        while not done:
            action = _select_action(state, q_table, epsilon, n_actions)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)

            next_state = discretizer.discretize(np.asarray(next_obs, dtype=np.float32))

            if terminated:
                td_target = float(reward)
            else:
                td_target = float(reward) + gamma * float(np.max(q_table[next_state]))

            q_table[state, action] += alpha * (td_target - float(q_table[state, action]))

            state = next_state
            episode_return += float(reward)
            global_step += 1

        logger.log(
            {
                "step": global_step,
                "episode": episode + 1,
                "episode_return": episode_return,
                "epsilon": epsilon,
                "loss": float("nan"),
                "wall_time_sec": time.perf_counter() - start_time,
            }
        )

    logger.flush()
    greedy_mean, greedy_std, _ = evaluate_greedy(
        env=env,
        q_table=q_table,
        discretizer=discretizer,
        n_episodes=eval_episodes,
        seed=seed + 10_000,
    )

    if save_q_table:
        np.save(run_dir / "q_table.npy", q_table)

    logger.close()
    env.close()

    nonzero = int(np.count_nonzero(q_table))
    return {
        "seed": seed,
        "greedy_mean": greedy_mean,
        "greedy_std": greedy_std,
        "train_steps": global_step,
        "episodes": n_episodes,
        "n_states": discretizer.n_states,
        "q_nonzero_frac": float(nonzero / q_table.size),
        "run_dir": str(run_dir),
    }
