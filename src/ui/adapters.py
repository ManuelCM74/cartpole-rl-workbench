from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from ..algos.dqn import evaluate_greedy as evaluate_dqn_greedy
from ..algos.dqn import train_dqn
from ..algos.qlearn_discrete import _build_cartpole_discretizer
from ..algos.qlearn_discrete import evaluate_greedy as evaluate_qlearn_greedy
from ..algos.qlearn_discrete import train_qlearn_discrete
from ..algos.reinforce import _activation_from_name
from ..algos.reinforce import evaluate_greedy as evaluate_reinforce_greedy
from ..algos.reinforce import train_reinforce
from ..common.seeding import make_env
from ..common.utils import ensure_dir, load_config, make_exp_id, save_config
from ..nets.mlp import MLP

ALGO_KEYS = ("qlearn", "reinforce", "dqn")
ALGO_LABELS = {
    "qlearn": "Q-learning",
    "reinforce": "REINFORCE",
    "dqn": "DQN",
}

_CONFIG_PATHS = {
    "qlearn": Path("configs/qlearn.yaml"),
    "reinforce": Path("configs/reinforce.yaml"),
    "dqn": Path("configs/dqn.yaml"),
}

_TRAINERS = {
    "qlearn": train_qlearn_discrete,
    "reinforce": train_reinforce,
    "dqn": train_dqn,
}

_MODEL_FILENAMES = {
    "qlearn": "q_table.npy",
    "reinforce": "policy.pt",
    "dqn": "q_net.pt",
}


@dataclass(frozen=True)
class RunInfo:
    algo: str
    run_dir: Path
    exp_dir: Path
    seed: int | None
    metrics_path: Path | None
    config_path: Path | None
    model_path: Path | None
    created_at: float


@dataclass
class LoadedPolicy:
    algo: str
    env_id: str
    config: dict[str, Any]
    model: Any
    discretizer: Any | None = None
    device: torch.device | None = None

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> int:
        obs_arr = np.asarray(obs, dtype=np.float32)

        if self.algo == "qlearn":
            assert self.discretizer is not None
            state_id = self.discretizer.discretize(obs_arr)
            q_table = np.asarray(self.model, dtype=np.float32)
            return int(np.argmax(q_table[state_id]))

        assert isinstance(self.model, nn.Module)
        device = self.device or torch.device("cpu")
        obs_t = torch.as_tensor(obs_arr, dtype=torch.float32, device=device).unsqueeze(0)
        out = self.model(obs_t)
        return int(torch.argmax(out, dim=1).item())


def normalize_algo_key(value: str) -> str:
    key = value.strip().lower()
    if key in {"q-learning", "q_learning", "qlearn", "q learning"}:
        return "qlearn"
    if key in {"reinforce", "policy-gradient", "policy_gradient"}:
        return "reinforce"
    if key in {"dqn", "deep-q", "deep_q"}:
        return "dqn"
    raise ValueError(f"Unsupported algorithm: {value}")


def _device_from_config(config: dict[str, Any]) -> torch.device:
    device_name = str(config.get("device", "cpu"))
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        device_name = "cpu"
    return torch.device(device_name)


def _infer_algo_from_run_dir(run_dir: Path) -> str:
    for part in run_dir.parts:
        if part in ALGO_KEYS:
            return part
    raise ValueError(f"Could not infer algorithm from run path: {run_dir}")


def _ensure_artifact_saving(config: dict[str, Any], algo: str) -> dict[str, Any]:
    cfg = dict(config)
    cfg["algo"] = algo
    if algo == "qlearn":
        cfg["save_q_table"] = True
    else:
        cfg["save_checkpoint"] = True
    return cfg


def _model_path(run_dir: Path, algo: str) -> Path:
    return run_dir / _MODEL_FILENAMES[algo]


def load_default_config(algo: str) -> dict[str, Any]:
    key = normalize_algo_key(algo)
    return dict(load_config(_CONFIG_PATHS[key]))


def train_algorithm(
    algo: str,
    config: dict[str, Any],
    seed: int,
    runs_root: str | Path = "runs/ui",
    exp_suffix: str | None = None,
) -> dict[str, Any]:
    key = normalize_algo_key(algo)
    cfg = _ensure_artifact_saving(config, algo=key)

    exp_id = make_exp_id(suffix=exp_suffix) if exp_suffix else make_exp_id()
    exp_dir = ensure_dir(Path(runs_root) / key / exp_id)
    run_dir = ensure_dir(exp_dir / f"seed_{int(seed)}")

    cfg["seed"] = int(seed)
    save_config(cfg, run_dir / "config.yaml")

    trainer = _TRAINERS[key]
    summary = trainer(config=cfg, seed=int(seed), run_dir=run_dir)
    summary = dict(summary)
    summary["algo"] = key
    summary["exp_dir"] = str(exp_dir)
    summary["run_dir"] = str(run_dir)
    summary["model_path"] = str(_model_path(run_dir, key))
    return summary


def list_ui_runs(runs_root: str | Path = "runs/ui", algo: str | None = None) -> list[RunInfo]:
    root = Path(runs_root)
    if not root.exists():
        return []

    target_algo = normalize_algo_key(algo) if algo else None
    run_infos: list[RunInfo] = []

    for algo_dir in root.iterdir():
        if not algo_dir.is_dir():
            continue

        algo_key = algo_dir.name
        if algo_key not in ALGO_KEYS:
            continue
        if target_algo and algo_key != target_algo:
            continue

        for exp_dir in sorted(algo_dir.iterdir()):
            if not exp_dir.is_dir():
                continue
            for run_dir in sorted(exp_dir.iterdir()):
                if not run_dir.is_dir():
                    continue

                metrics_path = run_dir / "metrics.csv"
                config_path = run_dir / "config.yaml"
                model_path = _model_path(run_dir, algo_key)

                has_relevant_files = (
                    metrics_path.exists() or config_path.exists() or model_path.exists()
                )
                if not has_relevant_files:
                    continue

                seed = None
                if run_dir.name.startswith("seed_"):
                    try:
                        seed = int(run_dir.name.split("_", maxsplit=1)[1])
                    except (IndexError, ValueError):
                        seed = None

                run_infos.append(
                    RunInfo(
                        algo=algo_key,
                        run_dir=run_dir,
                        exp_dir=exp_dir,
                        seed=seed,
                        metrics_path=metrics_path if metrics_path.exists() else None,
                        config_path=config_path if config_path.exists() else None,
                        model_path=model_path if model_path.exists() else None,
                        created_at=run_dir.stat().st_mtime,
                    )
                )

    run_infos.sort(key=lambda item: item.created_at, reverse=True)
    return run_infos


def format_run_label(run: RunInfo, runs_root: str | Path = "runs/ui") -> str:
    try:
        rel_path = run.run_dir.relative_to(Path(runs_root))
        location = str(rel_path)
    except ValueError:
        location = str(run.run_dir)

    seed_part = f"seed={run.seed}" if run.seed is not None else "seed=?"
    return f"{ALGO_LABELS[run.algo]} | {seed_part} | {location}"


def load_policy(run_dir: str | Path) -> LoadedPolicy:
    run_path = Path(run_dir)
    config_path = run_path / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing run config: {config_path}")

    config = dict(load_config(config_path))
    algo = normalize_algo_key(str(config.get("algo", _infer_algo_from_run_dir(run_path))))
    env_id = str(config.get("env_id", "CartPole-v1"))
    seed = int(config.get("seed", 0))

    if algo == "qlearn":
        q_table_path = run_path / "q_table.npy"
        if not q_table_path.exists():
            raise FileNotFoundError(f"Missing Q-table artifact: {q_table_path}")
        q_table = np.load(q_table_path)

        env = make_env(seed=seed, env_id=env_id)
        try:
            discretizer = _build_cartpole_discretizer(env=env, config=config)
        finally:
            env.close()

        return LoadedPolicy(
            algo=algo,
            env_id=env_id,
            config=config,
            model=q_table,
            discretizer=discretizer,
            device=None,
        )

    device = _device_from_config(config)
    env = make_env(seed=seed, env_id=env_id)
    try:
        obs_dim = int(env.observation_space.shape[0])
        n_actions = int(env.action_space.n)
    finally:
        env.close()

    if algo == "reinforce":
        activation = _activation_from_name(str(config.get("activation", "tanh")))
        net = MLP(
            in_dim=obs_dim,
            out_dim=n_actions,
            hidden_sizes=tuple(config.get("hidden_sizes", (128, 128))),
            activation=activation,
        ).to(device)
        model_path = run_path / "policy.pt"
    else:
        net = MLP(
            in_dim=obs_dim,
            out_dim=n_actions,
            hidden_sizes=tuple(config.get("hidden_sizes", (128, 128))),
            activation=nn.ReLU,
        ).to(device)
        model_path = run_path / "q_net.pt"

    if not model_path.exists():
        raise FileNotFoundError(f"Missing checkpoint artifact: {model_path}")

    state_dict = torch.load(model_path, map_location=device)
    net.load_state_dict(state_dict)
    net.eval()

    return LoadedPolicy(
        algo=algo,
        env_id=env_id,
        config=config,
        model=net,
        discretizer=None,
        device=device,
    )


def evaluate_policy(policy: LoadedPolicy, n_episodes: int, seed: int) -> dict[str, Any]:
    env = make_env(seed=seed, env_id=policy.env_id)
    try:
        if policy.algo == "qlearn":
            mean_return, std_return, returns = evaluate_qlearn_greedy(
                env=env,
                q_table=np.asarray(policy.model, dtype=np.float32),
                discretizer=policy.discretizer,
                n_episodes=n_episodes,
                seed=seed,
            )
        elif policy.algo == "reinforce":
            mean_return, std_return, returns = evaluate_reinforce_greedy(
                env=env,
                policy=policy.model,
                n_episodes=n_episodes,
                seed=seed,
            )
        else:
            mean_return, std_return, returns = evaluate_dqn_greedy(
                env=env,
                q_net=policy.model,
                n_episodes=n_episodes,
                seed=seed,
            )
    finally:
        env.close()

    return {
        "algo": policy.algo,
        "seed": int(seed),
        "episodes": int(n_episodes),
        "mean_return": float(mean_return),
        "std_return": float(std_return),
        "returns": np.asarray(returns, dtype=np.float32),
    }


def rollout_policy(policy: LoadedPolicy, seed: int, max_steps: int = 500) -> dict[str, Any]:
    env = make_env(seed=seed, env_id=policy.env_id)
    try:
        obs, _ = env.reset(seed=seed)
        states: list[np.ndarray] = [np.asarray(obs, dtype=np.float32)]
        actions: list[int] = []
        rewards: list[float] = []

        done = False
        step_count = 0
        while not done and step_count < int(max_steps):
            action = policy.act(obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)

            actions.append(int(action))
            rewards.append(float(reward))
            states.append(np.asarray(next_obs, dtype=np.float32))

            obs = next_obs
            step_count += 1
    finally:
        env.close()

    return {
        "seed": int(seed),
        "states": np.asarray(states, dtype=np.float32),
        "actions": np.asarray(actions, dtype=np.int64),
        "rewards": np.asarray(rewards, dtype=np.float32),
        "episode_return": float(np.sum(rewards, dtype=np.float32)),
        "episode_length": int(len(actions)),
    }
