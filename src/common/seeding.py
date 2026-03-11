from __future__ import annotations

import os
import random
from importlib import import_module

import gymnasium as gym
import numpy as np


def _maybe_import_torch():
    try:
        return import_module("torch")
    except Exception:  # noqa: BLE001
        return None


def set_seed(seed: int) -> None:
    """Set deterministic seeds for Python, NumPy, and PyTorch."""
    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)
    np.random.seed(seed)

    torch = _maybe_import_torch()
    if torch is None:
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(True, warn_only=True)

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def make_env(seed: int, env_id: str = "CartPole-v1") -> gym.Env:
    """Create and seed an environment for reproducible runs."""
    env = gym.make(env_id)
    env.reset(seed=seed)

    if hasattr(env.action_space, "seed"):
        env.action_space.seed(seed)
    if hasattr(env.observation_space, "seed"):
        env.observation_space.seed(seed)

    return env
