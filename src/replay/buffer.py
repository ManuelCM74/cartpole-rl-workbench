from __future__ import annotations

import numpy as np
import torch


class ReplayBuffer:
    """Uniform replay buffer for off-policy value-based methods."""

    def __init__(self, capacity: int, obs_dim: int, device: str = "cpu") -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")

        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.device = torch.device(device)

        self.states = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.next_states = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity,), dtype=np.int64)
        self.rewards = np.zeros((self.capacity,), dtype=np.float32)
        self.dones = np.zeros((self.capacity,), dtype=np.float32)

        self.ptr = 0
        self.size = 0

    def push(self, s, a, r, s_next, done) -> None:  # type: ignore[no-untyped-def]
        self.states[self.ptr] = np.asarray(s, dtype=np.float32)
        self.next_states[self.ptr] = np.asarray(s_next, dtype=np.float32)
        self.actions[self.ptr] = int(a)
        self.rewards[self.ptr] = float(r)
        self.dones[self.ptr] = float(done)

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self, batch_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.size == 0:
            raise ValueError("Cannot sample from an empty replay buffer.")

        idx = np.random.randint(0, self.size, size=int(batch_size))

        states = torch.from_numpy(self.states[idx]).to(self.device)
        actions = torch.from_numpy(self.actions[idx]).to(self.device)
        rewards = torch.from_numpy(self.rewards[idx]).to(self.device)
        next_states = torch.from_numpy(self.next_states[idx]).to(self.device)
        dones = torch.from_numpy(self.dones[idx]).to(self.device)

        return states, actions, rewards, next_states, dones

    def __len__(self) -> int:
        return self.size
