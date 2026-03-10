from __future__ import annotations

import copy
from collections.abc import Sequence

import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_sizes: Sequence[int] = (128, 128),
        activation: type[nn.Module] | nn.Module = nn.ReLU,
    ) -> None:
        super().__init__()

        layers: list[nn.Module] = []
        last_dim = int(in_dim)

        for hidden_dim in hidden_sizes:
            layers.append(nn.Linear(last_dim, int(hidden_dim)))
            layers.append(self._make_activation(activation))
            last_dim = int(hidden_dim)

        layers.append(nn.Linear(last_dim, int(out_dim)))
        self.net = nn.Sequential(*layers)

    @staticmethod
    def _make_activation(activation: type[nn.Module] | nn.Module) -> nn.Module:
        if isinstance(activation, nn.Module):
            return copy.deepcopy(activation)
        return activation()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
