from __future__ import annotations

from typing import List

import torch
import torch.nn as nn


class SGDBaselineMLP(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, depth: int, hidden_width: int) -> None:
        super().__init__()
        if depth < 3:
            raise ValueError("depth must be >= 3")

        dims: List[int] = [input_dim] + [hidden_width] * (depth - 2) + [num_classes]
        layers: List[nn.Module] = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1], bias=False))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
