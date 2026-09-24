"""Small tensor utilities used by diffusion posterior processing."""

import torch


def dynamic_thresholding(values: torch.Tensor, quantile: float = 0.95) -> torch.Tensor:
    scale = torch.quantile(values.abs(), quantile)
    return torch.clamp(values * scale, -1.0, 1.0)
