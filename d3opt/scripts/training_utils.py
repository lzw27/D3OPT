"""Shared diffusion-training operations."""

from __future__ import annotations

from pathlib import Path

import torch


def linear_alpha_bar(steps: int, beta_start: float, beta_end: float) -> torch.Tensor:
    betas = torch.linspace(beta_start, beta_end, steps, dtype=torch.float64)
    return torch.cumprod(1.0 - betas, dim=0)


def training_loss(
    model: torch.nn.Module,
    x0: torch.Tensor,
    condition: torch.Tensor,
    timestep: torch.Tensor,
    noise: torch.Tensor,
    alpha_bar: torch.Tensor,
) -> torch.Tensor:
    selected = alpha_bar.to(device=x0.device, dtype=x0.dtype)[timestep]
    shape = (len(x0),) + (1,) * (x0.ndim - 1)
    noised = selected.sqrt().view(shape) * x0
    noised += (1.0 - selected).sqrt().view(shape) * noise
    prediction = model(
        noised.contiguous(),
        timestep.float(),
        classes=condition.float().contiguous(),
    )
    if prediction.shape != noise.shape:
        raise ValueError(
            f"model prediction shape {prediction.shape} differs from noise {noise.shape}"
        )
    return (prediction - noise).square().flatten(1).sum(1).mean()


def sample_training_indices(
    *,
    num_examples: int,
    batch_size: int,
    strategy: str,
    generator: torch.Generator,
    condition_pools: list[torch.Tensor] | None,
) -> torch.Tensor:
    if num_examples <= 0 or batch_size <= 0:
        raise ValueError("num_examples and batch_size must be positive")
    if strategy == "uniform":
        return torch.randint(num_examples, (batch_size,), generator=generator)
    if strategy != "condition_balanced":
        raise ValueError(f"unsupported sampling_strategy {strategy!r}")
    if batch_size % 4:
        raise ValueError("condition-balanced batch_size must be divisible by four")
    if condition_pools is None or len(condition_pools) != 4:
        raise ValueError("condition-balanced sampling requires four pools")
    if any(len(pool) == 0 for pool in condition_pools):
        raise ValueError("every condition bin must contain training samples")
    per_bin = batch_size // 4
    indices = torch.cat(
        [
            pool[
                torch.randint(
                    len(pool),
                    (per_bin,),
                    generator=generator,
                )
            ]
            for pool in condition_pools
        ]
    )
    return indices[torch.randperm(batch_size, generator=generator)]


def save_inference_checkpoint(model: torch.nn.Module, path: Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save([model.state_dict()], temporary)
    temporary.replace(destination)
