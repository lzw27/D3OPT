"""Task registry for the public D3Opt training release."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TaskSpec:
    name: str
    family: str
    model_kwargs: dict[str, object]
    sample_shape: tuple[int, ...]
    data_generation_config: Path
    condition_bounds: tuple[float, ...] = (0.80, 0.85, 0.90, 0.95, 1.00)


def _vector_model(dimension: int, groups: int) -> dict[str, object]:
    return {
        "dim": dimension,
        "resnet_block_groups": groups,
        "conditional": True,
        "conditional_dim": 1,
        "input_dim": 2,
        "add_mlp": False,
    }


TASKS = {
    "linear_n8": TaskSpec(
        name="linear_n8",
        family="gaussian_linear",
        model_kwargs=_vector_model(8, 4),
        sample_shape=(1, 1, 1, 8),
        data_generation_config=Path(
            "configs/data_generation/constraint_only/linear_n8.yaml"
        ),
    ),
    "cced_vpe_10": TaskSpec(
        name="cced_vpe_10",
        family="cced_vpe",
        model_kwargs=_vector_model(16, 8),
        sample_shape=(1, 1, 1, 16),
        data_generation_config=Path(
            "configs/data_generation/constraint_only/"
            "cced_vpe_10_continuous_relaxed_rejection.yaml"
        ),
    ),
    "waveform_16_3": TaskSpec(
        name="waveform_16_3",
        family="waveform",
        model_kwargs={
            "dim": 16,
            "resnet_block_groups": 8,
            "conditional": True,
            "conditional_dim": 1,
            "input_dim": 1,
            "add_mlp": False,
        },
        sample_shape=(1, 3, 1, 16),
        data_generation_config=Path(
            "configs/data_generation/constraint_only/waveform_16_3.yaml"
        ),
    ),
}
