"""Solver-free condition-balanced waveform training-data generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from util.constraint_only_data import CONDITION_BOUNDS, condition_bin_indices


class ConditionOracle(Protocol):
    dimension: int
    num_users: int

    def constraint_violation_counts(
        self,
        x: np.ndarray,
        scenarios: np.ndarray,
        candidate_chunk_size: int = 128,
    ) -> np.ndarray: ...


@dataclass(frozen=True)
class ProposalComponent:
    center_scale: float
    std: float
    weight: float

    def __post_init__(self) -> None:
        if self.center_scale <= 0.0:
            raise ValueError("center_scale must be positive")
        if self.std <= 0.0:
            raise ValueError("proposal std must be positive")
        if self.weight <= 0.0:
            raise ValueError("proposal weight must be positive")


@dataclass(frozen=True)
class ProposalMixture:
    means: np.ndarray
    stds: np.ndarray
    weights: np.ndarray
    components: tuple[ProposalComponent, ...]

    def __post_init__(self) -> None:
        means = np.asarray(self.means, dtype=np.float64)
        stds = np.asarray(self.stds, dtype=np.float64)
        weights = np.asarray(self.weights, dtype=np.float64)
        if means.ndim != 2:
            raise ValueError("proposal means must be a matrix")
        if stds.shape != (len(means),) or weights.shape != (len(means),):
            raise ValueError("proposal stds/weights must match component count")
        if not np.all(np.isfinite(means)):
            raise ValueError("proposal means must be finite")
        if not np.all(np.isfinite(stds)) or np.any(stds <= 0.0):
            raise ValueError("proposal stds must be finite and positive")
        if not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
            raise ValueError("proposal weights must be finite and positive")
        weights = weights / weights.sum()
        object.__setattr__(self, "means", means.copy())
        object.__setattr__(self, "stds", stds.copy())
        object.__setattr__(self, "weights", weights)

    @classmethod
    def from_config(
        cls,
        component_config: list[dict[str, float]],
        nominal_channels: np.ndarray,
        gamma: float,
        noise_std: float,
    ) -> "ProposalMixture":
        channels = np.asarray(nominal_channels, dtype=np.float64)
        if channels.ndim != 2 or np.linalg.matrix_rank(channels) < len(channels):
            raise ValueError("nominal channel matrix must have full row rank")
        base = (
            np.sqrt(float(gamma))
            * float(noise_std)
            * np.linalg.pinv(channels).T
        ).reshape(-1)
        components = tuple(
            ProposalComponent(
                center_scale=float(row["center_scale"]),
                std=float(row["std"]),
                weight=float(row["weight"]),
            )
            for row in component_config
        )
        if not components:
            raise ValueError("at least one proposal component is required")
        means = np.stack([row.center_scale * base for row in components])
        return cls(
            means=means,
            stds=np.asarray([row.std for row in components]),
            weights=np.asarray([row.weight for row in components]),
            components=components,
        )

    @property
    def dimension(self) -> int:
        return self.means.shape[1]

    @property
    def num_components(self) -> int:
        return len(self.means)

    def sample(
        self,
        rng: np.random.Generator,
        count: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        if count <= 0:
            raise ValueError("count must be positive")
        component_ids = rng.choice(
            self.num_components,
            size=count,
            p=self.weights,
        )
        noise = rng.normal(size=(count, self.dimension))
        values = self.means[component_ids] + self.stds[component_ids, None] * noise
        return values, component_ids.astype(np.int64)


@dataclass
class ProposalDataset:
    x: np.ndarray
    condition: np.ndarray
    component_ids: np.ndarray
    filter_violation_counts: np.ndarray
    label_violation_counts: np.ndarray
    validation_violation_counts: np.ndarray
    diagnostics: dict[str, Any]


def generate_condition_balanced_dataset(
    *,
    problem: ConditionOracle,
    mixture: ProposalMixture,
    filter_scenarios: np.ndarray,
    label_scenarios: np.ndarray,
    validation_scenarios: np.ndarray,
    rng: np.random.Generator,
    quota_per_bin: int,
    batch_size: int,
    max_candidates: int,
    filter_floor: float,
    candidate_chunk_size: int = 128,
) -> ProposalDataset:
    if quota_per_bin <= 0 or batch_size <= 0 or max_candidates <= 0:
        raise ValueError("quota, batch size, and max candidates must be positive")
    if mixture.dimension != problem.dimension:
        raise ValueError("proposal and problem dimensions differ")
    if not 0.0 <= filter_floor < CONDITION_BOUNDS[-1]:
        raise ValueError("filter_floor must lie in [0.0, 1.0)")

    reservoirs: list[list[np.ndarray]] = [[] for _ in range(4)]
    condition_parts: list[list[np.ndarray]] = [[] for _ in range(4)]
    component_parts: list[list[np.ndarray]] = [[] for _ in range(4)]
    filter_count_parts: list[list[np.ndarray]] = [[] for _ in range(4)]
    label_count_parts: list[list[np.ndarray]] = [[] for _ in range(4)]
    draw_index_parts: list[list[np.ndarray]] = [[] for _ in range(4)]
    retained_by_bin = np.zeros(4, dtype=np.int64)
    accepted_before_truncation = np.zeros(4, dtype=np.int64)
    component_bin_yield = np.zeros((mixture.num_components, 4), dtype=np.int64)
    component_draws = np.zeros(mixture.num_components, dtype=np.int64)
    generated = 0
    filter_passed = 0
    label_eligible = 0

    while np.any(retained_by_bin < quota_per_bin) and generated < max_candidates:
        count = min(batch_size, max_candidates - generated)
        candidates, component_ids = mixture.sample(rng, count)
        component_draws += np.bincount(
            component_ids, minlength=mixture.num_components
        )
        filter_counts = problem.constraint_violation_counts(
            candidates,
            filter_scenarios,
            candidate_chunk_size=candidate_chunk_size,
        )
        filter_condition = 1.0 - filter_counts.max(axis=1) / len(filter_scenarios)
        filter_mask = filter_condition >= filter_floor
        filter_passed += int(filter_mask.sum())
        filtered_indices = np.flatnonzero(filter_mask)
        if len(filtered_indices):
            filtered = candidates[filtered_indices]
            filtered_components = component_ids[filtered_indices]
            label_counts = problem.constraint_violation_counts(
                filtered,
                label_scenarios,
                candidate_chunk_size=candidate_chunk_size,
            )
            condition = 1.0 - label_counts.max(axis=1) / len(label_scenarios)
            bin_ids = condition_bin_indices(condition)
            label_eligible += int(np.sum(bin_ids >= 0))
            for bin_id in range(4):
                local = np.flatnonzero(bin_ids == bin_id)
                accepted_before_truncation[bin_id] += len(local)
                if len(local):
                    component_bin_yield[:, bin_id] += np.bincount(
                        filtered_components[local],
                        minlength=mixture.num_components,
                    )
                needed = quota_per_bin - retained_by_bin[bin_id]
                chosen = local[: max(needed, 0)]
                if len(chosen):
                    original = filtered_indices[chosen]
                    reservoirs[bin_id].append(filtered[chosen])
                    condition_parts[bin_id].append(condition[chosen])
                    component_parts[bin_id].append(filtered_components[chosen])
                    filter_count_parts[bin_id].append(filter_counts[original])
                    label_count_parts[bin_id].append(label_counts[chosen])
                    draw_index_parts[bin_id].append(generated + original)
                    retained_by_bin[bin_id] += len(chosen)
        generated += count

    if np.any(retained_by_bin < quota_per_bin):
        raise RuntimeError(
            "failed to fill condition quotas: "
            f"retained={retained_by_bin.tolist()}, generated={generated}"
        )

    x = np.concatenate([np.concatenate(parts) for parts in reservoirs])
    condition = np.concatenate(
        [np.concatenate(parts) for parts in condition_parts]
    )
    component_ids = np.concatenate(
        [np.concatenate(parts) for parts in component_parts]
    )
    filter_counts = np.concatenate(
        [np.concatenate(parts) for parts in filter_count_parts]
    )
    label_counts = np.concatenate(
        [np.concatenate(parts) for parts in label_count_parts]
    )
    draw_indices = np.concatenate(
        [np.concatenate(parts) for parts in draw_index_parts]
    )
    order = np.argsort(draw_indices)
    x = x[order]
    condition = condition[order]
    component_ids = component_ids[order]
    filter_counts = filter_counts[order]
    label_counts = label_counts[order]
    validation_counts = problem.constraint_violation_counts(
        x,
        validation_scenarios,
        candidate_chunk_size=candidate_chunk_size,
    )
    return ProposalDataset(
        x=x,
        condition=condition,
        component_ids=component_ids,
        filter_violation_counts=filter_counts,
        label_violation_counts=label_counts,
        validation_violation_counts=validation_counts,
        diagnostics={
            "generated": generated,
            "filter_passed": filter_passed,
            "label_eligible": label_eligible,
            "retained": len(x),
            "retained_by_bin": retained_by_bin.tolist(),
            "accepted_before_truncation_by_bin": (
                accepted_before_truncation.tolist()
            ),
            "component_draws": component_draws.tolist(),
            "component_bin_yield": component_bin_yield.tolist(),
            "filter_acceptance_rate": filter_passed / generated,
            "retained_yield": len(x) / generated,
        },
    )
