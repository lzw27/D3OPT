"""Analytic constraint-only generation for Gaussian linear tasks."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import norm

from util.constraint_only_data import (
    CONDITION_BOUNDS,
    ConstraintOnlyDataset,
    condition_bin_indices,
)


def _analytic_condition(x: np.ndarray) -> np.ndarray:
    values = np.atleast_2d(np.asarray(x, dtype=np.float64))
    lengths = np.linalg.norm(values, axis=1)
    ratios = np.divide(
        values.sum(axis=1) + 1.0,
        lengths,
        out=np.full(len(values), np.inf),
        where=lengths > 0.0,
    )
    return norm.cdf(ratios)


def generate_linear_constraint_only(config: dict[str, Any]) -> ConstraintOnlyDataset:
    dimension = int(config["dimension"])
    quota = int(config["quota_per_bin"])
    batch_size = int(config["candidate_batch_size"])
    max_candidates = int(config["max_candidates"])
    max_scale = float(config.get("max_scale", np.inf))
    if dimension <= 0 or quota <= 0 or batch_size <= 0 or max_candidates <= 0:
        raise ValueError("linear generation dimensions and budgets must be positive")
    rng = np.random.default_rng(int(config["seed"]))
    x_parts: list[np.ndarray] = []
    condition_parts: list[np.ndarray] = []
    target_parts: list[np.ndarray] = []
    direction_parts: list[np.ndarray] = []
    scale_parts: list[np.ndarray] = []
    draw_parts: list[np.ndarray] = []
    generated = 0
    retained = np.zeros(4, dtype=np.int64)

    while np.any(retained < quota) and generated < max_candidates:
        count = min(batch_size, max_candidates - generated)
        target_bins = rng.integers(0, 4, size=count)
        lows = CONDITION_BOUNDS[target_bins] + 1e-6
        highs = CONDITION_BOUNDS[target_bins + 1] - 1e-6
        targets = rng.uniform(lows, highs)
        directions = rng.normal(size=(count, dimension))
        direction_norms = np.linalg.norm(directions, axis=1)
        valid_norm = direction_norms > np.finfo(np.float64).eps
        directions[valid_norm] /= direction_norms[valid_norm, None]
        denominators = norm.ppf(targets) - directions.sum(axis=1)
        valid = valid_norm & np.isfinite(denominators) & (denominators > 1e-10)
        indices = np.flatnonzero(valid)
        if len(indices):
            scales = 1.0 / denominators[indices]
            scale_valid = scales <= max_scale
            indices = indices[scale_valid]
            scales = scales[scale_valid]
        if len(indices):
            candidates = directions[indices] * scales[:, None]
            conditions = _analytic_condition(candidates)
            actual_bins = condition_bin_indices(conditions)
            requested_bins = target_bins[indices]
            for bin_id in range(4):
                needed = quota - retained[bin_id]
                local = np.flatnonzero(
                    (requested_bins == bin_id) & (actual_bins == bin_id)
                )[: max(needed, 0)]
                if len(local):
                    accepted = indices[local]
                    x_parts.append(candidates[local])
                    condition_parts.append(conditions[local])
                    target_parts.append(targets[accepted])
                    direction_parts.append(directions[accepted])
                    scale_parts.append(scales[local])
                    draw_parts.append(generated + accepted)
                    retained[bin_id] += len(local)
        generated += count

    if np.any(retained < quota):
        raise RuntimeError(
            "failed to fill linear condition quotas: "
            f"retained={retained.tolist()}, generated={generated}"
        )
    x = np.concatenate(x_parts)
    condition = np.concatenate(condition_parts)
    target = np.concatenate(target_parts)
    directions = np.concatenate(direction_parts)
    scales = np.concatenate(scale_parts)
    draw_index = np.concatenate(draw_parts).astype(np.int64)
    order = np.argsort(draw_index)
    x = x[order]
    condition = condition[order]
    target = target[order]
    directions = directions[order]
    scales = scales[order]
    draw_index = draw_index[order]
    return ConstraintOnlyDataset(
        x=x,
        condition=condition,
        validation_condition=_analytic_condition(x),
        proposal_id=condition_bin_indices(target),
        draw_index=draw_index,
        extra_arrays={
            "target_condition": target,
            "direction": directions,
            "scale": scales,
            "analytic_probability": condition.copy(),
        },
        diagnostics={
            "generated": generated,
            "retained": len(x),
            "retained_by_bin": retained.tolist(),
            "retained_yield": len(x) / generated,
        },
    )


def generate_linear_multi_rho_reference(
    config: dict[str, Any],
) -> ConstraintOnlyDataset:
    dimension = int(config["dimension"])
    num_samples = int(config["num_samples"])
    batch_size = int(config["candidate_batch_size"])
    max_candidates = int(config["max_candidates"])
    risk_levels = np.asarray(config["risk_levels"], dtype=np.float64)
    base_distribution = str(config["base_distribution"])
    base_scale = float(config["base_scale"])
    if dimension <= 0 or num_samples <= 0 or batch_size <= 0:
        raise ValueError("linear multi-risk generation counts must be positive")
    if max_candidates < num_samples:
        raise ValueError("max_candidates must be at least num_samples")
    if (
        risk_levels.ndim != 1
        or len(risk_levels) == 0
        or not np.all(np.isfinite(risk_levels))
        or np.any(risk_levels <= 0.0)
        or np.any(risk_levels >= 1.0)
    ):
        raise ValueError("risk_levels must be finite values in (0, 1)")
    if base_distribution != "isotropic_gaussian" or not np.isfinite(base_scale) or base_scale <= 0.0:
        raise ValueError("linear unbounded domain requires a positive isotropic Gaussian base")

    rng = np.random.default_rng(int(config["seed"]))
    x_parts=[]; target_parts=[]; rho_parts=[]; actual_parts=[]; id_parts=[]; draw_parts=[]
    generated = 0
    proposed_by_rho = np.zeros(len(risk_levels), dtype=np.int64)
    accepted_by_rho = np.zeros(len(risk_levels), dtype=np.int64)
    while sum(len(part) for part in x_parts) < num_samples and generated < max_candidates:
        count = min(batch_size, max_candidates - generated)
        risk_id = rng.integers(0, len(risk_levels), size=count)
        proposed_by_rho += np.bincount(risk_id, minlength=len(risk_levels))
        candidates = base_scale * rng.normal(size=(count, dimension))
        actual = _analytic_condition(candidates)
        target = 1.0 - risk_levels[risk_id]
        accepted = np.flatnonzero(actual >= target)
        current = sum(len(part) for part in x_parts)
        accepted = accepted[: max(0, num_samples - current)]
        if len(accepted):
            accepted_ids = risk_id[accepted]
            accepted_by_rho += np.bincount(
                accepted_ids,
                minlength=len(risk_levels),
            )
            x_parts.append(candidates[accepted])
            target_parts.append(target[accepted])
            rho_parts.append(risk_levels[accepted_ids])
            actual_parts.append(actual[accepted])
            id_parts.append(accepted_ids)
            draw_parts.append(generated + accepted)
        generated += count
    retained = sum(len(part) for part in x_parts)
    if retained < num_samples:
        raise RuntimeError(
            f"linear multi-risk rejection sampling retained {retained}/{num_samples} "
            f"after {generated} proposals"
        )
    x = np.concatenate(x_parts)
    target_condition = np.concatenate(target_parts)
    target_rho = np.concatenate(rho_parts)
    actual_condition = np.concatenate(actual_parts)
    proposal_id = np.concatenate(id_parts).astype(np.int64)
    draw_index = np.concatenate(draw_parts).astype(np.int64)
    log_base_density = (
        -0.5 * np.square(x / base_scale).sum(axis=1)
        - dimension * np.log(base_scale)
        - 0.5 * dimension * np.log(2.0 * np.pi)
    )
    acceptance_by_rho = np.divide(
        accepted_by_rho,
        proposed_by_rho,
        out=np.zeros(len(risk_levels), dtype=np.float64),
        where=proposed_by_rho > 0,
    )
    return ConstraintOnlyDataset(
        x=x,
        condition=target_condition,
        validation_condition=actual_condition.copy(),
        proposal_id=proposal_id,
        draw_index=draw_index,
        extra_arrays={
            "target_rho": target_rho,
            "target_condition": target_condition.copy(),
            "actual_condition": actual_condition,
            "analytic_probability": actual_condition.copy(),
            "log_base_density": log_base_density,
            "sample_weight": np.ones(num_samples, dtype=np.float64),
        },
        diagnostics={
            "method": "multi-risk exact rejection from known reference distribution",
            "base_distribution": base_distribution,
            "base_scale": base_scale,
            "risk_levels": risk_levels.tolist(),
            "generated": generated,
            "retained": num_samples,
            "acceptance_rate": float(num_samples / generated),
            "proposed_by_rho": proposed_by_rho.tolist(),
            "accepted_by_rho": accepted_by_rho.tolist(),
            "acceptance_rate_by_rho": acceptance_by_rho.tolist(),
        },
    )


def linear_objective_diagnostics(x: np.ndarray) -> dict[str, float]:
    values = np.atleast_2d(np.asarray(x, dtype=np.float64))
    objective = 0.5 * np.square(values).sum(axis=1) + values.sum(axis=1)
    return {
        "objective_min": float(objective.min()),
        "objective_mean": float(objective.mean()),
        "objective_max": float(objective.max()),
    }
