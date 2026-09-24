"""Shared data contract for constraint-only generators."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


CONDITION_BOUNDS = np.asarray([0.80, 0.85, 0.90, 0.95, 1.00])


@dataclass
class ConstraintOnlyDataset:
    x: np.ndarray
    condition: np.ndarray
    validation_condition: np.ndarray
    proposal_id: np.ndarray
    draw_index: np.ndarray
    extra_arrays: dict[str, np.ndarray] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _validated_condition_bounds(bounds: np.ndarray) -> np.ndarray:
    values = np.asarray(bounds, dtype=np.float64)
    if values.shape != (5,) or not np.all(np.isfinite(values)) or np.any(np.diff(values) <= 0.0):
        raise ValueError("condition bounds must contain five strictly increasing finite values")
    return values


def condition_bin_indices(
    condition: np.ndarray,
    *,
    bounds: np.ndarray = CONDITION_BOUNDS,
) -> np.ndarray:
    values = np.asarray(condition, dtype=np.float64)
    edges = _validated_condition_bounds(bounds)
    bins = np.searchsorted(edges[1:-1], values, side="right")
    valid = (values >= edges[0]) & (values <= edges[-1])
    return np.where(valid, bins, -1).astype(np.int64)


def same_or_adjacent_bin_rate(
    label: np.ndarray,
    validation: np.ndarray,
    *,
    condition_bounds: np.ndarray = CONDITION_BOUNDS,
) -> float:
    label_bins = condition_bin_indices(label, bounds=condition_bounds)
    validation_bins = condition_bin_indices(validation, bounds=condition_bounds)
    if label_bins.shape != validation_bins.shape or label_bins.size == 0:
        raise ValueError("label and validation conditions must have the same nonempty shape")
    valid = (label_bins >= 0) & (validation_bins >= 0)
    return float(np.mean(valid & (np.abs(label_bins - validation_bins) <= 1)))


def validate_constraint_only_dataset(
    dataset: ConstraintOnlyDataset,
    *,
    quota_per_bin: int,
    validation_mae_limit: float,
    adjacent_rate_limit: float,
    condition_bounds: np.ndarray = CONDITION_BOUNDS,
) -> dict[str, Any]:
    if quota_per_bin <= 0:
        raise ValueError("quota_per_bin must be positive")
    x = np.asarray(dataset.x, dtype=np.float64)
    condition = np.asarray(dataset.condition, dtype=np.float64)
    validation = np.asarray(dataset.validation_condition, dtype=np.float64)
    proposal_id = np.asarray(dataset.proposal_id)
    draw_index = np.asarray(dataset.draw_index)
    if x.ndim != 2 or condition.ndim != 1 or validation.ndim != 1:
        raise ValueError("dataset decisions and conditions have invalid shapes")
    count = len(x)
    if any(len(values) != count for values in (condition, validation, proposal_id, draw_index)):
        raise ValueError("dataset arrays must have matching lengths")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(condition)) or not np.all(
        np.isfinite(validation)
    ):
        raise ValueError("dataset decisions and conditions must be finite")
    bins = condition_bin_indices(condition, bounds=condition_bounds)
    counts = np.bincount(bins[bins >= 0], minlength=4)
    expected = [int(quota_per_bin)] * 4
    if np.any(bins < 0) or counts.tolist() != expected:
        raise ValueError(
            f"condition quotas differ: expected={expected}, actual={counts.tolist()}"
        )
    mae = float(np.mean(np.abs(condition - validation)))
    adjacent = same_or_adjacent_bin_rate(
        condition,
        validation,
        condition_bounds=condition_bounds,
    )
    if mae > float(validation_mae_limit) or adjacent < float(adjacent_rate_limit):
        raise ValueError(
            "validation stability gate failed: "
            f"mae={mae}, adjacent_rate={adjacent}"
        )
    for name, values in dataset.extra_arrays.items():
        array = np.asarray(values)
        if array.ndim > 0 and len(array) == count and not np.all(np.isfinite(array)):
            raise ValueError(f"dataset extra array {name} must be finite")
    return {
        "num_samples": count,
        "condition_bin_counts": counts.tolist(),
        "condition_min": float(condition.min()),
        "condition_max": float(condition.max()),
        "validation_condition_min": float(validation.min()),
        "validation_condition_max": float(validation.max()),
        "validation_mae": mae,
        "same_or_adjacent_rate": adjacent,
    }


def validate_unbinned_feasible_dataset(
    dataset: ConstraintOnlyDataset,
    *,
    expected_count: int,
    feasibility_threshold: float,
    validation_mae_limit: float,
) -> dict[str, Any]:
    if expected_count <= 0:
        raise ValueError("expected_count must be positive")
    if not 0.0 <= float(feasibility_threshold) <= 1.0:
        raise ValueError("feasibility_threshold must lie in [0, 1]")
    x = np.asarray(dataset.x, dtype=np.float64)
    condition = np.asarray(dataset.condition, dtype=np.float64)
    validation = np.asarray(dataset.validation_condition, dtype=np.float64)
    proposal_id = np.asarray(dataset.proposal_id)
    draw_index = np.asarray(dataset.draw_index)
    if x.ndim != 2 or condition.ndim != 1 or validation.ndim != 1:
        raise ValueError("dataset decisions and conditions have invalid shapes")
    if len(x) != int(expected_count):
        raise ValueError(
            f"expected {expected_count} unbinned samples, received {len(x)}"
        )
    if any(
        len(values) != len(x)
        for values in (condition, validation, proposal_id, draw_index)
    ):
        raise ValueError("dataset arrays must have matching lengths")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(condition)) or not np.all(
        np.isfinite(validation)
    ):
        raise ValueError("dataset decisions and conditions must be finite")
    threshold = float(feasibility_threshold)
    if np.any(condition < threshold) or np.any(validation < threshold):
        raise ValueError(
            "unbinned feasibility gate failed: "
            f"label_min={condition.min()}, validation_min={validation.min()}"
        )
    mae = float(np.mean(np.abs(condition - validation)))
    if mae > float(validation_mae_limit):
        raise ValueError(
            f"unbinned validation stability gate failed: mae={mae}"
        )
    for name, values in dataset.extra_arrays.items():
        array = np.asarray(values)
        if array.ndim > 0 and len(array) == len(x) and not np.all(np.isfinite(array)):
            raise ValueError(f"dataset extra array {name} must be finite")
    return {
        "num_samples": len(x),
        "feasibility_threshold": threshold,
        "condition_min": float(condition.min()),
        "condition_max": float(condition.max()),
        "condition_mean": float(condition.mean()),
        "condition_median": float(np.median(condition)),
        "validation_condition_min": float(validation.min()),
        "validation_condition_max": float(validation.max()),
        "validation_mae": mae,
    }


def validate_multi_risk_dataset(
    dataset: ConstraintOnlyDataset,
    *,
    expected_count: int,
    risk_levels: np.ndarray,
    tolerance: float = 1e-12,
) -> dict[str, Any]:
    x = np.asarray(dataset.x, dtype=np.float64)
    target = np.asarray(dataset.condition, dtype=np.float64)
    validation = np.asarray(dataset.validation_condition, dtype=np.float64)
    target_rho = np.asarray(dataset.extra_arrays.get("target_rho"), dtype=np.float64)
    target_condition = np.asarray(
        dataset.extra_arrays.get("target_condition"), dtype=np.float64
    )
    actual = np.asarray(dataset.extra_arrays.get("actual_condition"), dtype=np.float64)
    levels = np.asarray(risk_levels, dtype=np.float64)
    if x.ndim != 2 or len(x) != int(expected_count):
        raise ValueError("multi-risk dataset has an unexpected decision shape or count")
    arrays = (
        target,
        validation,
        target_rho,
        target_condition,
        actual,
        np.asarray(dataset.proposal_id),
        np.asarray(dataset.draw_index),
    )
    if any(values.shape != (len(x),) for values in arrays):
        raise ValueError("multi-risk dataset arrays must be aligned vectors")
    if not np.all(np.isfinite(x)) or any(not np.all(np.isfinite(values)) for values in arrays[:5]):
        raise ValueError("multi-risk dataset values must be finite")
    if not np.allclose(target, target_condition, atol=tolerance, rtol=0.0):
        raise ValueError("training condition must equal target_condition")
    if not np.allclose(target_condition, 1.0 - target_rho, atol=tolerance, rtol=0.0):
        raise ValueError("target condition and target rho disagree")
    if np.any(actual < target_condition - tolerance) or np.any(
        validation < target_condition - tolerance
    ):
        raise ValueError("multi-risk dataset contains target-infeasible samples")
    matched = np.isclose(target_rho[:, None], levels[None, :], atol=tolerance, rtol=0.0)
    if np.any(matched.sum(axis=1) != 1):
        raise ValueError("multi-risk dataset contains an unregistered risk level")
    counts = matched.sum(axis=0).astype(int)
    return {
        "num_samples": len(x),
        "risk_levels": levels.tolist(),
        "sample_counts_by_rho": counts.tolist(),
        "target_condition_min": float(target_condition.min()),
        "target_condition_max": float(target_condition.max()),
        "actual_condition_min": float(actual.min()),
        "actual_condition_mean": float(actual.mean()),
        "actual_condition_max": float(actual.max()),
        "minimum_feasibility_slack": float((actual - target_condition).min()),
    }


def validate_continuous_risk_dataset(
    dataset: ConstraintOnlyDataset,
    *,
    expected_count: int,
    rho_min: float,
    rho_max: float,
    density_bin_width: float,
    max_samples_per_density_bin: int,
    rho_validation_mae_limit: float,
    rho_validation_rmse_limit: float,
    rho_validation_correlation_min: float,
) -> dict[str, Any]:
    """Validate post-hoc continuous risk labels without target-risk semantics."""
    condition = np.asarray(dataset.condition, dtype=np.float64)
    validation_condition = np.asarray(
        dataset.validation_condition, dtype=np.float64
    )
    if len(condition) != int(expected_count) or validation_condition.shape != condition.shape:
        raise ValueError("continuous-risk dataset count or validation shape mismatch")
    if not 0.0 <= float(rho_min) < float(rho_max) < 1.0:
        raise ValueError("continuous-risk range must lie in [0, 1)")
    if density_bin_width <= 0.0 or max_samples_per_density_bin <= 0:
        raise ValueError("continuous-risk density control values must be positive")
    if not np.all(np.isfinite(condition)) or not np.all(
        np.isfinite(validation_condition)
    ):
        raise ValueError("continuous-risk labels must be finite")
    tolerance = 1e-12
    if np.any(condition < -tolerance) or np.any(condition > 1.0 + tolerance):
        raise ValueError("continuous-risk satisfaction labels lie outside [0, 1]")
    if np.any(validation_condition < -tolerance) or np.any(
        validation_condition > 1.0 + tolerance
    ):
        raise ValueError("continuous-risk validation labels lie outside [0, 1]")

    rho_field = np.asarray(dataset.extra_arrays.get("rho"), dtype=np.float64)
    validation_field = np.asarray(
        dataset.extra_arrays.get("validation_rho"), dtype=np.float64
    )
    satisfaction = np.asarray(
        dataset.extra_arrays.get("satisfaction_condition"), dtype=np.float64
    )
    if (
        rho_field.shape != condition.shape
        or validation_field.shape != condition.shape
        or satisfaction.shape != condition.shape
    ):
        raise ValueError("continuous-risk auxiliary labels are missing or misaligned")
    rho = rho_field
    validation_rho = validation_field
    if np.any(rho < float(rho_min) - tolerance) or np.any(
        rho > float(rho_max) + tolerance
    ):
        raise ValueError("continuous-risk rho lies outside the configured range")
    if not np.allclose(condition, 1.0 - rho, atol=tolerance, rtol=0.0):
        raise ValueError("training condition must equal 1 - rho")
    if not np.allclose(
        validation_condition, 1.0 - validation_rho, atol=tolerance, rtol=0.0
    ):
        raise ValueError("validation condition must equal 1 - validation_rho")
    if not np.allclose(satisfaction, condition, atol=tolerance, rtol=0.0):
        raise ValueError("satisfaction_condition must equal 1 - rho")
    if "target_rho" in dataset.extra_arrays or "target_condition" in dataset.extra_arrays:
        raise ValueError("continuous-risk data must not contain target-risk labels")

    bin_count = int(round((float(rho_max) - float(rho_min)) / density_bin_width))
    if bin_count <= 0 or not np.isclose(
        float(rho_min) + bin_count * density_bin_width,
        float(rho_max),
        atol=tolerance,
    ):
        raise ValueError("continuous-risk density bins must exactly span the range")
    density_bin = np.asarray(dataset.extra_arrays.get("density_bin"), dtype=np.int64)
    if density_bin.shape != rho.shape or np.any(density_bin < 0) or np.any(
        density_bin >= bin_count
    ):
        raise ValueError("continuous-risk density_bin is missing or invalid")
    inferred_bin = np.minimum(
        ((rho - float(rho_min)) / density_bin_width).astype(np.int64),
        bin_count - 1,
    )
    if not np.array_equal(density_bin, inferred_bin):
        raise ValueError("continuous-risk density_bin does not match rho")
    density_counts = np.bincount(density_bin, minlength=bin_count)
    if np.any(density_counts > int(max_samples_per_density_bin)):
        raise ValueError("continuous-risk density cap was exceeded")

    error = rho - validation_rho
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(np.square(error))))
    if np.std(rho) <= np.finfo(np.float64).eps or np.std(validation_rho) <= np.finfo(
        np.float64
    ).eps:
        raise ValueError("continuous-risk labels have undefined correlation")
    correlation = float(np.corrcoef(rho, validation_rho)[0, 1])
    if (
        mae > float(rho_validation_mae_limit)
        or rmse > float(rho_validation_rmse_limit)
        or correlation < float(rho_validation_correlation_min)
    ):
        raise ValueError(
            "continuous-risk validation failed: "
            f"mae={mae}, rmse={rmse}, correlation={correlation}"
        )

    result = {
        "num_samples": len(rho),
        "risk_label_mode": "posthoc_empirical",
        "rho_min": float(rho.min()),
        "rho_max": float(rho.max()),
        "rho_mean": float(rho.mean()),
        "rho_median": float(np.median(rho)),
        "rho_histogram_edges": np.linspace(
            rho_min, rho_max, bin_count + 1
        ).tolist(),
        "rho_histogram_counts": density_counts.tolist(),
        "rho_validation_mae": mae,
        "rho_validation_rmse": rmse,
        "rho_validation_correlation": correlation,
    }
    exact_rho = dataset.extra_arrays.get("exact_rho")
    if exact_rho is not None:
        exact = np.asarray(exact_rho, dtype=np.float64)
        if exact.shape != rho.shape or not np.all(np.isfinite(exact)):
            raise ValueError("continuous-risk exact_rho is missing or invalid")
        result["rho_exact_mae"] = float(np.mean(np.abs(rho - exact)))
    return result


def validate_continuous_relaxed_rejection_dataset(
    dataset: ConstraintOnlyDataset,
    *,
    expected_count: int,
    rho_min: float,
    rho_max: float,
    delta_lab: float,
    delta_val: float,
) -> dict[str, Any]:
    target = np.asarray(dataset.condition, dtype=np.float64)
    validation = np.asarray(dataset.validation_condition, dtype=np.float64)
    target_rho = np.asarray(dataset.extra_arrays.get("target_rho"), dtype=np.float64)
    target_field = np.asarray(dataset.extra_arrays.get("target_condition"), dtype=np.float64)
    label = np.asarray(dataset.extra_arrays.get("label_condition"), dtype=np.float64)
    count = int(expected_count)
    if any(values.shape != (count,) for values in (target, validation, target_rho, target_field, label)):
        raise ValueError("continuous relaxed-rejection arrays are misaligned")
    if not np.allclose(target, target_field) or not np.allclose(target, 1.0-target_rho):
        raise ValueError("continuous target risk and condition disagree")
    if np.any(target_rho < rho_min) or np.any(target_rho > rho_max):
        raise ValueError("continuous target risk lies outside configured range")
    if np.any(label < target-delta_lab-1e-12) or np.any(validation < target-delta_val-1e-12):
        raise ValueError("continuous relaxed-rejection acceptance rule was violated")
    return {
        "num_samples": count,
        "risk_label_mode": "continuous_target_risk",
        "target_rho_min": float(target_rho.min()),
        "target_rho_max": float(target_rho.max()),
        "target_rho_unique": int(len(np.unique(target_rho))),
        "minimum_label_slack_to_relaxed_threshold": float(np.min(label-(target-delta_lab))),
        "minimum_validation_slack_to_relaxed_threshold": float(np.min(validation-(target-delta_val))),
        "mean_label_minus_target_condition": float(np.mean(label-target)),
        "mean_validation_minus_target_condition": float(np.mean(validation-target)),
    }
