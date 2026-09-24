"""Objective-independent scenario construction for the CCED task."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from util.cced_vpe import load_cced_constraints
from util.constraint_only_data import CONDITION_BOUNDS, ConstraintOnlyDataset


def _bounded_simplex_point(
    p_min: np.ndarray,
    p_max: np.ndarray,
    total: float,
    rng: np.random.Generator,
    steps: int,
) -> np.ndarray:
    residual = float(total - p_min.sum())
    capacity = float((p_max - p_min).sum())
    if residual < -1e-9 or residual > capacity + 1e-9:
        raise ValueError("CCED requested total is outside aggregate generator bounds")
    point = p_min + (residual / capacity) * (p_max - p_min)
    for _ in range(int(steps)):
        direction = rng.normal(size=len(point))
        direction -= direction.mean()
        # Avoid a BLAS call in this tight scalar loop. Some OpenBLAS builds
        # have shown native crashes after thousands of length-10 norm calls.
        length = float(np.sqrt(np.dot(direction, direction)))
        if length <= np.finfo(np.float64).eps:
            continue
        direction /= length
        lower, upper = -np.inf, np.inf
        positive = direction > 1e-14
        negative = direction < -1e-14
        if np.any(positive):
            lower = max(lower, float(np.max((p_min[positive] - point[positive]) / direction[positive])))
            upper = min(upper, float(np.min((p_max[positive] - point[positive]) / direction[positive])))
        if np.any(negative):
            lower = max(lower, float(np.max((p_max[negative] - point[negative]) / direction[negative])))
            upper = min(upper, float(np.min((p_min[negative] - point[negative]) / direction[negative])))
        if np.isfinite(lower) and np.isfinite(upper) and lower <= upper:
            point = point + rng.uniform(lower, upper) * direction
    if not np.isclose(point.sum(), total, atol=1e-7):
        raise RuntimeError("CCED hit-and-run failed to preserve total generation")
    return np.clip(point, p_min, p_max)


def _threshold_for_success_count(sorted_wind: np.ndarray, success_count: int) -> float:
    count = len(sorted_wind)
    if not 1 <= int(success_count) < count:
        raise ValueError("CCED success count must be in [1, scenario_count)")
    split = count - int(success_count)
    return 0.5 * float(sorted_wind[split - 1] + sorted_wind[split])


def generate_cced_constraint_only(config: dict[str, Any]) -> ConstraintOnlyDataset:
    constraints = load_cced_constraints(Path(config["constraint_config"]))
    quota = int(config["quota_per_bin"])
    max_candidates = int(config["max_candidates"])
    scenario_count = int(config["scenario_count"])
    validation_count = int(config["validation_scenario_count"])
    steps = int(config["hit_and_run_steps"])
    if min(quota, max_candidates, scenario_count, validation_count, steps) <= 0:
        raise ValueError("CCED generation budgets must be positive")
    label_rng = np.random.default_rng(int(config["scenario_seed"]))
    validation_rng = np.random.default_rng(int(config["validation_seed"]))
    proposal_rng = np.random.default_rng(int(config["seed"]))
    label_wind = constraints.wind_rated_mw * label_rng.beta(
        constraints.wind_alpha, constraints.wind_beta, size=scenario_count
    )
    validation_wind = constraints.wind_rated_mw * validation_rng.beta(
        constraints.wind_alpha, constraints.wind_beta, size=validation_count
    )
    sorted_wind = np.sort(label_wind)
    retained = np.zeros(4, dtype=np.int64)
    normalized: list[np.ndarray] = []
    physical_out: list[np.ndarray] = []
    conditions: list[float] = []
    validation_conditions: list[float] = []
    proposal_ids: list[int] = []
    draw_indices: list[int] = []
    target_counts: list[int] = []
    generated = 0

    while np.any(retained < quota) and generated < max_candidates:
        bin_id = int(proposal_rng.integers(0, 4))
        generated += 1
        if retained[bin_id] >= quota:
            continue
        low = int(np.ceil(CONDITION_BOUNDS[bin_id] * scenario_count))
        high_probability = CONDITION_BOUNDS[bin_id + 1]
        high = (
            scenario_count - 1
            if bin_id == 3
            else int(np.ceil(high_probability * scenario_count)) - 1
        )
        target_count = int(proposal_rng.integers(low, high + 1))
        threshold = _threshold_for_success_count(sorted_wind, target_count)
        total = constraints.demand_mw - threshold
        try:
            physical = _bounded_simplex_point(
                constraints.p_min,
                constraints.p_max,
                total,
                proposal_rng,
                steps,
            )
        except ValueError:
            continue
        decision = constraints.pad_normalized(
            constraints.physical_to_normalized(physical)
        )
        label_condition = float(
            constraints.empirical_condition(decision[None, :], label_wind)[0]
        )
        if not CONDITION_BOUNDS[bin_id] <= label_condition <= CONDITION_BOUNDS[bin_id + 1]:
            continue
        if bin_id < 3 and label_condition >= CONDITION_BOUNDS[bin_id + 1]:
            continue
        validation_condition = float(
            constraints.empirical_condition(decision[None, :], validation_wind)[0]
        )
        normalized.append(decision)
        physical_out.append(physical)
        conditions.append(label_condition)
        validation_conditions.append(validation_condition)
        proposal_ids.append(bin_id)
        draw_indices.append(generated - 1)
        target_counts.append(target_count)
        retained[bin_id] += 1

    if np.any(retained < quota):
        raise RuntimeError(
            "failed to fill CCED condition quotas: "
            f"retained={retained.tolist()}, generated={generated}"
        )
    x = np.stack(normalized)
    condition = np.asarray(conditions, dtype=np.float64)
    validation_condition = np.asarray(validation_conditions, dtype=np.float64)
    proposal_id = np.asarray(proposal_ids, dtype=np.int64)
    draw_index = np.asarray(draw_indices, dtype=np.int64)
    order = np.argsort(draw_index)
    return ConstraintOnlyDataset(
        x=x[order],
        condition=condition[order],
        validation_condition=validation_condition[order],
        proposal_id=proposal_id[order],
        draw_index=draw_index[order],
        extra_arrays={
            "physical_generation_mw": np.stack(physical_out)[order],
            "target_success_count": np.asarray(target_counts, dtype=np.int64)[order],
            "label_wind_scenarios_mw": label_wind,
            "validation_wind_scenarios_mw": validation_wind,
        },
        diagnostics={
            "generated": generated,
            "retained": len(x),
            "retained_by_bin": retained.tolist(),
            "retained_yield": len(x) / generated,
            "scenario_count": scenario_count,
            "validation_scenario_count": validation_count,
        },
    )


def _empirical_condition_from_sorted_wind(
    total_generation: np.ndarray,
    *,
    demand_mw: float,
    sorted_wind: np.ndarray,
) -> np.ndarray:
    total = np.asarray(total_generation, dtype=np.float64).reshape(-1)
    threshold = float(demand_mw) - total
    first_success = np.searchsorted(sorted_wind, threshold, side="left")
    return (len(sorted_wind) - first_success) / float(len(sorted_wind))


def generate_cced_multi_rho_reference(
    config: dict[str, Any],
) -> ConstraintOnlyDataset:
    """Generate unbinned multi-risk CCED data from a uniform bounded reference."""
    constraints = load_cced_constraints(Path(config["constraint_config"]))
    num_samples = int(config["num_samples"])
    risk_levels = np.asarray(config["risk_levels"], dtype=np.float64)
    batch_size = int(config["candidate_batch_size"])
    max_candidates = int(config["max_candidates"])
    scenario_count = int(config["scenario_count"])
    validation_count = int(config["validation_scenario_count"])
    if min(
        num_samples,
        batch_size,
        max_candidates,
        scenario_count,
        validation_count,
    ) <= 0:
        raise ValueError("CCED multi-risk generation budgets must be positive")
    if (
        risk_levels.ndim != 1
        or len(risk_levels) == 0
        or not np.all(np.isfinite(risk_levels))
        or np.any(risk_levels <= 0.0)
        or np.any(risk_levels >= 1.0)
        or len(np.unique(risk_levels)) != len(risk_levels)
    ):
        raise ValueError("CCED risk levels must be distinct finite values in (0,1)")
    if config.get("base_distribution") != "uniform_generator_box":
        raise ValueError("CCED multi-risk generation requires uniform_generator_box")

    label_rng = np.random.default_rng(int(config["scenario_seed"]))
    validation_rng = np.random.default_rng(int(config["validation_seed"]))
    proposal_rng = np.random.default_rng(int(config["seed"]))
    label_wind = constraints.wind_rated_mw * label_rng.beta(
        constraints.wind_alpha,
        constraints.wind_beta,
        size=scenario_count,
    )
    validation_wind = constraints.wind_rated_mw * validation_rng.beta(
        constraints.wind_alpha,
        constraints.wind_beta,
        size=validation_count,
    )
    sorted_label = np.sort(label_wind)
    sorted_validation = np.sort(validation_wind)
    proposed_by_rho = np.zeros(len(risk_levels), dtype=np.int64)
    accepted_by_rho = np.zeros(len(risk_levels), dtype=np.int64)
    x_parts: list[np.ndarray] = []
    physical_parts: list[np.ndarray] = []
    target_parts: list[np.ndarray] = []
    rho_parts: list[np.ndarray] = []
    label_parts: list[np.ndarray] = []
    validation_parts: list[np.ndarray] = []
    exact_parts: list[np.ndarray] = []
    id_parts: list[np.ndarray] = []
    draw_parts: list[np.ndarray] = []
    generated = 0
    retained = 0

    while retained < num_samples and generated < max_candidates:
        count = min(batch_size, max_candidates - generated)
        risk_id = proposal_rng.integers(0, len(risk_levels), size=count)
        proposed_by_rho += np.bincount(risk_id, minlength=len(risk_levels))
        physical = proposal_rng.uniform(
            constraints.p_min,
            constraints.p_max,
            size=(count, constraints.dimension),
        )
        total = physical.sum(axis=1)
        label_condition = _empirical_condition_from_sorted_wind(
            total,
            demand_mw=constraints.demand_mw,
            sorted_wind=sorted_label,
        )
        validation_condition = _empirical_condition_from_sorted_wind(
            total,
            demand_mw=constraints.demand_mw,
            sorted_wind=sorted_validation,
        )
        target_condition = 1.0 - risk_levels[risk_id]
        accepted = np.flatnonzero(
            (label_condition >= target_condition)
            & (validation_condition >= target_condition)
        )
        accepted = accepted[: num_samples - retained]
        if len(accepted):
            accepted_ids = risk_id[accepted]
            normalized = constraints.pad_normalized(
                constraints.physical_to_normalized(physical[accepted])
            )
            exact_condition = constraints.exact_condition(normalized)
            accepted_by_rho += np.bincount(
                accepted_ids,
                minlength=len(risk_levels),
            )
            x_parts.append(normalized)
            physical_parts.append(physical[accepted])
            target_parts.append(target_condition[accepted])
            rho_parts.append(risk_levels[accepted_ids])
            label_parts.append(label_condition[accepted])
            validation_parts.append(validation_condition[accepted])
            exact_parts.append(exact_condition)
            id_parts.append(accepted_ids.astype(np.int64))
            draw_parts.append(generated + accepted)
            retained += len(accepted)
        generated += count

    if retained < num_samples:
        raise RuntimeError(
            f"CCED multi-risk rejection retained {retained}/{num_samples} "
            f"after {generated} proposals"
        )
    x = np.concatenate(x_parts)
    physical = np.concatenate(physical_parts)
    target_condition = np.concatenate(target_parts)
    target_rho = np.concatenate(rho_parts)
    label_condition = np.concatenate(label_parts)
    validation_condition = np.concatenate(validation_parts)
    exact_condition = np.concatenate(exact_parts)
    proposal_id = np.concatenate(id_parts)
    draw_index = np.concatenate(draw_parts).astype(np.int64)
    acceptance_by_rho = np.divide(
        accepted_by_rho,
        proposed_by_rho,
        out=np.zeros(len(risk_levels), dtype=np.float64),
        where=proposed_by_rho > 0,
    )
    log_base_density = -float(np.log(constraints.span).sum())
    return ConstraintOnlyDataset(
        x=x,
        condition=target_condition,
        validation_condition=validation_condition,
        proposal_id=proposal_id,
        draw_index=draw_index,
        extra_arrays={
            "physical_generation_mw": physical,
            "target_rho": target_rho,
            "target_condition": target_condition.copy(),
            "actual_condition": label_condition,
            "label_condition": label_condition.copy(),
            "exact_condition": exact_condition,
            "label_wind_scenarios_mw": label_wind,
            "validation_wind_scenarios_mw": validation_wind,
            "log_base_density": np.full(num_samples, log_base_density),
            "sample_weight": np.ones(num_samples, dtype=np.float64),
        },
        diagnostics={
            "method": "multi-risk rejection from uniform generator box",
            "base_distribution": "uniform_generator_box",
            "risk_levels": risk_levels.tolist(),
            "generated": generated,
            "retained": num_samples,
            "acceptance_rate": float(num_samples / generated),
            "proposed_by_rho": proposed_by_rho.tolist(),
            "accepted_by_rho": accepted_by_rho.tolist(),
            "acceptance_rate_by_rho": acceptance_by_rho.tolist(),
            "scenario_count": scenario_count,
            "validation_scenario_count": validation_count,
        },
    )


def generate_cced_continuous_relaxed_rejection(
    config: dict[str, Any],
) -> ConstraintOnlyDataset:
    """Independent continuous-risk proposals with target-minus-delta rejection."""
    constraints = load_cced_constraints(Path(config["constraint_config"]))
    num_samples = int(config["num_samples"])
    batch_size = int(config["candidate_batch_size"])
    max_candidates = int(config["max_candidates"])
    scenario_count = int(config["scenario_count"])
    validation_count = int(config["validation_scenario_count"])
    rho_min, rho_max = float(config["rho_min"]), float(config["rho_max"])
    delta_lab, delta_val = float(config["delta_lab"]), float(config["delta_val"])
    if min(num_samples, batch_size, max_candidates, scenario_count, validation_count) <= 0:
        raise ValueError("CCED relaxed-rejection budgets must be positive")
    if not 0.0 <= rho_min < rho_max < 1.0 or min(delta_lab, delta_val) < 0.0:
        raise ValueError("CCED relaxed-rejection risk range or deltas are invalid")
    if config.get("base_distribution") != "uniform_generator_box":
        raise ValueError("CCED relaxed rejection requires uniform_generator_box")
    label_rng = np.random.default_rng(int(config["scenario_seed"]))
    validation_rng = np.random.default_rng(int(config["validation_seed"]))
    proposal_rng = np.random.default_rng(int(config["seed"]))
    label_wind = constraints.wind_rated_mw * label_rng.beta(
        constraints.wind_alpha, constraints.wind_beta, size=scenario_count
    )
    validation_wind = constraints.wind_rated_mw * validation_rng.beta(
        constraints.wind_alpha, constraints.wind_beta, size=validation_count
    )
    sorted_label, sorted_validation = np.sort(label_wind), np.sort(validation_wind)
    parts: dict[str, list[np.ndarray]] = {
        name: [] for name in ("x", "physical", "target_rho", "target_condition", "label", "validation", "exact", "draw")
    }
    generated = retained = 0
    while retained < num_samples and generated < max_candidates:
        count = min(batch_size, max_candidates-generated)
        target_rho = proposal_rng.uniform(rho_min, rho_max, size=count)
        physical = proposal_rng.uniform(constraints.p_min, constraints.p_max, size=(count, constraints.dimension))
        total = physical.sum(axis=1)
        label = _empirical_condition_from_sorted_wind(total, demand_mw=constraints.demand_mw, sorted_wind=sorted_label)
        validation = _empirical_condition_from_sorted_wind(total, demand_mw=constraints.demand_mw, sorted_wind=sorted_validation)
        target = 1.0-target_rho
        accepted = np.flatnonzero((label >= target-delta_lab) & (validation >= target-delta_val))
        accepted = accepted[:num_samples-retained]
        if len(accepted):
            normalized = constraints.pad_normalized(constraints.physical_to_normalized(physical[accepted]))
            parts["x"].append(normalized); parts["physical"].append(physical[accepted])
            parts["target_rho"].append(target_rho[accepted]); parts["target_condition"].append(target[accepted])
            parts["label"].append(label[accepted]); parts["validation"].append(validation[accepted])
            parts["exact"].append(constraints.exact_condition(normalized)); parts["draw"].append(generated+accepted)
            retained += len(accepted)
        generated += count
    if retained < num_samples:
        raise RuntimeError(f"CCED relaxed rejection retained {retained}/{num_samples} after {generated} proposals")
    merged = {name: np.concatenate(values) for name, values in parts.items()}
    width = float(config["density_bin_width"]); bins = int(round((rho_max-rho_min)/width))
    risk_bin = np.minimum(((merged["target_rho"]-rho_min)/width).astype(np.int64), bins-1)
    return ConstraintOnlyDataset(
        x=merged["x"], condition=merged["target_condition"], validation_condition=merged["validation"],
        proposal_id=risk_bin, draw_index=merged["draw"].astype(np.int64),
        extra_arrays={"physical_generation_mw":merged["physical"], "target_rho":merged["target_rho"],
            "target_condition":merged["target_condition"].copy(), "actual_condition":merged["label"],
            "label_condition":merged["label"].copy(), "exact_condition":merged["exact"],
            "label_wind_scenarios_mw":label_wind, "validation_wind_scenarios_mw":validation_wind,
            "density_bin":risk_bin, "log_base_density":np.full(num_samples,-float(np.log(constraints.span).sum())),
            "sample_weight":np.ones(num_samples,dtype=np.float64)},
        diagnostics={"method":"continuous-risk relaxed rejection from uniform generator box",
            "base_distribution":"uniform_generator_box", "generated":generated, "retained":num_samples,
            "acceptance_rate":float(num_samples/generated), "rho_range":[rho_min,rho_max],
            "delta_lab":delta_lab, "delta_val":delta_val,
            "rho_histogram_counts":np.bincount(risk_bin,minlength=bins).tolist()},
    )


def generate_cced_continuous_risk(
    config: dict[str, Any],
) -> ConstraintOnlyDataset:
    """Generate objective-free CCED data with post-hoc continuous risk labels."""
    constraints = load_cced_constraints(Path(config["constraint_config"]))
    num_samples = int(config["num_samples"])
    batch_size = int(config["candidate_batch_size"])
    max_candidates = int(config["max_candidates"])
    scenario_count = int(config["scenario_count"])
    validation_count = int(config["validation_scenario_count"])
    rho_min = float(config["rho_min"])
    rho_max = float(config["rho_max"])
    density_bin_width = float(config["density_bin_width"])
    max_per_bin = int(config["max_samples_per_density_bin"])
    if min(num_samples, batch_size, max_candidates, scenario_count, validation_count) <= 0:
        raise ValueError("CCED continuous-risk generation budgets must be positive")
    if not 0.0 <= rho_min < rho_max < 1.0:
        raise ValueError("CCED continuous-risk range must lie in [0, 1)")
    if density_bin_width <= 0.0 or max_per_bin <= 0:
        raise ValueError("CCED continuous-risk density control must be positive")
    bin_count = int(round((rho_max - rho_min) / density_bin_width))
    if bin_count <= 0 or not np.isclose(
        rho_min + bin_count * density_bin_width,
        rho_max,
        atol=1e-12,
    ):
        raise ValueError("CCED density bins must exactly span the continuous-risk range")
    if num_samples > bin_count * max_per_bin:
        raise ValueError("continuous-risk density caps cannot hold num_samples")
    if config.get("base_distribution") != "uniform_generator_box":
        raise ValueError("CCED continuous-risk generation requires uniform_generator_box")

    label_rng = np.random.default_rng(int(config["scenario_seed"]))
    validation_rng = np.random.default_rng(int(config["validation_seed"]))
    proposal_rng = np.random.default_rng(int(config["seed"]))
    label_wind = constraints.wind_rated_mw * label_rng.beta(
        constraints.wind_alpha,
        constraints.wind_beta,
        size=scenario_count,
    )

    validation_wind = constraints.wind_rated_mw * validation_rng.beta(
        constraints.wind_alpha,
        constraints.wind_beta,
        size=validation_count,
    )
    sorted_label = np.sort(label_wind)
    sorted_validation = np.sort(validation_wind)
    density_counts = np.zeros(bin_count, dtype=np.int64)
    x_parts: list[np.ndarray] = []
    physical_parts: list[np.ndarray] = []
    rho_parts: list[np.ndarray] = []
    validation_rho_parts: list[np.ndarray] = []
    exact_rho_parts: list[np.ndarray] = []
    density_bin_parts: list[np.ndarray] = []
    draw_parts: list[np.ndarray] = []
    generated = 0
    retained = 0

    while retained < num_samples and generated < max_candidates:
        count = min(batch_size, max_candidates - generated)
        physical = proposal_rng.uniform(
            constraints.p_min,
            constraints.p_max,
            size=(count, constraints.dimension),
        )
        total = physical.sum(axis=1)
        label_condition = _empirical_condition_from_sorted_wind(
            total,
            demand_mw=constraints.demand_mw,
            sorted_wind=sorted_label,
        )
        rho = 1.0 - label_condition
        validation_condition = _empirical_condition_from_sorted_wind(
            total,
            demand_mw=constraints.demand_mw,
            sorted_wind=sorted_validation,
        )
        validation_rho = 1.0 - validation_condition
        candidate_bins = np.minimum(
            ((rho - rho_min) / density_bin_width).astype(np.int64),
            bin_count - 1,
        )
        valid = (rho >= rho_min) & (rho <= rho_max)
        selected: list[int] = []
        for index in np.flatnonzero(valid):
            density_bin = int(candidate_bins[index])
            if density_counts[density_bin] >= max_per_bin:
                continue
            selected.append(int(index))
            density_counts[density_bin] += 1
            if retained + len(selected) >= num_samples:
                break
        if selected:
            accepted = np.asarray(selected, dtype=np.int64)
            normalized = constraints.pad_normalized(
                constraints.physical_to_normalized(physical[accepted])
            )
            exact_condition = constraints.exact_condition(normalized)
            x_parts.append(normalized)
            physical_parts.append(physical[accepted])
            rho_parts.append(rho[accepted])
            validation_rho_parts.append(validation_rho[accepted])
            exact_rho_parts.append(1.0 - exact_condition)
            density_bin_parts.append(candidate_bins[accepted])
            draw_parts.append(generated + accepted)
            retained += len(accepted)
        generated += count

    if retained < num_samples:
        raise RuntimeError(
            f"CCED continuous-risk rejection retained {retained}/{num_samples} "
            f"after {generated} proposals"
        )
    x = np.concatenate(x_parts)
    physical = np.concatenate(physical_parts)
    rho = np.concatenate(rho_parts)
    validation_rho = np.concatenate(validation_rho_parts)
    exact_rho = np.concatenate(exact_rho_parts)
    density_bin = np.concatenate(density_bin_parts).astype(np.int64)
    draw_index = np.concatenate(draw_parts).astype(np.int64)
    return ConstraintOnlyDataset(
        x=x,
        condition=1.0 - rho,
        validation_condition=1.0 - validation_rho,
        proposal_id=np.zeros(num_samples, dtype=np.int64),
        draw_index=draw_index,
        extra_arrays={
            "rho": rho.copy(),
            "validation_rho": validation_rho,
            "exact_rho": exact_rho,
            "satisfaction_condition": 1.0 - rho,
            "validation_satisfaction_condition": 1.0 - validation_rho,
            "density_bin": density_bin,
            "physical_generation_mw": physical,
            "label_wind_scenarios_mw": label_wind,
            "validation_wind_scenarios_mw": validation_wind,
            "sample_weight": np.ones(num_samples, dtype=np.float64),
        },
        diagnostics={
            "method": "continuous post-hoc risk rejection from uniform generator box",
            "base_distribution": "uniform_generator_box",
            "generated": generated,
            "retained": num_samples,
            "acceptance_rate": float(num_samples / generated),
            "rho_range": [rho_min, rho_max],
            "density_bin_width": density_bin_width,
            "max_samples_per_density_bin": max_per_bin,
            "rho_histogram_counts": density_counts.tolist(),
        },
    )


def generate_cced_constraint_shell_continuous_risk(
    config: dict[str, Any],
) -> ConstraintOnlyDataset:
    """Sample empirical-risk shells and bounded-simplex allocations without objectives."""
    constraints = load_cced_constraints(Path(config["constraint_config"]))
    num_samples, scenario_count = int(config["num_samples"]), int(config["scenario_count"])
    validation_count, steps = int(config["validation_scenario_count"]), int(config["hit_and_run_steps"])
    rho_min, rho_max = float(config["rho_min"]), float(config["rho_max"])
    width = float(config["density_bin_width"])
    if min(num_samples, scenario_count, validation_count, steps) <= 0 or not 0.0 <= rho_min < rho_max < 1.0:
        raise ValueError("CCED constraint-shell configuration is invalid")
    label_rng = np.random.default_rng(int(config["scenario_seed"]))
    validation_rng = np.random.default_rng(int(config["validation_seed"]))
    proposal_rng = np.random.default_rng(int(config["seed"]))
    label_wind = constraints.wind_rated_mw * label_rng.beta(constraints.wind_alpha, constraints.wind_beta, size=scenario_count)
    validation_wind = constraints.wind_rated_mw * validation_rng.beta(constraints.wind_alpha, constraints.wind_beta, size=validation_count)
    sorted_label = np.sort(label_wind)
    bins = int(round((rho_max-rho_min)/width))
    seed_sampling = str(config.get("seed_sampling", "iid_uniform"))
    if seed_sampling == "stratified_uniform":
        if num_samples % bins:
            raise ValueError("stratified shell sampling requires equal per-bin counts")
        per_bin = num_samples // bins
        edges = np.linspace(rho_min, rho_max, bins + 1)
        rho_seed = np.concatenate(
            [
                proposal_rng.uniform(edges[index], edges[index + 1], size=per_bin)
                for index in range(bins)
            ]
        )
        rho_seed = rho_seed[proposal_rng.permutation(num_samples)]
    elif seed_sampling == "iid_uniform":
        rho_seed = proposal_rng.uniform(rho_min, rho_max, size=num_samples)
    else:
        raise ValueError("unknown constraint-shell seed_sampling")
    physical = np.empty((num_samples, constraints.dimension), dtype=np.float64)
    for index, value in enumerate(rho_seed):
        quantile_index = min(int(np.floor(value * scenario_count)), scenario_count - 1)
        total = constraints.demand_mw - float(sorted_label[quantile_index])
        physical[index] = _bounded_simplex_point(constraints.p_min, constraints.p_max, total, proposal_rng, steps)
    total = physical.sum(axis=1)
    condition = _empirical_condition_from_sorted_wind(total, demand_mw=constraints.demand_mw, sorted_wind=sorted_label)
    rho = 1.0 - condition
    validation_condition = _empirical_condition_from_sorted_wind(total, demand_mw=constraints.demand_mw, sorted_wind=np.sort(validation_wind))
    validation_rho = 1.0 - validation_condition
    normalized = constraints.pad_normalized(constraints.physical_to_normalized(physical))
    density_bin = np.minimum(((rho-rho_min)/width).astype(np.int64), bins-1)
    exact_rho = 1.0-constraints.exact_condition(normalized)
    shell_error = np.abs(rho-rho_seed)
    ref_exact_error = np.abs(rho-exact_rho)
    exact_mae_limit = config.get("rho_exact_mae_limit")
    if exact_mae_limit is not None and float(ref_exact_error.mean()) > float(exact_mae_limit):
        raise ValueError("constraint-shell reference/exact risk MAE exceeds limit")
    return ConstraintOnlyDataset(
        x=normalized, condition=condition, validation_condition=validation_condition,
        proposal_id=density_bin.copy(), draw_index=np.arange(num_samples, dtype=np.int64),
        extra_arrays={"rho":rho, "rho_seed":rho_seed, "validation_rho":validation_rho,
            "exact_rho":exact_rho, "shell_error":shell_error, "ref_exact_error":ref_exact_error,
            "satisfaction_condition":condition.copy(), "validation_satisfaction_condition":validation_condition.copy(),
            "density_bin":density_bin, "physical_generation_mw":physical,
            "label_wind_scenarios_mw":label_wind, "validation_wind_scenarios_mw":validation_wind,
            "sample_weight":np.ones(num_samples, dtype=np.float64)},
        diagnostics={"method":"constraint-shell bounded-simplex hit-and-run", "base_distribution":"constraint_shell_bounded_simplex",
            "generated":num_samples, "retained":num_samples, "acceptance_rate":1.0,
            "rho_range":[rho_min,rho_max], "hit_and_run_steps":steps,
            "seed_sampling":seed_sampling, "samples_per_seed_bin":num_samples//bins if seed_sampling == "stratified_uniform" else None,
            "shell_error_max":float(shell_error.max()), "rho_exact_mae":float(ref_exact_error.mean()),
            "rho_histogram_counts":np.bincount(density_bin,minlength=bins).tolist()},
    )
