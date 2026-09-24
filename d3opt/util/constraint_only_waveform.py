"""Dynamic constraint-only generation for waveform tasks."""

from __future__ import annotations

from typing import Any

import numpy as np

from util.constraint_only_data import ConstraintOnlyDataset
from util.constraint_only_waveform_data import (
    ProposalMixture,
    generate_condition_balanced_dataset,
)
from util.matlab_rng import MatlabNormalRNG
from util.waveform_evaluation import WaveformProblem, split_scenarios


def generate_waveform_instance(config: dict[str, Any]) -> dict[str, np.ndarray]:
    antennas = int(config["num_antennas"])
    users = int(config["num_users"])
    scenario_count = int(config.get("scenario_count", 10_000))
    if antennas <= 0 or users <= 0 or scenario_count != 10_000:
        raise ValueError("waveform instance requires positive dimensions and 10000 scenarios")
    seed = int(config.get("instance_seed", 1))
    normal_rng = MatlabNormalRNG(seed)
    hbar = normal_rng.standard_normal((antennas, users), order="F")
    error_std = np.sqrt(float(config["channel_error_variance"]))
    scenario_rng = np.random.default_rng(
        [seed, int(config.get("scenario_seed_offset", 999_999))]
    )
    scenarios = hbar.T[None, :, :] + error_std * scenario_rng.normal(
        size=(scenario_count, users, antennas)
    )
    return {"hbar": hbar, "scenarios": scenarios.astype(np.float64)}


def zero_forcing_base(
    hbar: np.ndarray,
    *,
    gamma: float,
    noise_std: float,
) -> np.ndarray:
    nominal = np.asarray(hbar, dtype=np.float64)
    if nominal.ndim != 2:
        raise ValueError("hbar must have shape [antennas, users]")
    channels = nominal.T
    if np.linalg.matrix_rank(channels) < len(channels):
        raise ValueError("nominal channels must have full user row rank")
    return (
        np.sqrt(float(gamma))
        * float(noise_std)
        * np.linalg.pinv(channels).T
    ).reshape(-1)


def _waveform_condition(
    decision: np.ndarray,
    problem: WaveformProblem,
    scenarios: np.ndarray,
    candidate_chunk_size: int,
) -> float:
    counts = problem.constraint_violation_counts(
        np.asarray(decision, dtype=np.float64).reshape(1, -1),
        scenarios,
        candidate_chunk_size,
    )
    return float(1.0 - counts.max() / len(scenarios))


def calibrate_beam_scale(
    base: np.ndarray,
    problem: WaveformProblem,
    scenarios: np.ndarray,
    *,
    target_condition: float,
    bounds: tuple[float, float],
    iterations: int,
    candidate_chunk_size: int,
) -> float:
    lower, upper = map(float, bounds)
    if not 0.0 < lower < upper or iterations <= 0:
        raise ValueError("waveform scale search bounds or iterations are invalid")
    lower_condition = _waveform_condition(
        lower * base, problem, scenarios, candidate_chunk_size
    )
    upper_condition = _waveform_condition(
        upper * base, problem, scenarios, candidate_chunk_size
    )
    target = float(target_condition)
    if target <= lower_condition:
        return lower
    if target > upper_condition:
        raise RuntimeError(
            f"waveform target condition {target} exceeds reachable {upper_condition}"
        )
    for _ in range(int(iterations)):
        middle = 0.5 * (lower + upper)
        condition = _waveform_condition(
            middle * base,
            problem,
            scenarios,
            candidate_chunk_size,
        )
        if condition < target:
            lower = middle
        else:
            upper = middle
    return upper


def generate_waveform_constraint_only(
    config: dict[str, Any],
) -> ConstraintOnlyDataset:
    instance = generate_waveform_instance(config)
    scenarios = instance["scenarios"]
    filter_scenarios, label_scenarios, validation_scenarios = split_scenarios(
        scenarios
    )
    problem = WaveformProblem(
        num_antennas=int(config["num_antennas"]),
        num_users=int(config["num_users"]),
        rho=0.20,
        gamma=float(config["gamma"]),
        noise_std=float(config["noise_std"]),
    )
    chunk_size = int(config["candidate_chunk_size"])
    base = zero_forcing_base(
        instance["hbar"],
        gamma=problem.gamma,
        noise_std=problem.noise_std,
    )
    scale_bounds = tuple(float(value) for value in config["scale_bounds"])
    targets = (0.825, 0.875, 0.925, 0.975)
    scales = [
        calibrate_beam_scale(
            base,
            problem,
            filter_scenarios,
            target_condition=target,
            bounds=scale_bounds,
            iterations=int(config["scale_search_iterations"]),
            candidate_chunk_size=chunk_size,
        )
        for target in targets
    ]
    components = [
        {
            "center_scale": scale,
            "std": float(config["proposal_std"]),
            "weight": 0.25,
        }
        for scale in scales
    ]
    mixture = ProposalMixture.from_config(
        components,
        instance["hbar"].T,
        gamma=problem.gamma,
        noise_std=problem.noise_std,
    )
    proposal = generate_condition_balanced_dataset(
        problem=problem,
        mixture=mixture,
        filter_scenarios=filter_scenarios,
        label_scenarios=label_scenarios,
        validation_scenarios=validation_scenarios,
        rng=np.random.default_rng([int(config["seed"]), 701]),
        quota_per_bin=int(config["quota_per_bin"]),
        batch_size=int(config["candidate_batch_size"]),
        max_candidates=int(config["max_candidates"]),
        filter_floor=float(config["filter_floor"]),
        candidate_chunk_size=chunk_size,
    )
    validation_condition = 1.0 - proposal.validation_violation_counts.max(
        axis=1
    ) / len(validation_scenarios)
    return ConstraintOnlyDataset(
        x=proposal.x,
        condition=proposal.condition,
        validation_condition=validation_condition,
        proposal_id=proposal.component_ids,
        draw_index=np.arange(len(proposal.x), dtype=np.int64),
        extra_arrays={
            "filter_violation_counts": proposal.filter_violation_counts,
            "label_violation_counts": proposal.label_violation_counts,
            "validation_violation_counts": proposal.validation_violation_counts,
            "filter_scenarios": filter_scenarios,
            "label_scenarios": label_scenarios,
            "validation_scenarios": validation_scenarios,
            "scenarios": scenarios,
            "hbar": instance["hbar"],
            "proposal_means": mixture.means,
            "proposal_stds": mixture.stds,
            "proposal_weights": mixture.weights,
            "calibrated_scales": np.asarray(scales, dtype=np.float64),
        },
        diagnostics={
            **proposal.diagnostics,
            "calibrated_scales": scales,
            "target_conditions": list(targets),
        },
    )


def generate_waveform_multi_rho_reference(
    config: dict[str, Any],
) -> ConstraintOnlyDataset:
    instance = generate_waveform_instance(config)
    scenarios = instance["scenarios"]
    filter_scenarios, label_scenarios, validation_scenarios = split_scenarios(
        scenarios
    )
    problem = WaveformProblem(
        num_antennas=int(config["num_antennas"]),
        num_users=int(config["num_users"]),
        rho=max(float(value) for value in config["risk_levels"]),
        gamma=float(config["gamma"]),
        noise_std=float(config["noise_std"]),
    )
    dimension = problem.dimension
    num_samples = int(config["num_samples"])
    batch_size = int(config["candidate_batch_size"])
    max_candidates = int(config["max_candidates"])
    chunk_size = int(config["candidate_chunk_size"])
    risk_levels = np.asarray(config["risk_levels"], dtype=np.float64)
    base_distribution = str(config["base_distribution"])
    base_scale = float(config["base_scale"])
    if base_distribution != "isotropic_gaussian" or base_scale <= 0.0:
        raise ValueError("waveform unbounded domain requires an isotropic Gaussian base")
    if num_samples <= 0 or batch_size <= 0 or max_candidates < num_samples:
        raise ValueError("waveform multi-risk generation counts are invalid")

    rng = np.random.default_rng(int(config["seed"]))
    x_parts=[];rho_parts=[];target_parts=[];actual_parts=[];validation_parts=[]
    id_parts=[];draw_parts=[];filter_count_parts=[];label_count_parts=[];validation_count_parts=[]
    generated=0
    proposed_by_rho=np.zeros(len(risk_levels),dtype=np.int64)
    filter_by_rho=np.zeros(len(risk_levels),dtype=np.int64)
    label_by_rho=np.zeros(len(risk_levels),dtype=np.int64)
    accepted_by_rho=np.zeros(len(risk_levels),dtype=np.int64)
    retained=0
    while retained<num_samples and generated<max_candidates:
        count=min(batch_size,max_candidates-generated)
        risk_id=rng.integers(0,len(risk_levels),size=count)
        proposed_by_rho+=np.bincount(risk_id,minlength=len(risk_levels))
        candidates=base_scale*rng.normal(size=(count,dimension))
        target=1.0-risk_levels[risk_id]
        filter_counts=problem.constraint_violation_counts(
            candidates,filter_scenarios,candidate_chunk_size=chunk_size
        )
        filter_condition=1.0-filter_counts.max(axis=1)/len(filter_scenarios)
        filter_indices=np.flatnonzero(filter_condition>=target)
        if len(filter_indices):
            filter_by_rho+=np.bincount(
                risk_id[filter_indices],minlength=len(risk_levels)
            )
            label_counts=problem.constraint_violation_counts(
                candidates[filter_indices],label_scenarios,candidate_chunk_size=chunk_size
            )
            actual=1.0-label_counts.max(axis=1)/len(label_scenarios)
            label_local=np.flatnonzero(actual>=target[filter_indices])
            label_indices=filter_indices[label_local]
        else:
            label_counts=np.empty((0,problem.num_users),dtype=np.int64)
            actual=np.empty(0,dtype=np.float64)
            label_local=np.empty(0,dtype=np.int64)
            label_indices=np.empty(0,dtype=np.int64)
        if len(label_indices):
            label_by_rho+=np.bincount(
                risk_id[label_indices],minlength=len(risk_levels)
            )
            validation_counts=problem.constraint_violation_counts(
                candidates[label_indices],validation_scenarios,candidate_chunk_size=chunk_size
            )
            validation_condition=1.0-validation_counts.max(axis=1)/len(validation_scenarios)
            validation_local=np.flatnonzero(
                validation_condition>=target[label_indices]
            )
            chosen_indices=label_indices[validation_local]
            chosen_label_local=label_local[validation_local]
        else:
            validation_counts=np.empty((0,problem.num_users),dtype=np.int64)
            validation_condition=np.empty(0,dtype=np.float64)
            validation_local=np.empty(0,dtype=np.int64)
            chosen_indices=np.empty(0,dtype=np.int64)
            chosen_label_local=np.empty(0,dtype=np.int64)
        needed=num_samples-retained
        chosen_indices=chosen_indices[:needed]
        chosen_label_local=chosen_label_local[:needed]
        validation_local=validation_local[:needed]
        if len(chosen_indices):
            chosen_ids=risk_id[chosen_indices]
            accepted_by_rho+=np.bincount(
                chosen_ids,minlength=len(risk_levels)
            )
            x_parts.append(candidates[chosen_indices])
            rho_parts.append(risk_levels[chosen_ids])
            target_parts.append(target[chosen_indices])
            actual_parts.append(actual[chosen_label_local])
            validation_parts.append(validation_condition[validation_local])
            id_parts.append(chosen_ids)
            draw_parts.append(generated+chosen_indices)
            filter_count_parts.append(filter_counts[chosen_indices])
            label_count_parts.append(label_counts[chosen_label_local])
            validation_count_parts.append(validation_counts[validation_local])
            retained+=len(chosen_indices)
        generated+=count
    if retained<num_samples:
        raise RuntimeError(
            f"waveform multi-risk rejection retained {retained}/{num_samples} "
            f"after {generated} proposals"
        )
    x=np.concatenate(x_parts)
    target_rho=np.concatenate(rho_parts)
    target_condition=np.concatenate(target_parts)
    actual_condition=np.concatenate(actual_parts)
    validation_condition=np.concatenate(validation_parts)
    proposal_id=np.concatenate(id_parts).astype(np.int64)
    draw_index=np.concatenate(draw_parts).astype(np.int64)
    log_base_density=(
        -0.5*np.square(x/base_scale).sum(axis=1)
        -dimension*np.log(base_scale)
        -0.5*dimension*np.log(2.0*np.pi)
    )
    acceptance_by_rho=np.divide(
        accepted_by_rho,proposed_by_rho,
        out=np.zeros(len(risk_levels),dtype=np.float64),where=proposed_by_rho>0
    )
    return ConstraintOnlyDataset(
        x=x,
        condition=target_condition,
        validation_condition=validation_condition,
        proposal_id=proposal_id,
        draw_index=draw_index,
        extra_arrays={
            "target_rho":target_rho,
            "target_condition":target_condition.copy(),
            "actual_condition":actual_condition,
            "filter_violation_counts":np.concatenate(filter_count_parts),
            "label_violation_counts":np.concatenate(label_count_parts),
            "validation_violation_counts":np.concatenate(validation_count_parts),
            "filter_scenarios":filter_scenarios,
            "label_scenarios":label_scenarios,
            "validation_scenarios":validation_scenarios,
            "scenarios":scenarios,
            "hbar":instance["hbar"],
            "log_base_density":log_base_density,
            "sample_weight":np.ones(num_samples,dtype=np.float64),
        },
        diagnostics={
            "method":"multi-risk exact rejection from known reference distribution",
            "base_distribution":base_distribution,
            "base_scale":base_scale,
            "risk_levels":risk_levels.tolist(),
            "generated":generated,
            "retained":num_samples,
            "acceptance_rate":float(num_samples/generated),
            "proposed_by_rho":proposed_by_rho.tolist(),
            "filter_feasible_by_rho":filter_by_rho.tolist(),
            "label_feasible_by_rho":label_by_rho.tolist(),
            "accepted_by_rho":accepted_by_rho.tolist(),
            "acceptance_rate_by_rho":acceptance_by_rho.tolist(),
        },
    )


def waveform_objective_diagnostics(x: np.ndarray) -> dict[str, float]:
    values = np.atleast_2d(np.asarray(x, dtype=np.float64))
    objective = np.square(values).sum(axis=1)
    return {
        "objective_min": float(objective.min()),
        "objective_mean": float(objective.mean()),
        "objective_max": float(objective.max()),
    }
