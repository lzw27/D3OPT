"""Unified constraint-only data generation for registered tasks."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from util.artifacts import write_artifacts
from util.constraint_only_data import (
    CONDITION_BOUNDS,
    condition_bin_indices,
    validate_continuous_risk_dataset,
    validate_continuous_relaxed_rejection_dataset,
    validate_multi_risk_dataset,
    validate_constraint_only_dataset,
)
from util.cced_vpe import load_cced_vpe_problem
from util.constraint_only_cced import (
    generate_cced_constraint_only,
    generate_cced_constraint_shell_continuous_risk,
    generate_cced_continuous_risk,
    generate_cced_continuous_relaxed_rejection,
    generate_cced_multi_rho_reference,
)
from util.constraint_only_linear import (
    generate_linear_constraint_only,
    generate_linear_multi_rho_reference,
)
from util.constraint_only_waveform import (
    generate_waveform_constraint_only,
    generate_waveform_multi_rho_reference,
)
from util.registry import TASKS
from util.protocol import protocol_digest


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _arrays_sha256(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for values in arrays:
        array = np.ascontiguousarray(values)
        digest.update(str(array.dtype).encode("utf-8"))
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _objective_values(
    task_name: str,
    values: np.ndarray,
    config: dict[str, Any],
) -> np.ndarray:
    x = np.atleast_2d(np.asarray(values, dtype=np.float64))
    family = TASKS[task_name].family
    if family == "gaussian_linear":
        return 0.5 * np.square(x).sum(axis=1) + x.sum(axis=1)
    if family == "cced_vpe":
        return load_cced_vpe_problem().raw_cost(x)
    return np.square(x).sum(axis=1)


def _generate(task_name: str, config: dict[str, Any]):
    family = TASKS[task_name].family
    if family == "gaussian_linear":
        if config.get("sampling_mode") == "multi_rho_reference_rejection":
            return generate_linear_multi_rho_reference(config)
        return generate_linear_constraint_only(config)
    if family == "waveform":
        if config.get("sampling_mode") == "multi_rho_reference_rejection":
            return generate_waveform_multi_rho_reference(config)
        return generate_waveform_constraint_only(config)
    if family == "cced_vpe":
        if config.get("sampling_mode") == "continuous_risk_relaxed_rejection":
            return generate_cced_continuous_relaxed_rejection(config)
        if config.get("sampling_mode") == "continuous_risk_constraint_shell":
            return generate_cced_constraint_shell_continuous_risk(config)
        if config.get("sampling_mode") == "continuous_risk_posthoc":
            return generate_cced_continuous_risk(config)
        if config.get("sampling_mode") == "multi_rho_reference_rejection":
            return generate_cced_multi_rho_reference(config)
        return generate_cced_constraint_only(config)
    raise ValueError(f"unsupported constraint-only family {family}")


def _mat_shape(task_name: str, config: dict[str, Any]) -> tuple[int, ...]:
    family = TASKS[task_name].family
    if family in {"gaussian_linear", "cced_vpe"}:
        return (1, int(TASKS[task_name].sample_shape[-1]))
    return (
        int(config["num_users"]),
        1,
        int(config["num_antennas"]),
    )


def _protocol(
    task_name: str,
    config_path: Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    multi_risk = config.get("sampling_mode") in {
        "multi_rho_reference_rejection",
        "multi_risk_diverse_centers",
    }
    continuous_rejection = config.get("sampling_mode") == "continuous_risk_relaxed_rejection"
    continuous_risk = config.get("sampling_mode") in {
        "continuous_risk_posthoc", "continuous_risk_constraint_shell"
    }
    payload: dict[str, Any] = {
        "protocol_version": 1,
        "task": task_name,
        "family": TASKS[task_name].family,
        "data_generation_method": "constraint_only",
        "config": str(config_path),
        "config_sha256": _sha256(config_path),
        "seed": int(config["seed"]),
        "candidate_batch_size": int(config["candidate_batch_size"]),
        "max_candidates": int(config["max_candidates"]),
        "parameters": {
            key: value
            for key, value in config.items()
            if key not in {"output_dir"}
        },
    }
    if multi_risk:
        payload.update(
            {
                "sampling_mode": str(config["sampling_mode"]),
                "num_samples": int(config["num_samples"]),
                "risk_levels": [float(value) for value in config["risk_levels"]],
                "base_distribution": str(config["base_distribution"]),
                "base_scale": float(config["base_scale"]),
                "stratification": "none",
            }
        )
    elif continuous_rejection:
        payload.update({
            "sampling_mode": "continuous_risk_relaxed_rejection",
            "num_samples": int(config["num_samples"]),
            "risk_range": [float(config["rho_min"]), float(config["rho_max"])],
            "risk_distribution": "iid_uniform",
            "conditioning_variable": "target_condition",
            "acceptance_rule": "label_and_validation_at_least_target_condition_minus_delta",
            "delta_lab": float(config["delta_lab"]),
            "delta_val": float(config["delta_val"]),
            "base_distribution": str(config["base_distribution"]),
        })
    elif continuous_risk:
        payload.update(
            {
                "sampling_mode": str(config["sampling_mode"]),
                "num_samples": int(config["num_samples"]),
                "risk_range": [float(config["rho_min"]), float(config["rho_max"])],
                "conditioning_variable": "condition",
                "condition_semantics": "empirical_satisfaction_probability",
                "risk_label_mode": "posthoc_empirical",
                "label_scenario_count": int(config["scenario_count"]),
                "validation_scenario_count": int(config["validation_scenario_count"]),
                "density_bin_width": float(config["density_bin_width"]),
                "max_samples_per_density_bin": int(
                    config["max_samples_per_density_bin"]
                ),
                "base_distribution": str(config["base_distribution"]),
                "stratification": "risk_shell_then_bounded_simplex" if config.get("sampling_mode") == "continuous_risk_constraint_shell" else "density_cap_only",
            }
        )
    else:
        payload.update(
            {
                "condition_bounds": CONDITION_BOUNDS.tolist(),
                "quota_per_bin": int(config["quota_per_bin"]),
            }
        )
    if "constraint_config" in config:
        constraint_path = Path(config["constraint_config"])
        payload["input_files"] = {
            "constraint_config": str(constraint_path),
            "constraint_config_sha256": _sha256(constraint_path),
        }
    return payload


def generate(task_name: str, config_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    if task_name not in TASKS:
        raise ValueError(f"unknown task {task_name}")
    if config.get("task") != task_name or config.get("method") != "constraint_only":
        raise ValueError("constraint-only config task or method mismatch")
    multi_risk = config.get("sampling_mode") in {
        "multi_rho_reference_rejection",
        "multi_risk_diverse_centers",
    }
    continuous_rejection = config.get("sampling_mode") == "continuous_risk_relaxed_rejection"
    continuous_risk = config.get("sampling_mode") in {
        "continuous_risk_posthoc", "continuous_risk_constraint_shell"
    }
    if not multi_risk and not continuous_risk and not continuous_rejection:
        configured_bounds = np.asarray(config["condition_bounds"], dtype=np.float64)
        if not np.array_equal(configured_bounds, CONDITION_BOUNDS):
            raise ValueError("constraint-only condition bounds are not canonical")
    output_dir = Path(config["output_dir"])
    protocol = _protocol(task_name, config_path, config)
    digest = protocol_digest(protocol)
    metadata_path = output_dir / "metadata.json"
    if output_dir.exists():
        if not metadata_path.is_file():
            raise ValueError(f"existing output {output_dir} is incomplete")
        existing = json.loads(metadata_path.read_text())
        if existing.get("protocol_digest") != digest:
            raise ValueError(f"existing output {output_dir} uses a different protocol")
        required = ("matrix.mat", "feasible_data.npz", "metadata.json", "README.md")
        if not all((output_dir / name).is_file() for name in required):
            raise ValueError(f"existing output {output_dir} is missing artifacts")
        return existing["summary"]

    dataset = _generate(task_name, config)
    if multi_risk:
        validation = validate_multi_risk_dataset(
            dataset,
            expected_count=int(config["num_samples"]),
            risk_levels=np.asarray(config["risk_levels"], dtype=np.float64),
        )
    elif continuous_rejection:
        validation = validate_continuous_relaxed_rejection_dataset(
            dataset,
            expected_count=int(config["num_samples"]),
            rho_min=float(config["rho_min"]),
            rho_max=float(config["rho_max"]),
            delta_lab=float(config["delta_lab"]),
            delta_val=float(config["delta_val"]),
        )
    elif continuous_risk:
        validation = validate_continuous_risk_dataset(
            dataset,
            expected_count=int(config["num_samples"]),
            rho_min=float(config["rho_min"]),
            rho_max=float(config["rho_max"]),
            density_bin_width=float(config["density_bin_width"]),
            max_samples_per_density_bin=int(config["max_samples_per_density_bin"]),
            rho_validation_mae_limit=float(config["rho_validation_mae_limit"]),
            rho_validation_rmse_limit=float(config["rho_validation_rmse_limit"]),
            rho_validation_correlation_min=float(
                config["rho_validation_correlation_min"]
            ),
        )
    else:
        validation = validate_constraint_only_dataset(
            dataset,
            quota_per_bin=int(config["quota_per_bin"]),
            validation_mae_limit=float(config["validation_mae_limit"]),
            adjacent_rate_limit=float(config["adjacent_rate_limit"]),
        )
    frozen_arrays = (
        dataset.x,
        dataset.condition,
        np.asarray(dataset.extra_arrays.get("target_condition", dataset.condition)),
    )
    frozen_digest_before_objective = _arrays_sha256(*frozen_arrays)
    objective = _objective_values(task_name, dataset.x, config)
    frozen_digest_after_objective = _arrays_sha256(*frozen_arrays)
    if frozen_digest_after_objective != frozen_digest_before_objective:
        raise RuntimeError("post-generation objective mutated frozen training arrays")
    objective_summary = {
        "objective_min_post_generation": float(objective.min()),
        "objective_mean_post_generation": float(objective.mean()),
        "objective_max_post_generation": float(objective.max()),
    }
    summary = {
        **validation,
        **objective_summary,
        "generation": dataset.diagnostics,
    }
    metadata = {
        "task": task_name,
        "data_generation_method": "constraint_only",
        "method": (
            "multi-risk unbinned constraint-only rejection sampling"
            if multi_risk
            else (
                "continuous target-risk relaxed constraint-only rejection sampling"
                if continuous_rejection
                else "continuous post-hoc risk constraint-only rejection sampling"
                if continuous_risk
                else "condition-balanced constraint-informed generation"
            )
        ),
        "conditioning_variable": "condition",
        "risk_label_mode": "continuous_target_risk" if continuous_rejection else ("posthoc_empirical" if continuous_risk else None),
        "protocol_digest": digest,
        "protocol": protocol,
        "objective_isolation": {
            "objective_used_in_proposal": False,
            "objective_used_in_acceptance": False,
            "objective_used_in_labeling": False,
            "objective_used_in_density_control": False,
            "objective_evaluation_stage": "post_generation_only",
            "frozen_arrays_sha256_before": frozen_digest_before_objective,
            "frozen_arrays_sha256_after": frozen_digest_after_objective,
            "frozen_arrays_unchanged": True,
        },
        "summary": summary,
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{output_dir.name}-",
        dir=output_dir.parent,
    ) as temporary_name:
        temporary = Path(temporary_name)
        extra_arrays = {
            "validation_condition": dataset.validation_condition,
            "proposal_id": dataset.proposal_id,
            "draw_index": dataset.draw_index,
            "objective_post_generation": objective,
            **dataset.extra_arrays,
        }
        if not multi_risk and not continuous_risk and not continuous_rejection:
            extra_arrays["condition_bin"] = condition_bin_indices(dataset.condition)
        write_artifacts(
            temporary,
            decisions=dataset.x,
            conditions=dataset.condition,
            metadata=metadata,
            mat_shapes=_mat_shape(task_name, config),
            extra_arrays=extra_arrays,
            npz_name="feasible_data.npz",
        )
        (temporary / "README.md").write_text(
            f"# Constraint-only data for {task_name}\n\n"
            "Generation, acceptance, and labels use only the task constraints. "
            "The original objective is evaluated after the "
            "dataset is frozen and is stored only for diagnostics.\n"
        )
        temporary.replace(output_dir)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate constraint-only data for a registered task."
    )
    parser.add_argument("--task", choices=tuple(TASKS), required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--quota-per-bin", type=int)
    args = parser.parse_args(argv)
    if args.quota_per_bin is not None and args.quota_per_bin <= 0:
        parser.error("--quota-per-bin must be positive")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config_path = args.config or TASKS[args.task].data_generation_configs[
        "constraint_only"
    ]
    config = yaml.safe_load(config_path.read_text())
    if args.output_dir is not None:
        config["output_dir"] = str(args.output_dir)
    if args.quota_per_bin is not None:
        config["quota_per_bin"] = int(args.quota_per_bin)
    summary = generate(args.task, config_path, config)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
