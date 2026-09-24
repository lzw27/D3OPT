"""Waveform oracle, candidate selection, and independent certification."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import beta as beta_distribution


def summarize(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "median": float(np.median(array)),
        "q25": float(np.quantile(array, 0.25)),
        "q75": float(np.quantile(array, 0.75)),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def terminal_candidates(result: Any) -> np.ndarray:
    if not result.history or result.history[-1].get("terminal") is not True:
        raise RuntimeError("FKC result did not reach the terminal diffusion state")
    return np.asarray(result.particles, dtype=np.float64)


def method_record(
    *,
    decision: np.ndarray,
    selection: dict[str, Any],
    certificate: dict[str, Any],
    candidate_count: int,
    seconds: dict[str, float],
) -> dict[str, Any]:
    return {
        "decision": np.asarray(decision, dtype=np.float64).reshape(-1).tolist(),
        "objective": float(selection["objective"]),
        "selection": selection,
        "certificate": certificate,
        "certified": bool(certificate["certified"]),
        "candidate_count": int(candidate_count),
        "seconds": {key: float(value) for key, value in seconds.items()},
    }


def validate_waveform_metadata(path: Path) -> dict[str, Any]:
    metadata = json.loads(path.read_text())
    problem_metadata = metadata.get("protocol", {}).get("problem", metadata)
    expected = {
        "gamma": 0.5,
        "noise_std": 1.0,
        "channel_error_variance": 0.002,
        "num_antennas": 16,
        "num_users": 3,
    }
    mismatches = {
        key: {"expected": value, "actual": problem_metadata.get(key)}
        for key, value in expected.items()
        if problem_metadata.get(key) != value
    }
    if mismatches:
        raise ValueError(f"waveform metadata disagree with task: {mismatches}")
    normalized = dict(metadata)
    normalized.update(problem_metadata)
    return normalized


@dataclass(frozen=True)
class WaveformProblem:
    num_antennas: int = 16
    num_users: int = 3
    rho: float = 0.05
    gamma: float = 0.5
    noise_std: float = 1.0

    @property
    def dimension(self) -> int:
        return self.num_antennas * self.num_users

    def objective(self, x: np.ndarray) -> np.ndarray:
        values = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if values.shape[1] != self.dimension:
            raise ValueError(
                f"expected decisions with dimension {self.dimension}, "
                f"got {values.shape}"
            )
        return np.square(values).sum(axis=1)

    def constraint_violation_counts(
        self,
        x: np.ndarray,
        scenarios: np.ndarray,
        candidate_chunk_size: int = 128,
    ) -> np.ndarray:
        candidates = np.atleast_2d(np.asarray(x, dtype=np.float64))
        channels = np.asarray(scenarios, dtype=np.float64)
        expected_scenario_shape = (self.num_users, self.num_antennas)
        if candidates.shape[1] != self.dimension:
            raise ValueError(
                f"expected decisions with dimension {self.dimension}, "
                f"got {candidates.shape}"
            )
        if channels.ndim != 3 or channels.shape[1:] != expected_scenario_shape:
            raise ValueError(
                "expected scenarios with trailing shape "
                f"{expected_scenario_shape}, got {channels.shape}"
            )
        if len(channels) == 0:
            raise ValueError("scenarios must not be empty")
        if candidate_chunk_size <= 0:
            raise ValueError("candidate_chunk_size must be positive")

        counts = []
        for start in range(0, len(candidates), candidate_chunk_size):
            beams = candidates[start : start + candidate_chunk_size].reshape(
                -1, self.num_users, self.num_antennas
            )
            received = np.einsum(
                "sun,ckn->csuk", channels, beams, optimize=True
            )
            power = np.square(received)
            signal = np.diagonal(power, axis1=2, axis2=3)
            interference = power.sum(axis=3) - signal
            margin = signal - self.gamma * (
                interference + self.noise_std**2
            )
            counts.append(np.sum(margin < 0.0, axis=1, dtype=np.int64))
        return np.concatenate(counts, axis=0)

    def constraint_violation_rates(
        self,
        x: np.ndarray,
        scenarios: np.ndarray,
        candidate_chunk_size: int = 128,
    ) -> np.ndarray:
        return self.constraint_violation_counts(
            x, scenarios, candidate_chunk_size
        ) / len(scenarios)

    def violation_rate(
        self,
        x: np.ndarray,
        scenarios: np.ndarray,
        candidate_chunk_size: int = 128,
    ) -> np.ndarray:
        return self.constraint_violation_rates(
            x, scenarios, candidate_chunk_size
        ).max(axis=1)

    def empirical_feasible(
        self,
        x: np.ndarray,
        scenarios: np.ndarray,
        rho: float | None = None,
        candidate_chunk_size: int = 128,
    ) -> np.ndarray:
        threshold = self.rho if rho is None else float(rho)
        return self.violation_rate(
            x, scenarios, candidate_chunk_size
        ) <= threshold


def split_scenarios(
    scenarios: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(scenarios)
    if values.shape[0] != 10_000:
        raise ValueError(f"expected exactly 10000 scenarios, got {values.shape}")
    return values[:1000], values[1000:5000], values[5000:]


def one_sided_binomial_upper(
    violations: int,
    trials: int,
    alpha: float,
) -> float:
    if trials <= 0:
        raise ValueError("trials must be positive")
    if violations < 0 or violations > trials:
        raise ValueError("violations must lie between zero and trials")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between zero and one")
    if violations == trials:
        return 1.0
    return float(
        beta_distribution.ppf(
            1.0 - alpha,
            violations + 1,
            trials - violations,
        )
    )


def _simultaneous_upper_bounds(
    counts: np.ndarray,
    trials: int,
    confidence: float,
    num_users: int,
) -> tuple[np.ndarray, float]:
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between zero and one")
    alpha_per_user = (1.0 - confidence) / num_users
    upper = np.asarray(
        [
            one_sided_binomial_upper(int(count), trials, alpha_per_user)
            for count in counts
        ],
        dtype=np.float64,
    )
    return upper, alpha_per_user


def select_candidate(
    problem: WaveformProblem,
    candidates: np.ndarray,
    scenarios: np.ndarray,
    confidence: float = 0.95,
    candidate_chunk_size: int = 128,
) -> tuple[np.ndarray, dict[str, Any]]:
    values = np.atleast_2d(np.asarray(candidates, dtype=np.float64))
    counts = problem.constraint_violation_counts(
        values, scenarios, candidate_chunk_size
    )
    alpha_per_test = (1.0 - confidence) / (
        problem.num_users * len(values)
    )
    upper = np.empty_like(counts, dtype=np.float64)
    for index, candidate_counts in enumerate(counts):
        upper[index] = [
            one_sided_binomial_upper(
                int(count), len(scenarios), alpha_per_test
            )
            for count in candidate_counts
        ]
    eligible = np.max(upper, axis=1) <= problem.rho
    objective = problem.objective(values)
    if np.any(eligible):
        eligible_indices = np.flatnonzero(eligible)
        selected_index = int(
            eligible_indices[np.argmin(objective[eligible_indices])]
        )
        selection_rule = "confidence_safe_then_objective"
    else:
        worst_upper = np.max(upper, axis=1)
        selected_index = int(np.lexsort((objective, worst_upper))[0])
        selection_rule = "safest_then_objective_fallback"
    return values[selected_index].copy(), {
        "candidate_count": len(values),
        "eligible_candidates": int(np.sum(eligible)),
        "selected_index": selected_index,
        "selection_rule": selection_rule,
        "selection_confidence_safe": bool(eligible[selected_index]),
        "objective": float(objective[selected_index]),
        "violation_counts": counts[selected_index].tolist(),
        "violation_rates": (
            counts[selected_index] / len(scenarios)
        ).tolist(),
        "violation_upper_bounds": upper[selected_index].tolist(),
        "confidence": float(confidence),
        "alpha_per_test": float(alpha_per_test),
        "multiplicity": problem.num_users * len(values),
        "scenario_count": len(scenarios),
    }


def certify_candidate(
    problem: WaveformProblem,
    candidate: np.ndarray,
    scenarios: np.ndarray,
    confidence: float = 0.95,
) -> dict[str, Any]:
    counts = problem.constraint_violation_counts(candidate, scenarios)[0]
    upper, alpha_per_user = _simultaneous_upper_bounds(
        counts,
        len(scenarios),
        confidence,
        problem.num_users,
    )
    rates = counts / len(scenarios)
    return {
        "certified": bool(np.max(upper) <= problem.rho),
        "violation_counts": counts.tolist(),
        "violation_rates": rates.tolist(),
        "satisfaction_rates": (1.0 - rates).tolist(),
        "violation_upper_bounds": upper.tolist(),
        "confidence": float(confidence),
        "alpha_per_user": float(alpha_per_user),
        "scenario_count": len(scenarios),
    }


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


def protocol_digest(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        default=_json_default,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_or_validate_protocol(
    output_dir: Path,
    payload: dict[str, Any],
) -> str:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "protocol.json"
    digest = protocol_digest(payload)
    document = {"digest": digest, "protocol": payload}
    if path.exists():
        stored = json.loads(path.read_text())
        if stored.get("digest") != digest:
            raise ValueError(
                "existing progress uses a different protocol; choose an empty "
                "output directory or remove the obsolete results"
            )
        return digest
    path.write_text(
        json.dumps(document, indent=2, sort_keys=True, default=_json_default)
        + "\n"
    )
    return digest
