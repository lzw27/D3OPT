from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch


ObjectiveFunction = Callable[[np.ndarray], np.ndarray]
DecisionTransform = Callable[[torch.Tensor], np.ndarray]
ViolationFunction = Callable[[np.ndarray], np.ndarray]


class InfeasibleTerminalPopulationError(RuntimeError):
    """Raised when a hard terminal bridge has no feasible particle mass."""


@dataclass(frozen=True)
class ConstraintBridge:
    violation: ViolationFunction
    penalty_target: float
    cess_target: float = 0.75
    schedule_power: float = 2.0
    feasibility_tolerance: float = 0.0
    max_terminal_steps: int = 100
    hard_terminal: bool = True

    def __post_init__(self) -> None:
        if not callable(self.violation):
            raise ValueError("constraint violation must be callable")
        if not np.isfinite(self.penalty_target) or self.penalty_target <= 0.0:
            raise ValueError("constraint penalty_target must be positive and finite")
        if not 0.0 < self.cess_target < 1.0:
            raise ValueError("constraint cess_target must lie strictly between zero and one")
        if not np.isfinite(self.schedule_power) or self.schedule_power <= 0.0:
            raise ValueError("constraint schedule_power must be positive and finite")
        if (
            not np.isfinite(self.feasibility_tolerance)
            or self.feasibility_tolerance < 0.0
        ):
            raise ValueError("constraint feasibility_tolerance must be finite and nonnegative")
        if self.max_terminal_steps <= 0:
            raise ValueError("constraint max_terminal_steps must be positive")
        if not isinstance(self.hard_terminal, bool):
            raise ValueError("constraint hard_terminal must be boolean")


@dataclass
class FKCResult:
    particles: np.ndarray
    archive: np.ndarray
    history: list[dict[str, Any]]
    calibration_acceptance: float = 0.0
    objective_evaluations: int = 0


# Temporary result-name compatibility for readers that do not construct a sampler.
FKCTemperingResult = FKCResult


@dataclass(frozen=True)
class DiagonalGaussianProposal:
    mean: np.ndarray
    std: np.ndarray
    active: np.ndarray | None = None

    @classmethod
    def fit(
        cls,
        particles: np.ndarray,
        minimum_std: float = 1e-6,
    ) -> "DiagonalGaussianProposal":
        values = np.asarray(particles, dtype=np.float64)
        if values.ndim != 2 or len(values) < 2 or not np.all(np.isfinite(values)):
            raise ValueError("proposal particles must be a finite two-dimensional population")
        raw_std = values.std(axis=0, ddof=1)
        active = raw_std > float(minimum_std)
        if not np.any(active):
            raise ValueError("proposal population has no nonconstant coordinates")
        std = np.where(active, np.maximum(raw_std, float(minimum_std)), 1.0)
        return cls(mean=values.mean(axis=0), std=std, active=active)

    @property
    def active_mask(self) -> np.ndarray:
        if self.active is None:
            return np.ones_like(self.std, dtype=bool)
        return np.asarray(self.active, dtype=bool)

    def log_density(self, particles: np.ndarray) -> np.ndarray:
        values = np.atleast_2d(np.asarray(particles, dtype=np.float64))
        active = self.active_mask
        normalized = (values[:, active] - self.mean[active]) / self.std[active]
        return -0.5 * np.sum(
            np.square(normalized)
            + 2.0 * np.log(self.std[active])
            + np.log(2.0 * np.pi),
            axis=1,
        )


@dataclass
class AnnealedFKCResult:
    particles: np.ndarray
    archive: np.ndarray
    history: list[dict[str, Any]]
    calibration_acceptance: float
    objective_evaluations: int
    weights: np.ndarray | None = None
    final_unique_lineages: int = 0


@dataclass
class IslandAnnealedFKCResult:
    particles: np.ndarray
    archive: np.ndarray
    island_histories: list[list[dict[str, Any]]]
    calibration_acceptance: float
    objective_evaluations: int
    num_islands: int
    final_unique_lineages: int


def _stable_cholesky(covariance: np.ndarray, jitter: float) -> np.ndarray:
    dimension = covariance.shape[0]
    identity = np.eye(dimension)
    extra = max(float(jitter), 1e-12)
    for _ in range(8):
        try:
            return np.linalg.cholesky(covariance + extra * identity)
        except np.linalg.LinAlgError:
            extra *= 10.0
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = np.maximum(eigenvalues, extra)
    return eigenvectors @ np.diag(np.sqrt(eigenvalues))


def _candidate_lambda_increment(
    reward: np.ndarray,
    remaining: float,
    cess_target: float,
    minimum_increment: float,
    weights: np.ndarray | None = None,
) -> tuple[float, float]:
    normalized = (
        np.full(len(reward), 1.0 / len(reward))
        if weights is None
        else np.asarray(weights, dtype=np.float64)
    )
    full_cess = weighted_conditional_ess(normalized, reward, remaining)
    if full_cess >= float(cess_target):
        return float(remaining), float(full_cess)
    lower, upper = 0.0, float(remaining)
    for _ in range(80):
        midpoint = 0.5 * (lower + upper)
        if weighted_conditional_ess(normalized, reward, midpoint) >= float(
            cess_target
        ):
            lower = midpoint
        else:
            upper = midpoint
    increment = max(lower, min(float(minimum_increment), float(remaining)))
    return float(increment), float(
        weighted_conditional_ess(normalized, reward, increment)
    )


class AnnealedFKCSampler:
    """Candidate-space adaptive annealing with random-walk MH rejuvenation."""

    _REQUIRED_CONFIG = {
        "num_particles",
        "inverse_temperature",
        "tilt_mode",
        "cess_target",
        "min_lambda_step",
        "max_stages",
        "initial_mcmc_sweeps",
        "mcmc_sweeps",
        "random_walk_scale",
        "final_random_walk_scale",
        "final_small_step_fraction",
        "covariance_jitter",
        "archive_per_stage",
        "archive_size",
    }

    def __init__(self, cfg: dict[str, Any]):
        missing = sorted(self._REQUIRED_CONFIG.difference(cfg))
        if missing:
            raise ValueError(
                f"missing annealed FKC configuration keys: {', '.join(missing)}"
            )
        self.cfg = dict(cfg)
        self.num_particles = int(cfg["num_particles"])
        self.inverse_temperature = float(cfg["inverse_temperature"])
        self.tilt_mode = str(cfg["tilt_mode"])
        self.cess_target = float(cfg["cess_target"])
        self.min_lambda_step = float(cfg["min_lambda_step"])
        self.max_stages = int(cfg["max_stages"])
        self.initial_mcmc_sweeps = int(cfg["initial_mcmc_sweeps"])
        self.mcmc_sweeps = int(cfg["mcmc_sweeps"])
        self.random_walk_scale = float(cfg["random_walk_scale"])
        self.final_random_walk_scale = float(cfg["final_random_walk_scale"])
        self.final_small_step_fraction = float(cfg["final_small_step_fraction"])
        self.covariance_jitter = float(cfg["covariance_jitter"])
        self.archive_per_stage = int(cfg["archive_per_stage"])
        self.archive_size = int(cfg["archive_size"])
        self.resample_ess_threshold = float(cfg.get("resample_ess_threshold", 1.0))
        probabilities = cfg.get(
            "kernel_probabilities",
            {"local": 1.0, "pcn": 0.0, "de": 0.0},
        )
        self.kernel_names = tuple(str(name) for name in probabilities)
        self.kernel_probabilities = np.asarray(
            [float(probabilities[name]) for name in self.kernel_names],
            dtype=np.float64,
        )
        if self.kernel_probabilities.sum() <= 0.0:
            raise ValueError("kernel probabilities must have positive sum")
        self.kernel_probabilities /= self.kernel_probabilities.sum()
        self.kernel_trace_ids = {"local": 0, "pcn": 1, "de": 2}
        next_trace_id = 3
        for name in self.kernel_names:
            if name not in self.kernel_trace_ids:
                self.kernel_trace_ids[name] = next_trace_id
                next_trace_id += 1
        self.pcn_scale = float(cfg.get("pcn_scale", 0.2))
        self.de_scale = float(cfg.get("de_scale", 0.5))
        self.de_noise = float(cfg.get("de_noise", 1e-3))
        self.delayed_rejection_scale = float(
            cfg.get("delayed_rejection_scale", 0.0)
        )
        self._validate_config()

    def _validate_config(self) -> None:
        if self.num_particles <= 1:
            raise ValueError("num_particles must exceed one")
        if not np.isfinite(self.inverse_temperature) or self.inverse_temperature <= 0.0:
            raise ValueError("inverse_temperature must be positive and finite")
        if self.tilt_mode not in {"indicator_boltzmann", "proposal_weighted"}:
            raise ValueError("tilt_mode must be indicator_boltzmann or proposal_weighted")
        if not 0.0 < self.cess_target < 1.0:
            raise ValueError("cess_target must lie strictly between zero and one")
        if not np.isfinite(self.min_lambda_step) or self.min_lambda_step <= 0.0:
            raise ValueError("min_lambda_step must be positive and finite")
        if self.max_stages <= 0 or self.initial_mcmc_sweeps < 0 or self.mcmc_sweeps <= 0:
            raise ValueError("annealing stages and MCMC sweep counts are invalid")
        if self.random_walk_scale <= 0.0 or self.final_random_walk_scale <= 0.0:
            raise ValueError("random-walk scales must be positive")
        if not 0.0 <= self.final_small_step_fraction <= 1.0:
            raise ValueError("final_small_step_fraction must lie in [0, 1]")
        if self.covariance_jitter <= 0.0:
            raise ValueError("covariance_jitter must be positive")
        if self.archive_per_stage <= 0 or self.archive_size <= 0:
            raise ValueError("archive sizes must be positive")
        if not 0.0 <= self.resample_ess_threshold <= 1.0:
            raise ValueError("resample_ess_threshold must lie in [0, 1]")
        if (
            np.any(~np.isfinite(self.kernel_probabilities))
            or np.any(self.kernel_probabilities < 0.0)
            or not np.isclose(self.kernel_probabilities.sum(), 1.0)
        ):
            raise ValueError("kernel probabilities must define a probability vector")
        if not 0.0 < self.pcn_scale <= 1.0:
            raise ValueError("pcn_scale must lie in (0, 1]")
        if self.de_scale <= 0.0 or self.de_noise < 0.0:
            raise ValueError("DE proposal scales are invalid")
        if self.delayed_rejection_scale < 0.0:
            raise ValueError("delayed_rejection_scale must be nonnegative")

    def sample(
        self,
        *,
        initial_particles: np.ndarray,
        objective: ObjectiveFunction,
        feasible: Callable[[np.ndarray], np.ndarray],
        rng: np.random.Generator,
        proposal: DiagonalGaussianProposal | None = None,
        trace_callback: Callable[[dict[str, Any]], None] | None = None,
        external_proposal: Callable[
            [str, np.ndarray, np.random.Generator],
            tuple[np.ndarray, np.ndarray],
        ]
        | None = None,
    ) -> AnnealedFKCResult:
        particles = np.asarray(initial_particles, dtype=np.float64).copy()
        if particles.ndim != 2 or particles.shape[0] != self.num_particles:
            raise ValueError(
                f"expected [{self.num_particles}, dimension] initial particles"
            )
        if not np.all(np.isfinite(particles)):
            raise ValueError("initial particles must be finite")
        initial_feasible = np.asarray(feasible(particles), dtype=bool)
        if initial_feasible.shape != (self.num_particles,) or not np.all(initial_feasible):
            raise ValueError("every initial particle must be feasible")
        fitted_proposal = proposal or DiagonalGaussianProposal.fit(particles)
        objective_evaluations = 0

        def evaluate(values: np.ndarray) -> np.ndarray:
            nonlocal objective_evaluations
            result = np.asarray(objective(values), dtype=np.float64)
            if result.shape != (len(values),) or not np.all(np.isfinite(result)):
                raise ValueError("objective must return one finite value per particle")
            objective_evaluations += len(values)
            return result

        energy = evaluate(particles)
        log_q = fitted_proposal.log_density(particles)
        genealogy = np.arange(self.num_particles, dtype=np.int64)
        weights = np.full(self.num_particles, 1.0 / self.num_particles)
        archive_parts: list[np.ndarray] = []

        def emit_trace(
            event: str,
            *,
            stage: int,
            sweep: int,
            lam: float,
            kernel_id: int = -1,
            accepted: np.ndarray | None = None,
            candidate_feasible: np.ndarray | None = None,
            ancestor_indices: np.ndarray | None = None,
        ) -> None:
            if trace_callback is None:
                return
            false_mask = np.zeros(self.num_particles, dtype=bool)
            missing_ancestors = np.full(
                self.num_particles,
                -1,
                dtype=np.int64,
            )
            trace_callback(
                {
                    "event": str(event),
                    "stage": int(stage),
                    "sweep": int(sweep),
                    "lambda": float(lam),
                    "kernel_id": int(kernel_id),
                    "objective_evaluations": int(objective_evaluations),
                    "particles": particles.copy(),
                    "energy": energy.copy(),
                    "log_q": log_q.copy(),
                    "weights": weights.copy(),
                    "genealogy": genealogy.copy(),
                    "accepted": (
                        false_mask
                        if accepted is None
                        else np.asarray(accepted, dtype=bool).copy()
                    ),
                    "candidate_feasible": (
                        false_mask.copy()
                        if candidate_feasible is None
                        else np.asarray(candidate_feasible, dtype=bool).copy()
                    ),
                    "ancestor_indices": (
                        missing_ancestors
                        if ancestor_indices is None
                        else np.asarray(ancestor_indices, dtype=np.int64).copy()
                    ),
                }
            )

        emit_trace(
            "initial",
            stage=0,
            sweep=-1,
            lam=0.0,
            candidate_feasible=initial_feasible,
        )

        def record_elites() -> None:
            count = min(self.archive_per_stage, len(particles))
            archive_parts.append(particles[np.argsort(energy)[:count]].copy())

        def rejuvenate(lam: float, sweeps: int, *, stage: int) -> float:
            nonlocal particles, energy, log_q
            if sweeps <= 0:
                return 0.0
            active = fitted_proposal.active_mask
            covariance = np.cov(particles[:, active], rowvar=False)
            if np.ndim(covariance) == 0:
                covariance = np.asarray([[float(covariance)]])
            cholesky = _stable_cholesky(covariance, self.covariance_jitter)
            current_log = (
                (1.0 - lam) * log_q - lam * self.inverse_temperature * energy
                if self.tilt_mode == "indicator_boltzmann"
                else log_q - lam * self.inverse_temperature * energy
            )
            accepted_total = 0
            small_start = int(
                np.floor(sweeps * (1.0 - self.final_small_step_fraction))
            )
            for sweep in range(sweeps):
                scale = (
                    self.final_random_walk_scale
                    if sweep >= small_start
                    else self.random_walk_scale
                )
                deterministic_kernel = np.flatnonzero(
                    self.kernel_probabilities == 1.0
                )
                kernel_index = (
                    int(deterministic_kernel[0])
                    if len(deterministic_kernel) == 1
                    else int(
                        rng.choice(
                            len(self.kernel_names),
                            p=self.kernel_probabilities,
                        )
                    )
                )
                kernel_name = self.kernel_names[kernel_index]
                kernel_id = self.kernel_trace_ids[kernel_name]
                candidates = particles.copy()
                prevalidated_feasible = None
                if kernel_name == "local":
                    candidates[:, active] += scale * (
                        rng.normal(size=(len(particles), int(np.sum(active))))
                        @ cholesky.T
                    )
                elif kernel_name == "pcn":
                    eta = self.pcn_scale
                    candidates[:, active] = (
                        fitted_proposal.mean[active]
                        + np.sqrt(1.0 - eta**2)
                        * (particles[:, active] - fitted_proposal.mean[active])
                        + eta
                        * fitted_proposal.std[active]
                        * rng.normal(
                            size=(len(particles), int(np.sum(active)))
                        )
                    )
                elif kernel_name == "de":
                    first = rng.permutation(self.num_particles)
                    second = rng.permutation(self.num_particles)
                    candidates[:, active] += self.de_scale * (
                        particles[first][:, active]
                        - particles[second][:, active]
                    ) + self.de_noise * fitted_proposal.std[active] * rng.normal(
                        size=(len(particles), int(np.sum(active)))
                    )
                else:
                    if external_proposal is None:
                        raise ValueError(
                            f"external proposal kernel {kernel_name} has no callback"
                        )
                    candidates, prevalidated_feasible = external_proposal(
                        kernel_name,
                        particles.copy(),
                        rng,
                    )
                    candidates = np.asarray(candidates, dtype=np.float64)
                    if candidates.shape != particles.shape or not np.all(
                        np.isfinite(candidates)
                    ):
                        raise ValueError(
                            "external proposal candidates must be finite and match particles"
                        )
                candidate_feasible = np.asarray(
                    feasible(candidates)
                    if prevalidated_feasible is None
                    else prevalidated_feasible,
                    dtype=bool,
                )
                if candidate_feasible.shape != (self.num_particles,):
                    raise ValueError("feasible must return one boolean per particle")
                candidate_log = np.full(self.num_particles, -np.inf)
                candidate_energy = np.full(self.num_particles, np.inf)
                candidate_log_q = fitted_proposal.log_density(candidates)
                if np.any(candidate_feasible):
                    candidate_energy[candidate_feasible] = evaluate(
                        candidates[candidate_feasible]
                    )
                    if self.tilt_mode == "indicator_boltzmann":
                        candidate_log[candidate_feasible] = (
                            (1.0 - lam) * candidate_log_q[candidate_feasible]
                            - lam
                            * self.inverse_temperature
                            * candidate_energy[candidate_feasible]
                        )
                    else:
                        candidate_log[candidate_feasible] = (
                            candidate_log_q[candidate_feasible]
                            - lam
                            * self.inverse_temperature
                            * candidate_energy[candidate_feasible]
                        )
                log_ratio = candidate_log - current_log
                if kernel_name == "pcn":
                    log_ratio += log_q - candidate_log_q
                accept = np.log(rng.random(self.num_particles)) < log_ratio
                accepted_mask = accept.copy()
                effective_feasible = candidate_feasible.copy()
                particles[accept] = candidates[accept]
                energy[accept] = candidate_energy[accept]
                log_q[accept] = candidate_log_q[accept]
                current_log[accept] = candidate_log[accept]
                accepted_total += int(np.sum(accept))
                if (
                    kernel_name == "local"
                    and self.delayed_rejection_scale > 0.0
                    and np.any(~candidate_feasible)
                ):
                    delayed_indices = np.flatnonzero(~candidate_feasible)
                    delayed = particles[delayed_indices].copy()
                    delayed[:, active] += self.delayed_rejection_scale * (
                        rng.normal(
                            size=(len(delayed_indices), int(np.sum(active)))
                        )
                        @ cholesky.T
                    )
                    delayed_feasible = np.asarray(feasible(delayed), dtype=bool)
                    if np.any(delayed_feasible):
                        valid_indices = delayed_indices[delayed_feasible]
                        effective_feasible[valid_indices] = True
                        delayed_values = delayed[delayed_feasible]
                        delayed_energy = evaluate(delayed_values)
                        delayed_log_q = fitted_proposal.log_density(delayed_values)
                        if self.tilt_mode == "indicator_boltzmann":
                            delayed_log = (
                                (1.0 - lam) * delayed_log_q
                                - lam * self.inverse_temperature * delayed_energy
                            )
                        else:
                            delayed_log = (
                                delayed_log_q
                                - lam * self.inverse_temperature * delayed_energy
                            )
                        first_rejected = candidates[valid_indices][:, active]
                        old = particles[valid_indices][:, active]
                        new = delayed_values[:, active]

                        def first_log_density(
                            proposal_values: np.ndarray,
                            centers: np.ndarray,
                        ) -> np.ndarray:
                            standardized = np.linalg.solve(
                                cholesky,
                                ((proposal_values - centers) / scale).T,
                            ).T
                            return -0.5 * np.square(standardized).sum(axis=1)

                        delayed_ratio = (
                            delayed_log
                            - current_log[valid_indices]
                            + first_log_density(first_rejected, new)
                            - first_log_density(first_rejected, old)
                        )
                        delayed_accept = (
                            np.log(rng.random(len(valid_indices))) < delayed_ratio
                        )
                        selected = valid_indices[delayed_accept]
                        accepted_mask[selected] = True
                        particles[selected] = delayed_values[delayed_accept]
                        energy[selected] = delayed_energy[delayed_accept]
                        log_q[selected] = delayed_log_q[delayed_accept]
                        current_log[selected] = delayed_log[delayed_accept]
                        accepted_total += int(np.sum(delayed_accept))
                emit_trace(
                    "mcmc",
                    stage=stage,
                    sweep=sweep,
                    lam=lam,
                    kernel_id=kernel_id,
                    accepted=accepted_mask,
                    candidate_feasible=effective_feasible,
                )
            return float(accepted_total / (sweeps * self.num_particles))

        calibration_acceptance = rejuvenate(
            0.0,
            self.initial_mcmc_sweeps,
            stage=0,
        )
        record_elites()
        history: list[dict[str, Any]] = []
        lam = 0.0
        for stage in range(1, self.max_stages + 1):
            reward = -self.inverse_temperature * energy
            if self.tilt_mode == "indicator_boltzmann":
                reward = reward - log_q
            increment, cess = _candidate_lambda_increment(
                reward,
                1.0 - lam,
                self.cess_target,
                self.min_lambda_step,
                weights,
            )
            log_weight = np.log(weights) + increment * reward
            log_weight -= np.max(log_weight)
            weights = np.exp(log_weight)
            weights /= weights.sum()
            weight_ess = effective_sample_size(weights)
            next_lambda = min(1.0, lam + increment)
            emit_trace(
                "reweight",
                stage=stage,
                sweep=-1,
                lam=next_lambda,
            )
            resampled = bool(
                weight_ess < self.resample_ess_threshold * self.num_particles
            )
            if resampled:
                ancestors = systematic_resample(weights, rng)
                unique_fraction = len(np.unique(ancestors)) / len(ancestors)
                particles = particles[ancestors].copy()
                energy = energy[ancestors].copy()
                log_q = log_q[ancestors].copy()
                genealogy = genealogy[ancestors].copy()
                weights = np.full(
                    self.num_particles, 1.0 / self.num_particles
                )
                emit_trace(
                    "resample",
                    stage=stage,
                    sweep=-1,
                    lam=next_lambda,
                    ancestor_indices=ancestors,
                )
            else:
                unique_fraction = 1.0
            lam = next_lambda
            acceptance = rejuvenate(
                lam,
                self.mcmc_sweeps,
                stage=stage,
            )
            record_elites()
            history.append(
                {
                    "stage": float(stage),
                    "lambda": float(lam),
                    "lambda_increment": float(increment),
                    "cess": float(cess),
                    "weight_ess": float(weight_ess),
                    "resampled": resampled,
                    "unique_ancestor_fraction": float(unique_fraction),
                    "genealogy_fraction": float(
                        len(np.unique(genealogy)) / self.num_particles
                    ),
                    "mcmc_acceptance": float(acceptance),
                    "objective_min": float(energy.min()),
                    "objective_mean": float(energy.mean()),
                    "objective_median": float(np.median(energy)),
                }
            )
            if lam >= 1.0 - 1e-12:
                break
        if lam < 1.0 - 1e-12:
            raise RuntimeError(
                f"annealed FKC stopped at lambda={lam:.6f}; increase max_stages"
            )
        archive_parts.append(particles.copy())
        archive = np.concatenate(archive_parts, axis=0)
        archive_energy = evaluate(archive)
        archive = archive[np.argsort(archive_energy)[: self.archive_size]].copy()
        return AnnealedFKCResult(
            particles=particles,
            archive=archive,
            history=history,
            calibration_acceptance=float(calibration_acceptance),
            objective_evaluations=int(objective_evaluations),
            weights=weights.copy(),
            final_unique_lineages=int(len(np.unique(genealogy))),
        )


class IslandAnnealedFKCSampler:
    """Independent annealed FKC islands merged through their feasible archives."""

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = dict(cfg)
        self.num_particles = int(cfg["num_particles"])
        self.num_islands = int(cfg.get("num_islands", 1))
        if self.num_islands <= 0 or self.num_particles % self.num_islands:
            raise ValueError("num_islands must divide num_particles")
        self.archive_size = int(cfg["archive_size"])

    def sample(
        self,
        *,
        initial_particles: np.ndarray,
        objective: ObjectiveFunction,
        feasible: Callable[[np.ndarray], np.ndarray],
        rng: np.random.Generator,
    ) -> IslandAnnealedFKCResult:
        values = np.asarray(initial_particles, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] != self.num_particles:
            raise ValueError("island sampler initial population shape mismatch")
        permutation = rng.permutation(self.num_particles)
        values = values[permutation]
        island_size = self.num_particles // self.num_islands
        particle_parts=[];archive_parts=[];histories=[];calibrations=[]
        objective_evaluations=0
        final_unique_lineages=0
        for island_index in range(self.num_islands):
            config = dict(self.cfg)
            config["num_particles"] = island_size
            config["archive_size"] = island_size
            config["archive_per_stage"] = min(
                int(config["archive_per_stage"]), island_size
            )
            start = island_index * island_size
            result = AnnealedFKCSampler(config).sample(
                initial_particles=values[start : start + island_size],
                objective=objective,
                feasible=feasible,
                rng=np.random.default_rng(
                    int(rng.integers(0, np.iinfo(np.int64).max))
                ),
            )
            particle_parts.append(result.particles)
            archive_parts.append(result.archive)
            histories.append(result.history)
            calibrations.append(result.calibration_acceptance)
            objective_evaluations += result.objective_evaluations
            final_unique_lineages += max(1, result.final_unique_lineages)
        particles = np.concatenate(particle_parts, axis=0)
        archive = np.concatenate(archive_parts, axis=0)
        archive_energy = np.asarray(objective(archive), dtype=np.float64)
        objective_evaluations += len(archive)
        archive = archive[np.argsort(archive_energy)[: self.archive_size]].copy()
        return IslandAnnealedFKCResult(
            particles=particles,
            archive=archive,
            island_histories=histories,
            calibration_acceptance=float(np.mean(calibrations)),
            objective_evaluations=int(objective_evaluations),
            num_islands=self.num_islands,
            final_unique_lineages=int(final_unique_lineages),
        )


def systematic_resample(
    weights: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    normalized = np.asarray(weights, dtype=np.float64)
    if normalized.ndim != 1 or len(normalized) == 0:
        raise ValueError("weights must be a non-empty vector")
    if not np.all(np.isfinite(normalized)) or np.any(normalized < 0.0):
        raise ValueError("weights must be finite and nonnegative")
    total = float(np.sum(normalized))
    if total <= 0.0:
        raise ValueError("weights must have positive sum")
    normalized = normalized / total
    positions = (rng.random() + np.arange(len(normalized))) / len(normalized)
    cumulative = np.cumsum(normalized)
    cumulative[-1] = 1.0
    return np.searchsorted(cumulative, positions, side="left")


def effective_sample_size(weights: np.ndarray) -> float:
    normalized = np.asarray(weights, dtype=np.float64)
    if normalized.ndim != 1 or len(normalized) == 0:
        raise ValueError("weights must be a non-empty vector")
    total = float(np.sum(normalized))
    if not np.all(np.isfinite(normalized)) or np.any(normalized < 0.0) or total <= 0:
        raise ValueError("weights must be finite, nonnegative, and nonzero")
    normalized = normalized / total
    return float(1.0 / np.sum(normalized * normalized))


def conditional_ess(reward: np.ndarray, increment: float) -> float:
    values = np.asarray(reward, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0 or not np.all(np.isfinite(values)):
        raise ValueError("reward must be a non-empty finite vector")
    if not np.isfinite(increment) or increment < 0.0:
        raise ValueError("increment must be finite and nonnegative")
    log_weight = float(increment) * values
    log_weight -= np.max(log_weight)
    unnormalized = np.exp(log_weight)
    return float(np.sum(unnormalized) ** 2 / np.sum(unnormalized**2))


def weighted_conditional_ess(
    weights: np.ndarray,
    reward: np.ndarray,
    increment: float,
) -> float:
    normalized = np.asarray(weights, dtype=np.float64)
    values = np.asarray(reward, dtype=np.float64)
    if normalized.shape != values.shape or normalized.ndim != 1:
        raise ValueError("weights and reward must be same-size vectors")
    if (
        not np.all(np.isfinite(normalized))
        or np.any(normalized < 0.0)
        or float(normalized.sum()) <= 0.0
        or not np.all(np.isfinite(values))
    ):
        raise ValueError("weights and reward must be finite with positive mass")
    if not np.isfinite(increment) or increment < 0.0:
        raise ValueError("increment must be finite and nonnegative")
    normalized = normalized / normalized.sum()
    log_increment = float(increment) * values
    log_increment -= np.max(log_increment)
    potential = np.exp(log_increment)
    numerator = float(np.sum(normalized * potential)) ** 2
    denominator = float(np.sum(normalized * np.square(potential)))
    return numerator / denominator


def choose_beta_increment(
    *,
    energy: np.ndarray,
    remaining: float,
    cess_target: float,
    tolerance: float,
) -> tuple[float, float]:
    values = np.asarray(energy, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0 or not np.all(np.isfinite(values)):
        raise ValueError("energy must be a non-empty finite vector")
    if not np.isfinite(remaining) or remaining < 0.0:
        raise ValueError("remaining beta must be finite and nonnegative")
    if not 0.0 < cess_target < 1.0:
        raise ValueError("cess_target must lie strictly between zero and one")
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("beta search tolerance must be positive and finite")
    if remaining == 0.0:
        return 0.0, float(len(values))

    reward = -values
    target = float(cess_target) * len(values)
    full_cess = conditional_ess(reward, remaining)
    if full_cess >= target:
        return float(remaining), float(full_cess)

    lower, upper = 0.0, float(remaining)
    for _ in range(80):
        if upper - lower <= tolerance:
            break
        midpoint = 0.5 * (lower + upper)
        if conditional_ess(reward, midpoint) >= target:
            lower = midpoint
        else:
            upper = midpoint
    cess = conditional_ess(reward, lower)
    return float(lower), float(cess)


def pair_log_potential(
    *,
    parent_energy: np.ndarray,
    child_energy: np.ndarray,
    parent_beta: float,
    child_beta: float,
) -> np.ndarray:
    parent = np.asarray(parent_energy, dtype=np.float64)
    child = np.asarray(child_energy, dtype=np.float64)
    if parent.shape != child.shape or parent.ndim != 1:
        raise ValueError("parent and child energy must be same-size vectors")
    if not np.all(np.isfinite(parent)) or not np.all(np.isfinite(child)):
        raise ValueError("pair energies must be finite")
    if child_beta < parent_beta or parent_beta < 0.0:
        raise ValueError("pair beta values must be nonnegative and monotone")
    return -float(child_beta) * child + float(parent_beta) * parent


def combined_pair_log_potential(
    *,
    parent_energy: np.ndarray,
    child_energy: np.ndarray,
    parent_beta: float,
    child_beta: float,
    parent_violation: np.ndarray,
    child_violation: np.ndarray,
    parent_gamma: float,
    child_gamma: float,
) -> np.ndarray:
    objective = pair_log_potential(
        parent_energy=parent_energy,
        child_energy=child_energy,
        parent_beta=parent_beta,
        child_beta=child_beta,
    )
    constraint = pair_log_potential(
        parent_energy=parent_violation,
        child_energy=child_violation,
        parent_beta=parent_gamma,
        child_beta=child_gamma,
    )
    return objective + constraint


def _weights_from_log(log_weights: np.ndarray) -> tuple[np.ndarray, float]:
    values = np.asarray(log_weights, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0:
        raise FloatingPointError("FKC log weights must be a non-empty vector")
    if np.any(np.isnan(values)) or np.any(np.isposinf(values)):
        raise FloatingPointError("FKC log weights contain NaN or positive infinity")
    finite = np.isfinite(values)
    if not np.any(finite):
        raise FloatingPointError("FKC log weights contain no finite mass")
    shifted = values - np.max(values[finite])
    weights = np.exp(shifted)
    total = float(np.sum(weights))
    if not np.isfinite(total) or total <= 0.0:
        raise FloatingPointError("FKC weights have nonpositive or nonfinite mass")
    weights /= total
    return weights, effective_sample_size(weights)


def _index_cached_output(
    output: dict[str, Any] | None,
    indices: np.ndarray,
    device: torch.device,
) -> dict[str, Any] | None:
    if output is None:
        return None
    tensor_indices = torch.as_tensor(indices, dtype=torch.long, device=device)
    indexed: dict[str, Any] = {}
    for key, value in output.items():
        if isinstance(value, torch.Tensor) and value.ndim > 0:
            indexed[key] = value.index_select(0, tensor_indices)
        else:
            indexed[key] = value
    return indexed


def _index_population(
    *,
    state: torch.Tensor,
    cached_output: dict[str, Any] | None,
    decisions: np.ndarray,
    energy: np.ndarray,
    genealogy: np.ndarray,
    indices: np.ndarray,
) -> tuple[torch.Tensor, dict[str, Any] | None, np.ndarray, np.ndarray, np.ndarray]:
    tensor_indices = torch.as_tensor(indices, dtype=torch.long, device=state.device)
    return (
        state.index_select(0, tensor_indices),
        _index_cached_output(cached_output, indices, state.device),
        decisions[indices].copy(),
        energy[indices].copy(),
        genealogy[indices].copy(),
    )


def _evaluate_energy(
    prediction: torch.Tensor,
    objective: ObjectiveFunction,
    model_to_decision: DecisionTransform,
    expected_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    if not torch.isfinite(prediction).all():
        raise FloatingPointError("diffusion prediction contains non-finite values")
    decisions = np.asarray(model_to_decision(prediction), dtype=np.float64)
    if decisions.ndim == 1:
        decisions = decisions.reshape(expected_count, -1)
    if decisions.ndim != 2 or decisions.shape[0] != expected_count:
        raise ValueError("model_to_decision must return [num_particles, dimension]")
    if not np.all(np.isfinite(decisions)):
        raise FloatingPointError("physical decisions contain non-finite values")
    energy = np.asarray(objective(decisions), dtype=np.float64)
    if energy.shape != (expected_count,):
        raise ValueError("objective must return one value per particle")
    if not np.all(np.isfinite(energy)):
        raise FloatingPointError("objective returned non-finite values")
    return decisions, energy


def _evaluate_violation(
    decisions: np.ndarray,
    bridge: ConstraintBridge,
    expected_count: int,
) -> np.ndarray:
    violation = np.asarray(bridge.violation(decisions), dtype=np.float64)
    if violation.shape != (expected_count,):
        raise ValueError("constraint violation must return one value per particle")
    if not np.all(np.isfinite(violation)) or np.any(violation < 0.0):
        raise FloatingPointError(
            "constraint violation must be finite and nonnegative"
        )
    return violation


def _objective_summary(energy: np.ndarray) -> dict[str, float]:
    return {
        "objective_min": float(np.min(energy)),
        "objective_mean": float(np.mean(energy)),
        "objective_median": float(np.median(energy)),
    }


class PathSpaceFKCSampler:
    """Gradient-free FKC over a frozen stochastic reverse-diffusion path."""

    _REQUIRED_CONFIG = {
        "num_particles",
        "beta_target",
        "cess_target",
        "beta_schedule_power",
        "beta_search_tolerance",
        "max_terminal_tempering_steps",
        "eta",
        "archive_size",
    }

    def __init__(self, cfg: dict[str, Any]):
        missing = sorted(self._REQUIRED_CONFIG.difference(cfg))
        if missing:
            raise ValueError(f"missing FKC configuration keys: {', '.join(missing)}")
        self.cfg = dict(cfg)
        self.num_particles = int(cfg["num_particles"])
        self.beta_target = float(cfg["beta_target"])
        self.cess_target = float(cfg["cess_target"])
        self.beta_schedule_power = float(cfg["beta_schedule_power"])
        self.beta_search_tolerance = float(cfg["beta_search_tolerance"])
        self.max_terminal_tempering_steps = int(
            cfg["max_terminal_tempering_steps"]
        )
        self.eta = float(cfg["eta"])
        self.archive_size = int(cfg["archive_size"])
        self._validate_config()

    def _validate_config(self) -> None:
        if self.num_particles <= 1:
            raise ValueError("num_particles must exceed one")
        if not np.isfinite(self.beta_target) or self.beta_target <= 0.0:
            raise ValueError("beta_target must be positive and finite")
        if not 0.0 < self.cess_target < 1.0:
            raise ValueError("cess_target must lie strictly between zero and one")
        if (
            not np.isfinite(self.beta_schedule_power)
            or self.beta_schedule_power <= 0.0
        ):
            raise ValueError("beta_schedule_power must be positive and finite")
        if (
            not np.isfinite(self.beta_search_tolerance)
            or self.beta_search_tolerance <= 0.0
        ):
            raise ValueError("beta_search_tolerance must be positive and finite")
        if self.max_terminal_tempering_steps <= 0:
            raise ValueError("max_terminal_tempering_steps must be positive")
        if not np.isfinite(self.eta) or not 0.0 < self.eta <= 1.0:
            raise ValueError("path-space FKC requires stochastic 0 < eta <= 1")
        if self.archive_size <= 0:
            raise ValueError("archive_size must be positive")

    def _resample(
        self,
        *,
        log_weights: np.ndarray,
        state: torch.Tensor,
        cached_output: dict[str, Any] | None,
        decisions: np.ndarray,
        energy: np.ndarray,
        genealogy: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[
        torch.Tensor,
        dict[str, Any] | None,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        float,
        float,
        np.ndarray,
    ]:
        weights, ess = _weights_from_log(log_weights)
        indices = systematic_resample(weights, rng)
        unique_fraction = len(np.unique(indices)) / len(indices)
        population = _index_population(
            state=state,
            cached_output=cached_output,
            decisions=decisions,
            energy=energy,
            genealogy=genealogy,
            indices=indices,
        )
        return (*population, float(ess), float(unique_fraction), indices)

    def sample(
        self,
        *,
        model: torch.nn.Module,
        diffusion: Any,
        initial_noise: torch.Tensor,
        condition: float,
        objective: ObjectiveFunction,
        model_to_decision: DecisionTransform,
        torch_seed: int,
        resampling_rng: np.random.Generator,
        constraint_bridge: ConstraintBridge | None = None,
        trace_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> FKCResult:
        if initial_noise.ndim < 2:
            raise ValueError("initial_noise must include batch and decision axes")
        if initial_noise.shape[0] != self.num_particles:
            raise ValueError(
                f"expected {self.num_particles} noise particles, "
                f"got {initial_noise.shape[0]}"
            )
        if not torch.isfinite(initial_noise).all():
            raise ValueError("initial_noise must be finite")
        num_timesteps = int(diffusion.num_timesteps)
        if num_timesteps <= 0:
            raise ValueError("diffusion must contain at least one timestep")
        if not np.isfinite(condition):
            raise ValueError("condition must be finite")

        state = initial_noise.detach().clone()
        generator = torch.Generator(device=state.device)
        generator.manual_seed(int(torch_seed))
        genealogy = np.arange(self.num_particles, dtype=np.int64)
        history: list[dict[str, Any]] = []
        beta = 0.0
        gamma = 0.0
        objective_evaluations = 0

        def evaluate_objective(values: np.ndarray) -> np.ndarray:
            nonlocal objective_evaluations
            result = np.asarray(objective(values), dtype=np.float64)
            if result.shape != (len(values),):
                raise ValueError("objective must return one value per particle")
            objective_evaluations += len(values)
            return result

        def emit_trace(
            event: str,
            *,
            step: int,
            timestep: int,
            terminal: bool,
        ) -> None:
            if trace_callback is None:
                return
            trace_callback(
                {
                    "event": str(event),
                    "step": int(step),
                    "timestep": int(timestep),
                    "terminal": bool(terminal),
                    "beta": float(beta),
                    "gamma": float(gamma),
                    "objective_evaluations": int(objective_evaluations),
                    "particles": decisions.copy(),
                    "energy": energy.copy(),
                    "violation": (
                        np.zeros(self.num_particles, dtype=np.float64)
                        if violation is None
                        else violation.copy()
                    ),
                    "genealogy": genealogy.copy(),
                }
            )

        with torch.inference_mode():
            first_timestep = torch.full(
                (self.num_particles,),
                num_timesteps - 1,
                dtype=torch.long,
                device=state.device,
            )
            cached_output = diffusion.p_mean_variance(
                model,
                state,
                first_timestep,
                condition=float(condition),
            )
            decisions, energy = _evaluate_energy(
                cached_output["pred_xstart"],
                evaluate_objective,
                model_to_decision,
                self.num_particles,
            )
            violation: np.ndarray | None = None
            if constraint_bridge is not None:
                violation = _evaluate_violation(
                    decisions,
                    constraint_bridge,
                    self.num_particles,
                )
            emit_trace(
                "initial_prediction",
                step=0,
                timestep=num_timesteps - 1,
                terminal=False,
            )

            for step, timestep_value in enumerate(
                range(num_timesteps - 1, -1, -1), start=1
            ):
                timestep = torch.full(
                    (self.num_particles,),
                    timestep_value,
                    dtype=torch.long,
                    device=state.device,
                )
                noise = torch.randn(
                    state.shape,
                    dtype=state.dtype,
                    device=state.device,
                    generator=generator,
                )
                transition = diffusion.p_sample_from_output(
                    state,
                    timestep,
                    cached_output,
                    eta=self.eta,
                    noise=noise,
                )
                child_state = transition["sample"]
                if not torch.isfinite(child_state).all():
                    raise FloatingPointError(
                        "reverse diffusion transition contains non-finite values"
                    )

                if timestep_value == 0:
                    child_output = None
                    child_prediction = child_state
                else:
                    child_timestep = torch.full(
                        (self.num_particles,),
                        timestep_value - 1,
                        dtype=torch.long,
                        device=state.device,
                    )
                    child_output = diffusion.p_mean_variance(
                        model,
                        child_state,
                        child_timestep,
                        condition=float(condition),
                    )
                    child_prediction = child_output["pred_xstart"]
                child_decisions, child_energy = _evaluate_energy(
                    child_prediction,
                    evaluate_objective,
                    model_to_decision,
                    self.num_particles,
                )
                child_violation = (
                    _evaluate_violation(
                        child_decisions,
                        constraint_bridge,
                        self.num_particles,
                    )
                    if constraint_bridge is not None
                    else None
                )

                time_log_weight = -beta * (child_energy - energy)
                if constraint_bridge is not None:
                    assert violation is not None and child_violation is not None
                    time_log_weight -= gamma * (child_violation - violation)
                (
                    child_state,
                    child_output,
                    child_decisions,
                    child_energy,
                    genealogy,
                    time_ess,
                    time_unique,
                    time_indices,
                ) = self._resample(
                    log_weights=time_log_weight,
                    state=child_state,
                    cached_output=child_output,
                    decisions=child_decisions,
                    energy=child_energy,
                    genealogy=genealogy,
                    rng=resampling_rng,
                )
                if child_violation is not None:
                    child_violation = child_violation[time_indices].copy()

                progress = step / num_timesteps
                constraint_increment = 0.0
                constraint_cess = float(self.num_particles)
                constraint_ess = float(self.num_particles)
                constraint_unique = 1.0
                gamma_cap = 0.0
                if constraint_bridge is not None:
                    assert child_violation is not None
                    gamma_cap = (
                        constraint_bridge.penalty_target
                        * progress**constraint_bridge.schedule_power
                    )
                    gamma_remaining = max(0.0, gamma_cap - gamma)
                    constraint_increment, constraint_cess = choose_beta_increment(
                        energy=child_violation,
                        remaining=gamma_remaining,
                        cess_target=constraint_bridge.cess_target,
                        tolerance=self.beta_search_tolerance,
                    )
                    (
                        child_state,
                        child_output,
                        child_decisions,
                        child_energy,
                        genealogy,
                        constraint_ess,
                        constraint_unique,
                        constraint_indices,
                    ) = self._resample(
                        log_weights=-constraint_increment * child_violation,
                        state=child_state,
                        cached_output=child_output,
                        decisions=child_decisions,
                        energy=child_energy,
                        genealogy=genealogy,
                        rng=resampling_rng,
                    )
                    child_violation = child_violation[
                        constraint_indices
                    ].copy()
                    gamma = min(gamma_cap, gamma + constraint_increment)

                beta_cap = self.beta_target * progress**self.beta_schedule_power
                remaining = max(0.0, beta_cap - beta)
                beta_increment, cess = choose_beta_increment(
                    energy=child_energy,
                    remaining=remaining,
                    cess_target=self.cess_target,
                    tolerance=self.beta_search_tolerance,
                )
                beta_log_weight = -beta_increment * child_energy
                (
                    child_state,
                    child_output,
                    child_decisions,
                    child_energy,
                    genealogy,
                    beta_ess,
                    beta_unique,
                    beta_indices,
                ) = self._resample(
                    log_weights=beta_log_weight,
                    state=child_state,
                    cached_output=child_output,
                    decisions=child_decisions,
                    energy=child_energy,
                    genealogy=genealogy,
                    rng=resampling_rng,
                )
                if child_violation is not None:
                    child_violation = child_violation[beta_indices].copy()
                beta = min(beta_cap, beta + beta_increment)
                history.append(
                    {
                        "step": float(step),
                        "timestep": float(timestep_value),
                        "mode": "path",
                        "beta": float(beta),
                        "beta_increment": float(beta_increment),
                        "beta_cap": float(beta_cap),
                        "gamma": float(gamma),
                        "gamma_increment": float(constraint_increment),
                        "gamma_cap": float(gamma_cap),
                        "constraint_cess": float(constraint_cess),
                        "constraint_ess": float(constraint_ess),
                        "constraint_unique_ancestor_fraction": float(
                            constraint_unique
                        ),
                        "cess": float(cess),
                        "time_ess": float(time_ess),
                        "beta_ess": float(beta_ess),
                        "time_unique_ancestor_fraction": float(time_unique),
                        "beta_unique_ancestor_fraction": float(beta_unique),
                        "genealogy_fraction": float(
                            len(np.unique(genealogy)) / self.num_particles
                        ),
                        "terminal": bool(timestep_value == 0),
                        "hard_feasible_count": (
                            int(
                                np.sum(
                                    child_violation
                                    <= constraint_bridge.feasibility_tolerance
                                )
                            )
                            if constraint_bridge is not None
                            and child_violation is not None
                            else self.num_particles
                        ),
                        **_objective_summary(child_energy),
                    }
                )
                state = child_state
                cached_output = child_output
                decisions = child_decisions
                energy = child_energy
                violation = child_violation
                emit_trace(
                    "reverse_step",
                    step=step,
                    timestep=timestep_value,
                    terminal=bool(timestep_value == 0),
                )

        assert decisions is not None and energy is not None
        terminal_constraint_stage = 0
        if constraint_bridge is not None and constraint_bridge.hard_terminal:
            assert violation is not None
            while gamma < constraint_bridge.penalty_target:
                terminal_constraint_stage += 1
                if (
                    terminal_constraint_stage
                    > constraint_bridge.max_terminal_steps
                ):
                    raise RuntimeError(
                        "terminal constraint tempering did not reach penalty_target"
                    )
                remaining_gamma = constraint_bridge.penalty_target - gamma
                if remaining_gamma <= self.beta_search_tolerance:
                    constraint_increment = remaining_gamma
                    constraint_cess = conditional_ess(
                        -violation, constraint_increment
                    )
                else:
                    (
                        constraint_increment,
                        constraint_cess,
                    ) = choose_beta_increment(
                        energy=violation,
                        remaining=remaining_gamma,
                        cess_target=constraint_bridge.cess_target,
                        tolerance=self.beta_search_tolerance,
                    )
                if constraint_increment <= 0.0:
                    raise RuntimeError(
                        "terminal constraint tempering stalled"
                    )
                (
                    state,
                    cached_output,
                    decisions,
                    energy,
                    genealogy,
                    constraint_ess,
                    constraint_unique,
                    constraint_indices,
                ) = self._resample(
                    log_weights=-constraint_increment * violation,
                    state=state,
                    cached_output=cached_output,
                    decisions=decisions,
                    energy=energy,
                    genealogy=genealogy,
                    rng=resampling_rng,
                )
                violation = violation[constraint_indices].copy()
                gamma = min(
                    constraint_bridge.penalty_target,
                    gamma + constraint_increment,
                )
                history.append(
                    {
                        "step": float(
                            num_timesteps + terminal_constraint_stage
                        ),
                        "timestep": -1.0,
                        "mode": "terminal_constraint_tempering",
                        "beta": float(beta),
                        "beta_increment": 0.0,
                        "beta_cap": float(self.beta_target),
                        "gamma": float(gamma),
                        "gamma_increment": float(constraint_increment),
                        "gamma_cap": float(
                            constraint_bridge.penalty_target
                        ),
                        "constraint_cess": float(constraint_cess),
                        "constraint_ess": float(constraint_ess),
                        "cess": float(self.num_particles),
                        "time_ess": float(self.num_particles),
                        "beta_ess": float(self.num_particles),
                        "time_unique_ancestor_fraction": 1.0,
                        "constraint_unique_ancestor_fraction": float(
                            constraint_unique
                        ),
                        "beta_unique_ancestor_fraction": 1.0,
                        "genealogy_fraction": float(
                            len(np.unique(genealogy))
                            / self.num_particles
                        ),
                        "terminal": True,
                        "hard_feasible_count": int(
                            np.sum(
                                violation
                                <= constraint_bridge.feasibility_tolerance
                            )
                        ),
                        **_objective_summary(energy),
                    }
                )
                emit_trace(
                    "terminal_constraint_tempering",
                    step=num_timesteps + terminal_constraint_stage,
                    timestep=-1,
                    terminal=True,
                )
        terminal_stage = 0
        while beta < self.beta_target:
            terminal_stage += 1
            if terminal_stage > self.max_terminal_tempering_steps:
                raise RuntimeError(
                    "terminal tempering did not reach beta_target; increase "
                    "max_terminal_tempering_steps"
                )
            remaining = self.beta_target - beta
            if remaining <= self.beta_search_tolerance:
                beta_increment = remaining
                cess = conditional_ess(-energy, beta_increment)
            else:
                beta_increment, cess = choose_beta_increment(
                    energy=energy,
                    remaining=remaining,
                    cess_target=self.cess_target,
                    tolerance=self.beta_search_tolerance,
                )
            if beta_increment <= 0.0:
                raise RuntimeError("terminal beta tempering stalled")
            (
                state,
                cached_output,
                decisions,
                energy,
                genealogy,
                beta_ess,
                beta_unique,
                beta_indices,
            ) = self._resample(
                log_weights=-beta_increment * energy,
                state=state,
                cached_output=cached_output,
                decisions=decisions,
                energy=energy,
                genealogy=genealogy,
                rng=resampling_rng,
            )
            if violation is not None:
                violation = violation[beta_indices].copy()
            beta = min(self.beta_target, beta + beta_increment)
            history.append(
                {
                    "step": float(
                        num_timesteps
                        + terminal_constraint_stage
                        + terminal_stage
                    ),
                    "timestep": -1.0,
                    "mode": "terminal_tempering",
                    "beta": float(beta),
                    "beta_increment": float(beta_increment),
                    "beta_cap": float(self.beta_target),
                    "gamma": float(gamma),
                    "gamma_increment": 0.0,
                    "gamma_cap": (
                        float(constraint_bridge.penalty_target)
                        if constraint_bridge is not None
                        else 0.0
                    ),
                    "cess": float(cess),
                    "time_ess": float(self.num_particles),
                    "beta_ess": float(beta_ess),
                    "time_unique_ancestor_fraction": 1.0,
                    "beta_unique_ancestor_fraction": float(beta_unique),
                    "genealogy_fraction": float(
                        len(np.unique(genealogy)) / self.num_particles
                    ),
                    "terminal": True,
                    "hard_feasible_count": (
                        int(
                            np.sum(
                                violation
                                <= constraint_bridge.feasibility_tolerance
                            )
                        )
                        if constraint_bridge is not None
                        and violation is not None
                        else self.num_particles
                    ),
                    **_objective_summary(energy),
                }
            )
            emit_trace(
                "terminal_tempering",
                step=(
                    num_timesteps
                    + terminal_constraint_stage
                    + terminal_stage
                ),
                timestep=-1,
                terminal=True,
            )
        if constraint_bridge is not None and constraint_bridge.hard_terminal:
            assert violation is not None
            feasible = (
                violation <= constraint_bridge.feasibility_tolerance
            )
            hard_feasible_count = int(np.sum(feasible))
            if hard_feasible_count == 0:
                raise InfeasibleTerminalPopulationError(
                    "constraint bridge found no hard-feasible terminal particle"
                )
            (
                state,
                cached_output,
                decisions,
                energy,
                genealogy,
                hard_ess,
                hard_unique,
                hard_indices,
            ) = self._resample(
                log_weights=np.where(feasible, 0.0, -np.inf),
                state=state,
                cached_output=cached_output,
                decisions=decisions,
                energy=energy,
                genealogy=genealogy,
                rng=resampling_rng,
            )
            violation = violation[hard_indices].copy()
            history.append(
                {
                    "step": float(
                        num_timesteps
                        + terminal_constraint_stage
                        + terminal_stage
                        + 1
                    ),
                    "timestep": -1.0,
                    "mode": "terminal_hard_constraint",
                    "beta": float(beta),
                    "beta_increment": 0.0,
                    "beta_cap": float(self.beta_target),
                    "gamma": float(gamma),
                    "gamma_increment": 0.0,
                    "gamma_cap": float(
                        constraint_bridge.penalty_target
                    ),
                    "constraint_cess": float(hard_ess),
                    "constraint_ess": float(hard_ess),
                    "cess": float(self.num_particles),
                    "time_ess": float(self.num_particles),
                    "beta_ess": float(self.num_particles),
                    "time_unique_ancestor_fraction": 1.0,
                    "constraint_unique_ancestor_fraction": float(
                        hard_unique
                    ),
                    "beta_unique_ancestor_fraction": 1.0,
                    "genealogy_fraction": float(
                        len(np.unique(genealogy)) / self.num_particles
                    ),
                    "terminal": True,
                    "hard_feasible_count": hard_feasible_count,
                    **_objective_summary(energy),
                }
            )
            emit_trace(
                "terminal_hard_constraint",
                step=(
                    num_timesteps
                    + terminal_constraint_stage
                    + terminal_stage
                    + 1
                ),
                timestep=-1,
                terminal=True,
            )
        order = np.argsort(energy)
        archive = decisions[order[: min(self.archive_size, len(decisions))]].copy()
        return FKCResult(
            particles=decisions.copy(),
            archive=archive,
            history=history,
            objective_evaluations=objective_evaluations,
        )
