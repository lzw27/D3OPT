"""Joint-potential, ESS-triggered path-space Feynman--Kac sampler."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import torch

from guided_diffusion.fkc_sampler import (
    ConstraintBridge,
    FKCResult,
    InfeasibleTerminalPopulationError,
    _evaluate_energy,
    _evaluate_violation,
    _index_population,
    _objective_summary,
    _weights_from_log,
    systematic_resample,
    weighted_conditional_ess,
)


ObjectiveFunction = Callable[[np.ndarray], np.ndarray]
DecisionTransform = Callable[[torch.Tensor], np.ndarray]


class JointPathSpaceFKCSampler:
    """Path-space FKC with one joint potential and adaptive resampling.

    The sampler tracks normalized importance weights between reverse steps and
    only resamples when their ESS falls below ``resample_ess_threshold``.
    Objective and constraint tempering are combined into a single incremental
    potential, so one reverse transition can cause at most one ordinary
    resampling event.
    """

    _REQUIRED = {
        "num_particles",
        "beta_target",
        "cess_target",
        "beta_schedule_power",
        "beta_search_tolerance",
        "max_terminal_tempering_steps",
        "eta",
        "archive_size",
        "resample_ess_threshold",
        "constraint_start_fraction",
    }

    def __init__(self, cfg: dict[str, Any]):
        missing = sorted(self._REQUIRED.difference(cfg))
        if missing:
            raise ValueError(
                "missing joint path-space configuration keys: "
                + ", ".join(missing)
            )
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
        self.resample_ess_threshold = float(cfg["resample_ess_threshold"])
        self.constraint_start_fraction = float(cfg["constraint_start_fraction"])
        self._validate()

    def _validate(self) -> None:
        if self.num_particles <= 1:
            raise ValueError("num_particles must exceed one")
        if not np.isfinite(self.beta_target) or self.beta_target < 0.0:
            raise ValueError("beta_target must be nonnegative and finite")
        if not 0.0 < self.cess_target < 1.0:
            raise ValueError("cess_target must lie strictly between zero and one")
        if self.beta_schedule_power <= 0.0:
            raise ValueError("beta_schedule_power must be positive")
        if self.beta_search_tolerance <= 0.0:
            raise ValueError("beta_search_tolerance must be positive")
        if self.max_terminal_tempering_steps <= 0:
            raise ValueError("max_terminal_tempering_steps must be positive")
        if not 0.0 < self.eta <= 1.0:
            raise ValueError("path-space FKC requires stochastic 0 < eta <= 1")
        if self.archive_size <= 0:
            raise ValueError("archive_size must be positive")
        if not 0.0 < self.resample_ess_threshold <= 1.0:
            raise ValueError("resample_ess_threshold must lie in (0, 1]")
        if not 0.0 <= self.constraint_start_fraction < 1.0:
            raise ValueError("constraint_start_fraction must lie in [0, 1)")

    def _joint_scale(
        self,
        weights: np.ndarray,
        energy: np.ndarray,
        violation: np.ndarray,
        beta_remaining: float,
        gamma_remaining: float,
    ) -> tuple[float, float]:
        reward = -(
            float(beta_remaining) * np.asarray(energy, dtype=np.float64)
            + float(gamma_remaining) * np.asarray(violation, dtype=np.float64)
        )
        target = self.cess_target * self.num_particles
        full = weighted_conditional_ess(weights, reward, 1.0)
        if full >= target:
            return 1.0, float(full)
        lower, upper = 0.0, 1.0
        for _ in range(80):
            middle = 0.5 * (lower + upper)
            if weighted_conditional_ess(weights, reward, middle) >= target:
                lower = middle
            else:
                upper = middle
        return float(lower), float(
            weighted_conditional_ess(weights, reward, lower)
        )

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
        constraint_bridge: ConstraintBridge | None,
        terminal_violation: Callable[[np.ndarray], np.ndarray] | None = None,
        trace_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> FKCResult:
        if initial_noise.shape[0] != self.num_particles:
            raise ValueError("initial_noise particle count mismatch")
        if not torch.isfinite(initial_noise).all() or not np.isfinite(condition):
            raise ValueError("initial noise and condition must be finite")
        steps = int(diffusion.num_timesteps)
        if steps <= 0:
            raise ValueError("diffusion must contain at least one timestep")

        state = initial_noise.detach().clone()
        generator = torch.Generator(device=state.device)
        generator.manual_seed(int(torch_seed))
        genealogy = np.arange(self.num_particles, dtype=np.int64)
        weights = np.full(self.num_particles, 1.0 / self.num_particles)
        log_weights = np.log(weights)
        beta = 0.0
        gamma = 0.0
        objective_evaluations = 0
        history: list[dict[str, Any]] = []

        def evaluate(values: np.ndarray) -> np.ndarray:
            nonlocal objective_evaluations
            result = np.asarray(objective(values), dtype=np.float64)
            if result.shape != (len(values),) or not np.all(np.isfinite(result)):
                raise ValueError("objective must return one finite value per particle")
            objective_evaluations += len(values)
            return result

        def emit(event: str, *, step: int, timestep: int, terminal: bool) -> None:
            if trace_callback is None:
                return
            trace_callback(
                {
                    "event": event,
                    "step": int(step),
                    "timestep": int(timestep),
                    "terminal": bool(terminal),
                    "beta": float(beta),
                    "gamma": float(gamma),
                    "objective_evaluations": int(objective_evaluations),
                    "particles": decisions.copy(),
                    "energy": energy.copy(),
                    "violation": violation.copy(),
                    "genealogy": genealogy.copy(),
                    "weights": weights.copy(),
                }
            )

        def resample(
            *,
            cached_output: dict[str, Any] | None,
        ) -> tuple[dict[str, Any] | None, float, float]:
            nonlocal state, decisions, energy, violation, genealogy
            nonlocal weights, log_weights
            normalized, ess = _weights_from_log(log_weights)
            indices = systematic_resample(normalized, resampling_rng)
            unique = float(len(np.unique(indices)) / len(indices))
            (
                state,
                cached,
                decisions,
                energy,
                genealogy,
            ) = _index_population(
                state=state,
                cached_output=cached_output,
                decisions=decisions,
                energy=energy,
                genealogy=genealogy,
                indices=indices,
            )
            violation = violation[indices].copy()
            weights = np.full(self.num_particles, 1.0 / self.num_particles)
            log_weights = np.log(weights)
            return cached, float(ess), unique

        with torch.inference_mode():
            first_t = torch.full(
                (self.num_particles,), steps - 1, dtype=torch.long, device=state.device
            )
            cached_output = diffusion.p_mean_variance(
                model, state, first_t, condition=float(condition)
            )
            decisions, energy = _evaluate_energy(
                cached_output["pred_xstart"], evaluate, model_to_decision,
                self.num_particles,
            )
            violation = (
                _evaluate_violation(decisions, constraint_bridge, self.num_particles)
                if constraint_bridge is not None
                else np.zeros(self.num_particles, dtype=np.float64)
            )
            emit("initial_prediction", step=0, timestep=steps - 1, terminal=False)

            for step, timestep_value in enumerate(range(steps - 1, -1, -1), 1):
                timestep = torch.full(
                    (self.num_particles,), timestep_value,
                    dtype=torch.long, device=state.device,
                )
                noise = torch.randn(
                    state.shape, dtype=state.dtype, device=state.device,
                    generator=generator,
                )
                transition = diffusion.p_sample_from_output(
                    state, timestep, cached_output, eta=self.eta, noise=noise
                )
                state = transition["sample"]
                if timestep_value == 0:
                    cached_output = None
                    prediction = state
                else:
                    child_t = torch.full(
                        (self.num_particles,), timestep_value - 1,
                        dtype=torch.long, device=state.device,
                    )
                    cached_output = diffusion.p_mean_variance(
                        model, state, child_t, condition=float(condition)
                    )
                    prediction = cached_output["pred_xstart"]
                previous_energy = energy
                previous_violation = violation
                decisions, energy = _evaluate_energy(
                    prediction, evaluate, model_to_decision, self.num_particles
                )
                violation = (
                    _evaluate_violation(decisions, constraint_bridge, self.num_particles)
                    if constraint_bridge is not None
                    else np.zeros(self.num_particles, dtype=np.float64)
                )
                progress = step / steps
                beta_cap = self.beta_target * progress**self.beta_schedule_power
                if (
                    constraint_bridge is None
                    or progress <= self.constraint_start_fraction
                ):
                    gamma_cap = 0.0
                else:
                    adjusted = (progress - self.constraint_start_fraction) / (
                        1.0 - self.constraint_start_fraction
                    )
                    gamma_cap = constraint_bridge.penalty_target * adjusted ** (
                        constraint_bridge.schedule_power
                    )
                beta_increment = max(0.0, beta_cap - beta)
                gamma_increment = max(0.0, gamma_cap - gamma)
                log_weights += (
                    -beta * (energy - previous_energy)
                    -gamma * (violation - previous_violation)
                    -beta_increment * energy
                    -gamma_increment * violation
                )
                weights, ess = _weights_from_log(log_weights)
                beta += beta_increment
                gamma += gamma_increment
                did_resample = ess < self.resample_ess_threshold * self.num_particles
                unique = 1.0
                if did_resample:
                    cached_output, ess, unique = resample(cached_output=cached_output)
                history.append(
                    {
                        "step": float(step), "timestep": float(timestep_value),
                        "mode": "joint_path", "beta": float(beta),
                        "gamma": float(gamma), "beta_increment": float(beta_increment),
                        "gamma_increment": float(gamma_increment),
                        "cess": float(ess), "ess": float(ess),
                        "resampled": bool(did_resample),
                        "unique_ancestor_fraction": float(unique),
                        "genealogy_fraction": float(len(np.unique(genealogy)) / self.num_particles),
                        "terminal": bool(timestep_value == 0),
                        "hard_feasible_count": (
                            int(
                                np.sum(
                                    violation
                                    <= constraint_bridge.feasibility_tolerance
                                )
                            )
                            if constraint_bridge is not None
                            else None
                        ),
                        **_objective_summary(energy),
                    }
                )
                emit("reverse_step", step=step, timestep=timestep_value, terminal=bool(timestep_value == 0))

        beta = self.beta_target
        if constraint_bridge is not None and constraint_bridge.hard_terminal:
            gamma = constraint_bridge.penalty_target
            hard_violation = (
                violation
                if terminal_violation is None
                else np.asarray(terminal_violation(decisions), dtype=np.float64)
            )
            if hard_violation.shape != (self.num_particles,) or not np.all(
                np.isfinite(hard_violation)
            ) or np.any(hard_violation < 0.0):
                raise ValueError(
                    "terminal_violation must return one finite nonnegative value per particle"
                )
            feasible = hard_violation <= constraint_bridge.feasibility_tolerance
            if not np.any(feasible):
                raise InfeasibleTerminalPopulationError(
                    "joint path constraint bridge found no hard-feasible terminal particle"
                )
            log_weights = np.where(feasible, log_weights, -np.inf)
            cached_output, hard_ess, unique = resample(cached_output=cached_output)
            history.append(
                {
                    "step": float(steps + 1), "timestep": -1.0,
                    "mode": "terminal_hard_constraint", "beta": float(beta),
                    "gamma": float(gamma), "beta_increment": 0.0,
                    "gamma_increment": 0.0, "cess": float(self.num_particles),
                    "ess": float(hard_ess), "resampled": True,
                    "unique_ancestor_fraction": float(unique),
                    "genealogy_fraction": float(len(np.unique(genealogy)) / self.num_particles),
                    "terminal": True, "hard_feasible_count": int(np.sum(feasible)),
                    **_objective_summary(energy),
                }
            )
            emit("terminal_hard_constraint", step=steps + 1, timestep=-1, terminal=True)
        order = np.argsort(energy)
        return FKCResult(
            particles=decisions.copy(),
            archive=decisions[order[: self.archive_size]].copy(),
            history=history,
            objective_evaluations=int(objective_evaluations),
        )
