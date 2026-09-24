"""Standard 10-unit chance-constrained economic dispatch with valve points."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.stats import beta as beta_distribution


DEFAULT_CONSTRAINT_CONFIG = Path("configs/problems/cced_vpe_10_constraints.yaml")
DEFAULT_OBJECTIVE_CONFIG = Path("configs/objectives/cced_vpe_10.yaml")


def _finite_vector(document: dict, key: str, dimension: int | None = None) -> np.ndarray:
    values = np.asarray(document[key], dtype=np.float64)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError(f"{key} must be a finite vector")
    if dimension is not None and values.shape != (dimension,):
        raise ValueError(f"{key} must have shape ({dimension},)")
    return values


@dataclass(frozen=True)
class CCEDConstraints:
    p_min: np.ndarray
    p_max: np.ndarray
    demand_mw: float
    wind_rated_mw: float
    wind_alpha: float
    wind_beta: float
    model_dimension: int
    source: str

    def __post_init__(self) -> None:
        p_min = np.asarray(self.p_min, dtype=np.float64)
        p_max = np.asarray(self.p_max, dtype=np.float64)
        if p_min.ndim != 1 or p_max.shape != p_min.shape or len(p_min) == 0:
            raise ValueError("CCED generator bounds have invalid shapes")
        if not np.all(np.isfinite(p_min)) or not np.all(np.isfinite(p_max)):
            raise ValueError("CCED generator bounds must be finite")
        if np.any(p_max <= p_min):
            raise ValueError("CCED upper bounds must exceed lower bounds")
        if not np.isfinite(self.demand_mw) or self.demand_mw <= 0.0:
            raise ValueError("CCED demand must be positive and finite")
        if not np.isfinite(self.wind_rated_mw) or self.wind_rated_mw <= 0.0:
            raise ValueError("CCED wind rating must be positive and finite")
        if self.wind_alpha <= 0.0 or self.wind_beta <= 0.0:
            raise ValueError("CCED beta shape parameters must be positive")
        if self.model_dimension < len(p_min):
            raise ValueError("CCED model dimension cannot be smaller than unit count")
        object.__setattr__(self, "p_min", p_min.copy())
        object.__setattr__(self, "p_max", p_max.copy())

    @property
    def dimension(self) -> int:
        return len(self.p_min)

    @property
    def span(self) -> np.ndarray:
        return self.p_max - self.p_min

    def normalized_to_physical(self, values: np.ndarray) -> np.ndarray:
        normalized = np.asarray(values, dtype=np.float64)
        if normalized.shape[-1] not in {self.dimension, self.model_dimension}:
            raise ValueError("CCED normalized decision dimension mismatch")
        physical_part = normalized[..., : self.dimension]
        return self.p_min + 0.5 * (physical_part + 1.0) * self.span

    def physical_to_normalized(self, values: np.ndarray) -> np.ndarray:
        physical = np.asarray(values, dtype=np.float64)
        if physical.shape[-1] != self.dimension:
            raise ValueError("CCED physical decision dimension mismatch")
        return 2.0 * (physical - self.p_min) / self.span - 1.0

    def pad_normalized(self, values: np.ndarray) -> np.ndarray:
        normalized = np.asarray(values, dtype=np.float64)
        if normalized.shape[-1] != self.dimension:
            raise ValueError("CCED padding requires one coordinate per generator")
        result = np.zeros((*normalized.shape[:-1], self.model_dimension), dtype=np.float64)
        result[..., : self.dimension] = normalized
        return result

    def exact_condition(self, normalized: np.ndarray) -> np.ndarray:
        values = np.atleast_2d(np.asarray(normalized, dtype=np.float64))
        physical = self.normalized_to_physical(values)
        threshold = (self.demand_mw - physical.sum(axis=1)) / self.wind_rated_mw
        cdf = beta_distribution.cdf(
            np.clip(threshold, 0.0, 1.0), self.wind_alpha, self.wind_beta
        )
        probability = 1.0 - cdf
        probability[threshold <= 0.0] = 1.0
        probability[threshold >= 1.0] = 0.0
        return probability

    def empirical_condition(
        self, normalized: np.ndarray, wind_scenarios: np.ndarray
    ) -> np.ndarray:
        values = np.atleast_2d(np.asarray(normalized, dtype=np.float64))
        wind = np.asarray(wind_scenarios, dtype=np.float64).reshape(-1)
        if len(wind) == 0 or not np.all(np.isfinite(wind)):
            raise ValueError("CCED wind scenarios must be nonempty and finite")
        physical = self.normalized_to_physical(values)
        threshold = self.demand_mw - physical.sum(axis=1)
        return np.mean(wind[:, None] >= threshold[None, :], axis=0)

    def violation(self, normalized: np.ndarray, rho: float) -> np.ndarray:
        values = np.atleast_2d(np.asarray(normalized, dtype=np.float64))
        probability_shortfall = np.maximum(0.0, 1.0 - float(rho) - self.exact_condition(values))
        bound_excess = np.maximum(
            np.abs(values[:, : self.dimension]) - 1.0, 0.0
        ).max(axis=1)
        return probability_shortfall + bound_excess

    def required_thermal_generation(self, rho: float) -> float:
        quantile = self.wind_rated_mw * beta_distribution.ppf(
            float(rho), self.wind_alpha, self.wind_beta
        )
        return float(self.demand_mw - quantile)

    def project_normalized(self, normalized: np.ndarray, rho: float) -> np.ndarray:
        vector = np.asarray(normalized, dtype=np.float64).reshape(-1)
        if vector.shape not in {(self.dimension,), (self.model_dimension,)}:
            raise ValueError("CCED projection dimension mismatch")
        physical = self.normalized_to_physical(
            np.clip(vector[: self.dimension], -1.0, 1.0)
        )
        required = self.required_thermal_generation(rho)
        deficit = required - float(physical.sum())
        if deficit > 0.0:
            headroom = self.p_max - physical
            if float(headroom.sum()) + 1e-10 < deficit:
                raise RuntimeError("CCED projection target exceeds generation capacity")
            active = headroom > 1e-12
            while deficit > 1e-10 and np.any(active):
                increment = min(deficit / int(np.sum(active)), float(headroom[active].min()))
                physical[active] += increment
                deficit -= increment * int(np.sum(active))
                headroom = self.p_max - physical
                active = headroom > 1e-12
        normalized_physical = np.clip(
            self.physical_to_normalized(physical), -1.0, 1.0
        )
        return self.pad_normalized(normalized_physical)


@dataclass(frozen=True)
class CCEDVPEProblem:
    constraints: CCEDConstraints
    cost_constant: np.ndarray
    cost_linear: np.ndarray
    cost_quadratic: np.ndarray
    valve_amplitude: np.ndarray
    valve_frequency: np.ndarray
    objective_offset: float
    objective_scale: float
    objective_source: str

    def __post_init__(self) -> None:
        dimension = self.constraints.dimension
        for name in (
            "cost_constant",
            "cost_linear",
            "cost_quadratic",
            "valve_amplitude",
            "valve_frequency",
        ):
            values = np.asarray(getattr(self, name), dtype=np.float64)
            if values.shape != (dimension,) or not np.all(np.isfinite(values)):
                raise ValueError(f"CCED {name} must be a finite length-{dimension} vector")
            object.__setattr__(self, name, values.copy())
        if self.objective_scale <= 0.0 or not np.isfinite(self.objective_scale):
            raise ValueError("CCED objective scale must be positive and finite")

    def __getattr__(self, name: str):
        return getattr(self.constraints, name)

    def raw_cost(self, normalized: np.ndarray) -> np.ndarray:
        values = np.atleast_2d(np.asarray(normalized, dtype=np.float64))
        physical = self.normalized_to_physical(values)
        valve = self.valve_amplitude * np.abs(
            np.sin(self.valve_frequency * (self.p_min - physical))
        )
        return np.sum(
            self.cost_constant
            + self.cost_linear * physical
            + self.cost_quadratic * np.square(physical)
            + valve,
            axis=1,
        )

    def objective(self, normalized: np.ndarray) -> np.ndarray:
        return (self.raw_cost(normalized) - self.objective_offset) / self.objective_scale

    def gradient_torch(self, normalized: torch.Tensor) -> torch.Tensor:
        span = torch.as_tensor(self.span, dtype=normalized.dtype, device=normalized.device)
        p_min = torch.as_tensor(self.p_min, dtype=normalized.dtype, device=normalized.device)
        physical_part = normalized[..., : self.dimension]
        physical = p_min + 0.5 * (physical_part + 1.0) * span
        linear = torch.as_tensor(self.cost_linear, dtype=normalized.dtype, device=normalized.device)
        quadratic = torch.as_tensor(self.cost_quadratic, dtype=normalized.dtype, device=normalized.device)
        amplitude = torch.as_tensor(self.valve_amplitude, dtype=normalized.dtype, device=normalized.device)
        frequency = torch.as_tensor(self.valve_frequency, dtype=normalized.dtype, device=normalized.device)
        angle = frequency * (p_min - physical)
        physical_gradient = (
            linear
            + 2.0 * quadratic * physical
            - amplitude * frequency * torch.sign(torch.sin(angle)) * torch.cos(angle)
        )
        generator_gradient = physical_gradient * (
            0.5 * span / float(self.objective_scale)
        )
        result = torch.zeros_like(normalized)
        result[..., : self.dimension] = generator_gradient
        return result


def load_cced_constraints(path: Path = DEFAULT_CONSTRAINT_CONFIG) -> CCEDConstraints:
    document = yaml.safe_load(Path(path).read_text())
    p_min = _finite_vector(document, "p_min")
    p_max = _finite_vector(document, "p_max", len(p_min))
    wind = document["wind"]
    if wind.get("distribution") != "beta":
        raise ValueError("CCED currently requires beta-distributed wind power")
    return CCEDConstraints(
        p_min=p_min,
        p_max=p_max,
        demand_mw=float(document["demand_mw"]),
        wind_rated_mw=float(wind["rated_mw"]),
        wind_alpha=float(wind["alpha"]),
        wind_beta=float(wind["beta"]),
        model_dimension=int(document["model_dimension"]),
        source=str(document["source"]),
    )


def load_cced_vpe_problem(
    constraint_path: Path = DEFAULT_CONSTRAINT_CONFIG,
    objective_path: Path = DEFAULT_OBJECTIVE_CONFIG,
) -> CCEDVPEProblem:
    constraints = load_cced_constraints(constraint_path)
    document = yaml.safe_load(Path(objective_path).read_text())
    dimension = constraints.dimension
    return CCEDVPEProblem(
        constraints=constraints,
        cost_constant=_finite_vector(document, "constant", dimension),
        cost_linear=_finite_vector(document, "linear", dimension),
        cost_quadratic=_finite_vector(document, "quadratic", dimension),
        valve_amplitude=_finite_vector(document, "valve_amplitude", dimension),
        valve_frequency=_finite_vector(document, "valve_frequency", dimension),
        objective_offset=float(document["offset"]),
        objective_scale=float(document["scale"]),
        objective_source=str(document["source"]),
    )
