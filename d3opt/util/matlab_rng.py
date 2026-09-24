"""MATLAB-compatible ``rng(seed); randn`` for reproducible data generation."""

from __future__ import annotations

import math

import numpy as np


class MatlabNormalRNG:
    """MT19937 plus MATLAB's 256-layer Ziggurat normal transform."""

    _R = 3.65415288536101
    _INV_R = 0.273661237329758
    _AREA = 0.00492867323399

    def __init__(self, seed: int):
        self._rng = np.random.RandomState(seed)
        self._boundaries = np.zeros(257, dtype=np.float64)
        self._boundaries[255] = self._R
        self._boundaries[256] = self._AREA / math.exp(-0.5 * self._R**2)
        previous = self._R
        for index in range(254, 0, -1):
            current = math.sqrt(
                -2.0
                * math.log(
                    self._AREA / previous + math.exp(-0.5 * previous**2)
                )
            )
            self._boundaries[index] = current
            previous = current
        self._density = np.exp(-0.5 * self._boundaries**2)

    def _uint32(self) -> int:
        return int(self._rng.randint(0, 2**32, dtype=np.uint32))

    def _uniform(self) -> float:
        while True:
            first = self._uint32() >> 5
            second = self._uint32() >> 6
            value = (first * 67_108_864.0 + second) * 2.0**-53
            if value != 0.0:
                return value

    def _normal_scalar(self) -> float:
        while True:
            first = self._uint32()
            second = self._uint32()
            index = (second >> 24) + 1
            value = (
                ((first >> 3) * 16_777_216.0 + (second & 16_777_215))
                * 2.0**-52
                - 1.0
            ) * self._boundaries[index]
            if abs(value) <= self._boundaries[index - 1]:
                return float(value)
            if index < 256:
                uniform = self._uniform()
                threshold = self._density[index] + uniform * (
                    self._density[index - 1] - self._density[index]
                )
                if threshold < math.exp(-0.5 * value**2):
                    return float(value)
                continue
            while True:
                tail = math.log(self._uniform()) * self._INV_R
                if -2.0 * math.log(self._uniform()) > tail**2:
                    break
            return float(tail - self._R if value < 0.0 else self._R - tail)

    def standard_normal(
        self, size: int | tuple[int, ...], *, order: str = "C"
    ) -> np.ndarray:
        shape = (size,) if isinstance(size, int) else tuple(size)
        values = np.fromiter(
            (self._normal_scalar() for _ in range(math.prod(shape))),
            dtype=np.float64,
            count=math.prod(shape),
        )
        return values.reshape(shape, order=order)
