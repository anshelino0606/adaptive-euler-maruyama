"""Numerical resolution and sampling budgets for the double-well study."""

import math
from dataclasses import dataclass

from .schemes import Scheme


@dataclass(frozen=True)
class Study:
    paths: int
    levels: int
    reference_h: float
    pilot: int
    epsilon: float
    mlmc_levels: int
    hmax: float = 0.125
    tau0: float = 0.25
    horizon: float = 1.0
    sigma: float = 1.0
    batch: int = 1024
    capped: bool = False

    def __post_init__(self):
        if min(self.paths, self.levels, self.pilot, self.mlmc_levels) < 2 or self.batch < 1:
            raise ValueError(
                "Studies require at least two samples and levels, and a positive batch size."
            )
        for value in (
            self.reference_h,
            self.epsilon,
            self.hmax,
            self.tau0,
            self.horizon,
            self.sigma,
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(
                    "Resolution, budget and model parameters must be finite and positive."
                )

    def tolerances(self, count):
        return [self.tau0 * 2.0 ** (-i) for i in range(count)]

    def adaptive(self, tau):
        factory = Scheme.capped if self.capped else Scheme.adaptive
        return factory(tau, self.hmax)

    def hierarchy(self):
        return [self.adaptive(t) for t in self.tolerances(self.mlmc_levels)]


PROFILES = {
    "quick": Study(256, 4, 2**-9, 128, 0.04, 4),
    "standard": Study(4096, 5, 2**-11, 512, 0.015, 5),
    "full": Study(16384, 6, 2**-12, 2048, 0.0075, 6),
}
