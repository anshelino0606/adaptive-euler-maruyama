"""Original dyadic adaptive Euler plus fixed EM baseline and tamed reference.

The time lattice is for exact comparison of dyadic endpoints, not a time
discretisation of the Brownian path. No increment is generated on unused ticks.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import lcm

import numpy as np

TICK_BITS = 44
TICKS = 1 << TICK_BITS


def _time_fraction(t):
    if not np.isfinite(t) or t <= 0:
        raise ValueError("Time must be finite and positive.")
    # Keep exact binary dyadics, otherwise honour a simple decimal such as 0.2.
    if float(t) * TICKS == round(float(t) * TICKS):
        return Fraction(int(round(float(t) * TICKS)), TICKS)
    return Fraction(str(t))


def time_scale(*times):
    """Common rational time lattice, preserving dyadic subdivisions of H=0.2."""
    scale = TICKS
    for t in times:
        denominator = _time_fraction(t).denominator
        scale = lcm(scale, denominator)
    if scale > 2**62:
        raise ValueError("Time parameters require an impractically fine common lattice.")
    return scale


def ticks(t, scale=TICKS):
    val = _time_fraction(t) * scale
    if val.denominator != 1 or val < 1 or val >= 2**63:
        raise ValueError("Time is not representable within the common time lattice.")
    return int(val)


@dataclass(frozen=True)
class Scheme:
    kind: str
    hmax: float
    tau: float | None = None
    initial_k: int = 0

    def __post_init__(self):
        if self.kind not in {"adaptive", "euler", "tamed_reference"}:
            raise ValueError("Unknown scheme.")
        h = ticks(self.hmax, time_scale(self.hmax))
        if self.kind == "adaptive":
            if self.tau is None or not np.isfinite(self.tau) or self.tau <= 0:
                raise ValueError("Positive tolerance required.")
            if (
                not isinstance(self.initial_k, int)
                or self.initial_k < 0
                or (h >> self.initial_k) == 0
                or ((h >> self.initial_k) << self.initial_k) != h
            ):
                raise ValueError("Invalid initial index.")

    @classmethod
    def adaptive(cls, tau, hmax=0.125, initial_k=None):
        if not np.isfinite(tau) or tau <= 0 or not np.isfinite(hmax) or hmax <= 0:
            raise ValueError("Tolerance and maximum step must be positive and finite.")
        # choose h_-1 <= tau^2; removes a potential initial-step artefact
        if initial_k is None:
            initial_k = max(0, int(np.ceil(np.log2(hmax) - 2 * np.log2(tau))))
        return cls("adaptive", hmax, tau, initial_k)

    @classmethod
    def capped(cls, tau, hmax=0.125):
        if not np.isfinite(tau) or tau <= 0 or not np.isfinite(hmax) or hmax <= 0:
            raise ValueError("Tolerance and maximum step must be positive and finite.")
        cap = 2.0 ** np.floor(np.log2(min(tau, hmax)))
        return cls("adaptive", float(cap), tau, 0)

    @classmethod
    def euler(cls, h):
        return cls("euler", h)

    @classmethod
    def reference(cls, h):
        return cls("tamed_reference", h)

    def propose(self, model, x, previous, scale):
        return select_step(model, self, x, previous, scale)

    def advance(self, model, x, h, dw, drift):
        return update(model, self, x, h, dw, drift)


def select_step(model, scheme, x, k_prev, scale=None):
    """Choose nominal (unclipped) step. Return ticks, index and drift evaluations.

    k >= max(0,k_prev-1) is the correct inequality in the paper.
    Each dyadic candidate is tested; no monotonicity of the error is assumed.
    """
    x = np.asarray(x, float)
    if x.ndim != 2 or len(x) != len(k_prev):
        raise ValueError("Expected batched states and previous indices.")
    if scale is None:
        scale = time_scale(scheme.hmax)
    base = ticks(scheme.hmax, scale)
    m = len(x)
    f = model.drift(x)
    if not np.isfinite(f).all():
        raise FloatingPointError("Nonfinite drift.")
    if scheme.kind != "adaptive":
        return (
            np.full(m, base, dtype=np.int64),
            np.zeros(m, dtype=np.int64),
            np.ones(m, dtype=np.int64),
            f,
        )
    k = np.maximum(np.asarray(k_prev, dtype=np.int64) - 1, 0)
    count = np.ones(m, dtype=np.int64)  # f(x) evaluated once, cached for step
    h = np.zeros(m, dtype=np.int64)
    todo = np.arange(m)
    while todo.size:
        ht = base >> k[todo]
        if np.any(ht == 0) or np.any((ht << k[todo]) != base):
            raise RuntimeError("Adaptive step below time-lattice resolution; no silent floor.")
        pred = x[todo] + (ht / scale)[:, None] * f[todo]
        with np.errstate(over="ignore", invalid="ignore"):
            err = np.linalg.norm(model.drift(pred) - f[todo], axis=1)
        count[todo] += 1
        good = np.isfinite(err) & (err <= scheme.tau)
        h[todo[good]] = ht[good]
        todo = todo[~good]
        k[todo] += 1
    return h, k, count, f


def update(model, scheme, x, h, dw, f):
    """One numerical update with the accepted physical step and aggregate noise."""
    h = np.asarray(h)[:, None]
    if scheme.kind == "tamed_reference":
        # Reference only: drift-tamed Euler, not a method from the 2006 paper.
        f = f / (1 + h * np.linalg.norm(f, axis=1, keepdims=True))
    with np.errstate(over="ignore", invalid="ignore"):
        out = x + h * f + model.noise(x, dw)
    return out
