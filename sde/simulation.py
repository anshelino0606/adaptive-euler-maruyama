"""Chronological Brownian coupling for batches of independent trajectories."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy import ndarray
from numpy.random import Generator

from .schemes import ticks, time_scale


class Model(Protocol):
    """State and noise arrays have shapes (paths, dimension) and (paths, noise_dimension)."""

    dimension: int
    noise_dimension: int

    def drift(self, x: ndarray) -> ndarray: ...
    def noise(self, x: ndarray, dw: ndarray) -> ndarray: ...


class Integrator(Protocol):
    """An integrator chooses endpoints before seeing the next noise increment."""

    hmax: float
    initial_k: int

    def propose(
        self, model: Model, x: ndarray, previous: ndarray, scale: int
    ) -> tuple[ndarray, ndarray, ndarray, ndarray]:
        """Return nominal ticks, index, evaluation count and cached drift."""
        ...

    def advance(
        self, model: Model, x: ndarray, h: ndarray, dw: ndarray, drift: ndarray
    ) -> ndarray: ...


@dataclass
class Result:
    final: ndarray
    steps: ndarray
    drift_evals: ndarray
    sum_h2: ndarray
    max_h: ndarray
    finite: ndarray
    brownian: ndarray

    @property
    def work(self) -> ndarray:
        """One unit per drift evaluation or completed update."""
        return self.drift_evals + self.steps


class _Batch:
    """Pending steps of one integrator. Only rows reaching their endpoint advance."""

    def __init__(
        self,
        model: Model,
        scheme: Integrator,
        x0: ndarray,
        size: int,
        end: int,
        scale: int,
        record: bool,
    ):
        self.model = model
        self.scheme = scheme
        self.end = end
        self.scale = scale
        self.x = np.tile(x0, (size, 1))
        self.start = np.zeros(size, dtype=np.int64)
        self.endpoint = np.full(size, end, dtype=np.int64)
        self.k = np.full(size, scheme.initial_k, dtype=np.int64)
        self.drift = np.empty_like(self.x)
        self.increment = np.zeros((size, model.noise_dimension))
        self.steps = np.zeros(size, dtype=np.int64)
        self.evals = np.zeros(size, dtype=np.int64)
        self.sum_h2 = np.zeros(size)
        self.max_h = np.zeros(size)
        self.finite = np.ones(size, dtype=bool)
        self.history = [(0.0, x0.copy(), 0.0, scheme.initial_k)] if record else None
        self.schedule(np.arange(size))

    def schedule(self, rows: ndarray) -> None:
        length, index, count, drift = self.scheme.propose(
            self.model, self.x[rows], self.k[rows], self.scale
        )
        self.k[rows] = index
        self.evals[rows] += count
        self.drift[rows] = drift
        # Clip only after acceptance, preserving the paper's interpolant at T.
        self.endpoint[rows] = np.minimum(self.end, self.start[rows] + length)

    def consume(self, now: ndarray, dw: ndarray) -> None:
        self.increment += dw
        rows = np.flatnonzero(self.finite & (self.start < self.end) & (self.endpoint == now))
        if not rows.size:
            return
        h = (now[rows] - self.start[rows]) / self.scale
        new = self.scheme.advance(
            self.model, self.x[rows], h, self.increment[rows], self.drift[rows]
        )
        # Include the diagnostic drift check in the historical work definition.
        with np.errstate(over="ignore", invalid="ignore"):
            valid = np.isfinite(new).all(axis=1) & np.isfinite(self.model.drift(new)).all(axis=1)
        self.evals[rows] += 1
        self.x[rows] = new
        self.steps[rows] += 1
        self.sum_h2[rows] += h * h
        self.max_h[rows] = np.maximum(self.max_h[rows], h)
        self.start[rows] = now[rows]
        self.increment[rows] = 0
        self.finite[rows] = valid
        self.endpoint[rows] = self.end
        if self.history is not None:
            self.history.append((now[0] / self.scale, new[0].copy(), float(h[0]), int(self.k[0])))
        continuing = rows[valid & (now[rows] < self.end)]
        if continuing.size:
            self.schedule(continuing)

    def result(self, brownian: ndarray) -> Result:
        return Result(
            self.x, self.steps, self.evals, self.sum_h2, self.max_h, self.finite, brownian.copy()
        )


def simulate(
    model: Model,
    schemes: Sequence[Integrator],
    x0,
    T: float,
    n_paths: int,
    rng: Generator,
    max_events: int = 2_000_000,
    record: bool = False,
):
    """Return one Result per scheme, optionally with a single path's histories.

    Each row shares Brownian increments across schemes on its own union mesh.
    A failed path is flagged in Result.finite and cannot contaminate other schemes.
    """
    if n_paths < 1 or not schemes or (record and n_paths != 1):
        raise ValueError("Provide schemes and positive path count. Recording requires one path.")
    x0 = np.asarray(x0, dtype=float)
    if x0.shape != (model.dimension,) or not np.isfinite(x0).all():
        raise ValueError("Initial state must be finite and match the model dimension.")
    scale = time_scale(T, *(s.hmax for s in schemes))
    end = ticks(T, scale)
    if end + max(ticks(s.hmax, scale) for s in schemes) >= 2**63:
        raise ValueError("Time lattice exceeds int64 range.")
    batches = [_Batch(model, s, x0, n_paths, end, scale, record) for s in schemes]
    now = np.zeros(n_paths, dtype=np.int64)
    brownian = np.zeros((n_paths, model.noise_dimension))
    for _ in range(max_events):
        active = now < end
        if not active.any():
            break
        target = np.minimum.reduce([b.endpoint for b in batches])
        dt = (target[active] - now[active]) / scale
        if np.any(dt <= 0):
            raise RuntimeError("An integrator selected a non-increasing endpoint.")
        dw = np.zeros_like(brownian)
        dw[active] = np.sqrt(dt)[:, None] * rng.standard_normal(
            (active.sum(), model.noise_dimension)
        )
        brownian += dw
        now = target
        for batch in batches:
            batch.consume(now, dw)
    if np.any(now < end):
        raise RuntimeError("Event limit exceeded before T. No partial result returned.")
    results = [b.result(brownian) for b in batches]
    if record:
        return results, [b.history for b in batches]
    return results
