from dataclasses import dataclass
import numpy as np
from .schemes import ticks, time_scale


@dataclass(frozen=True)
class SymplecticScheme:
    kind: str
    hmax: float
    tau: float | None = None
    initial_k: int = 0

    def __post_init__(self):
        if self.kind not in {"adaptive", "fixed"}:
            raise ValueError("Unknown symplectic scheme.")

        h = ticks(self.hmax, time_scale(self.hmax))

        if self.kind == "adaptive":
            if self.tau is None or not np.isfinite(self.tau) or self.tau <= 0:
                raise ValueError("Positive tolerance required.")
            if not isinstance(self.initial_k, int) or self.initial_k < 0 or (h >> self.initial_k) == 0 or ((h >> self.initial_k) << self.initial_k) != h:
                raise ValueError("Invalid initial index.")

    @classmethod
    def adaptive(cls, tau, hmax=0.2):
        if not np.isfinite(tau) or tau <= 0:
            raise ValueError("Tolerance must be positive and finite.")
        if not np.isfinite(hmax) or hmax <= 0:
            raise ValueError("Maximum step must be positive and finite.")
        return cls("adaptive", hmax, tau, 0)

    @classmethod
    def fixed(cls, h):
        return cls("fixed", h)

    def propose(self, model, x, previous, scale):
        return select_symplectic_step(model, self, x, previous, scale)

    def advance(self, model, x, h, dw, drift):
        return symplectic_update(model, x, h, dw)


def select_symplectic_step(model, scheme, x, k_prev, scale):
    """Select a dyadic step using the symplectic midpoint drift criterion."""
    if not all(hasattr(model, name) for name in ("potential_prime", "delta", "g")):
        raise TypeError("Symplectic scheme requires the Langevin model.")

    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2 or len(x) != len(k_prev):
        raise ValueError("Expected batched Langevin states with shape (paths, 2).")

    base = ticks(scheme.hmax, scale)
    m = len(x)

    if scheme.kind == "fixed":
        return np.full(m, base, dtype=np.int64), np.zeros(m, dtype=np.int64), np.ones(m, dtype=np.int64), model.drift(x)

    k = np.maximum(np.asarray(k_prev, dtype=np.int64) - 1, 0)
    count = np.zeros(m, dtype=np.int64)
    h = np.zeros(m, dtype=np.int64)
    todo = np.arange(m)
    q, p = x[:, 0], x[:, 1]

    while todo.size:
        ht = base >> k[todo]
        if np.any(ht == 0) or np.any((ht << k[todo]) != base):
            raise RuntimeError("Adaptive step below time-lattice resolution.")

        dt = ht / scale
        qi, pi = q[todo], p[todo]

        q_star = qi + pi * dt
        p_star = pi - (model.potential_prime(q_star) + model.delta(q_star) * pi) * dt

        f1 = pi
        f2 = -model.potential_prime(q_star) - model.delta(q_star) * pi

        q_mid = 0.5 * (qi + q_star)
        p_mid = 0.5 * (pi + p_star)

        fbar1 = p_mid
        fbar2 = -model.potential_prime(q_mid) - model.delta(q_mid) * p_mid

        err = np.hypot(f1 - fbar1, f2 - fbar2)
        count[todo] += 1

        good = np.isfinite(err) & (err <= scheme.tau)
        h[todo[good]] = ht[good]

        todo = todo[~good]
        k[todo] += 1

    return h, k, count, model.drift(x)


def symplectic_update(model, x, h, dw):
    """Langevin symplectic update, with noise evaluated at q_star."""
    h = np.asarray(h, dtype=float).reshape(-1)
    q, p = x[:, 0], x[:, 1]

    q_star = q + p * h
    p_star = p - (model.potential_prime(q_star) + model.delta(q_star) * p) * h
    p_next = p_star + model.g(q_star) * np.sqrt(h) * dw[:, 0]

    return np.column_stack((q_star, p_next))