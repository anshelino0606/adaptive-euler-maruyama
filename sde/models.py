"""Vectorised models. The final axis is the state dimension."""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad


@dataclass(frozen=True)
class DoubleWell:
    """Independent copies of Eq. (7.1) of Lamba–Mattingly–Stuart.

    Optional bounded multiplicative noise is provided as an extension,
    not used in the default experiments.
    """

    dimension: int = 2
    sigma: float = 1.0
    kappa: float = 0.0

    def __post_init__(self):
        if self.dimension < 1 or self.sigma <= 0 or abs(self.kappa) >= 1:
            raise ValueError("Require dimension >= 1, sigma > 0, |kappa| < 1.")

    @property
    def noise_dimension(self):
        return self.dimension

    def drift(self, x):
        x = np.asarray(x)
        return x - x**3

    def drift_jacobian(self, x):
        return (1 - 3 * np.asarray(x) ** 2)[..., :, None] * np.eye(self.dimension)

    def diffusion(self, x):
        return self.sigma * (1 + self.kappa * np.tanh(x))

    def diffusion_matrix(self, x):
        return self.diffusion(np.asarray(x))[..., :, None] * np.eye(self.dimension)

    def noise(self, x, dw):
        return self.diffusion(x) * dw

    def potential(self, x):
        return np.sum((np.asarray(x) ** 2 - 1) ** 2 / 4, axis=-1)

    def degeneracy_measure(self, x):
        x = np.asarray(x)
        return np.linalg.norm((1 - 3 * x * x) * self.drift(x), axis=-1)

    def marginal_invariant_density(self, x):
        if self.kappa != 0:
            raise NotImplementedError("Use the zero-flux density for multiplicative noise.")
        sigma = self.sigma
        z = quad(lambda q: np.exp(-((q * q - 1) ** 2) / (2 * sigma * sigma)), -np.inf, np.inf)[0]
        return np.exp(-((np.asarray(x) ** 2 - 1) ** 2) / (2 * sigma * sigma)) / z

    def invariant_density(self, x):
        return np.prod(self.marginal_invariant_density(x), axis=-1)


@dataclass(frozen=True)
class Langevin:
    """Damped-driven Hamiltonian SDE, Eq. (9.5), for the shared project.

    No long-time simulation or symplectic scheme is implemented here.
    """

    dimension: int = 2
    noise_dimension: int = 1

    @staticmethod
    def potential(q):
        return (1 - np.asarray(q) ** 2) ** 2 / 4

    @staticmethod
    def potential_prime(q):
        return q**3 - q

    @staticmethod
    def g(q):
        return 4 * (5 * q * q + 1) / (5 * (q * q + 1))

    @classmethod
    def delta(cls, q):
        return cls.g(q) ** 2 / 2

    def drift(self, x):
        q, p = np.moveaxis(np.asarray(x), -1, 0)
        return np.stack((p, -self.delta(q) * p - self.potential_prime(q)), axis=-1)

    def diffusion_matrix(self, x):
        q = np.asarray(x)[..., 0]
        return np.stack((np.zeros_like(q), self.g(q)), axis=-1)[..., None]

    def noise(self, x, dw):
        return (self.diffusion_matrix(x) * dw[..., None, :]).sum(axis=-1)

    @staticmethod
    def hamiltonian(x):
        q, p = np.moveaxis(np.asarray(x), -1, 0)
        return Langevin.potential(q) + p * p / 2

    @classmethod
    def marginal_q(cls, q):
        z = quad(lambda u: np.exp(-cls.potential(u)), -np.inf, np.inf)[0]
        return np.exp(-cls.potential(q)) / z

    @staticmethod
    def marginal_p(p):
        return np.exp(-(np.asarray(p) ** 2) / 2) / np.sqrt(2 * np.pi)

    def invariant_density(self, x):
        q, p = np.moveaxis(np.asarray(x), -1, 0)
        return self.marginal_q(q) * self.marginal_p(p)


@dataclass(frozen=True)
class OrnsteinUhlenbeck:
    """Linear SDE used only as a numerical validation case."""

    theta: float = 1.0
    sigma: float = 1.0
    dimension: int = 1
    noise_dimension: int = 1

    def drift(self, x):
        return -self.theta * x

    def noise(self, x, dw):
        return self.sigma * dw

    def mean(self, T, x0):
        return np.asarray(x0) * np.exp(-self.theta * T)

    def variance(self, T):
        return self.sigma**2 * (-np.expm1(-2 * self.theta * T)) / (2 * self.theta)
