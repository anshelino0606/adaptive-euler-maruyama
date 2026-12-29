"""Independent backward-Kolmogorov reference for the scalar double well.

Time variable is s=T-t, so v_s=L v with v(0,x)=phi(x).
Crank–Nicolson, central rates where non-negative, inward upwinding otherwise.
Reflecting endpoints approximate the real-line problem; refinement is required.
"""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.sparse import diags, eye
from scipy.sparse.linalg import splu


def backward_reference(x0, T, sigma=1.0, domain=5.0, dx=0.0125, nt=1024, kappa=0.0):
    x0 = np.asarray(x0, float)
    n = int(round(2 * domain / dx))
    x = np.linspace(-domain, domain, n + 1)
    dx = x[1] - x[0]
    if np.max(np.abs(x0)) >= domain or nt < 1:
        raise ValueError("Invalid PDE domain.")
    f = x - x**3
    a = (sigma * (1 + kappa * np.tanh(x))) ** 2
    diff = a / (2 * dx**2)
    up = diff + f / (2 * dx)
    down = diff - f / (2 * dx)
    hybrid = (up < 0) | (down < 0)
    up[hybrid] = diff[hybrid] + np.maximum(f[hybrid], 0) / dx
    down[hybrid] = diff[hybrid] + np.maximum(-f[hybrid], 0) / dx
    # Reflecting no-exit boundary. Mirror the diffusion part; drift inward.
    up[0] = 2 * diff[0] + max(f[0], 0) / dx
    down[0] = 0
    down[-1] = 2 * diff[-1] + max(-f[-1], 0) / dx
    up[-1] = 0
    A = diags([down[1:], -(up + down), up[:-1]], [-1, 0, 1], format="csc")
    dt = T / nt
    identity = eye(len(x), format="csc")
    lu = splu(identity - dt * A / 2)
    B = identity + dt * A / 2
    v = np.column_stack((np.cos(x), x * x))
    for _ in range(nt):
        v = lu.solve(B @ v)
    val = CubicSpline(x, v, axis=0)(x0)
    return {"cos": float(val[0, 0]), "energy": float(val[:, 1].sum())}


def reference_study(x0, T, sigma=1.0, kappa=0.0):
    configurations = [
        (5.0, 0.025, 512),
        (5.0, 0.0125, 1024),
        (5.0, 0.00625, 2048),
        (6.0, 0.00625, 2048),
    ]
    return [
        dict(domain=dom, dx=dx, nt=nt, **backward_reference(x0, T, sigma, dom, dx, nt, kappa))
        for dom, dx, nt in configurations
    ]
