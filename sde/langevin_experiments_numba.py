import numpy as np
from scipy.integrate import quad

from .langevin_numba import (
    simulate_adaptive_em,
    simulate_fixed_em,
    simulate_adaptive_symplectic,
    simulate_fixed_symplectic,
)

T = 1e5
T_BURN = 1e2
DMAX = 1
Q0, P0 = 0.0, 0.0
SEED = 42

# Exact tolerance lists from the paper's histograms
TAUS_FIG3_EM = [0.001, 0.0025, 0.01, 0.025, 0.05, 0.075, 0.2, 0.5]
TAUS_FIG4_SYM = [0.001, 0.0075, 0.05, 0.075, 0.2, 0.75]

# Shared sweep for Figure 5 (union of Fig 3, Fig 4, plus intermediate points)
TAUS_FIG5 = sorted(set(TAUS_FIG3_EM + TAUS_FIG4_SYM + [0.005, 0.1]))

FIXED_STEPS = np.logspace(np.log10(2.5e-4), np.log10(0.15), 7)

Q_RANGE = (-4.0, 4.0)
P_RANGE = (-8.0, 8.0)
N_BINS_Q = 120
N_BINS_P = 160

Z_Q = quad(lambda x: np.exp(-0.25 * (1.0 - x * x) ** 2), -np.inf, np.inf)[0]


def exact_q(q):
    q = np.asarray(q)
    return np.exp(-0.25 * (1.0 - q * q) ** 2) / Z_Q


def exact_p(p):
    p = np.asarray(p)
    return np.exp(-0.5 * p * p) / np.sqrt(2.0 * np.pi)


def compute_tv_error(hist, exact_fn, lo, hi):
    if hist is None:
        return np.nan, None, None, None
    edges = np.linspace(lo, hi, len(hist) + 1)
    dx = edges[1] - edges[0]
    centres = 0.5 * (edges[:-1] + edges[1:])
    exact = exact_fn(centres)
    error = 0.5*np.sum(np.abs(hist - exact)) * dx
    return error, hist, edges, centres


def run_one_experiment(method, parameter, n_bins_q=N_BINS_Q, n_bins_p=N_BINS_P, seed=SEED):
    """Run one Numba simulation and calculate marginal TV errors."""
    common = (
        T, T_BURN, DMAX, parameter,
        Q_RANGE[0], Q_RANGE[1], n_bins_q,
        P_RANGE[0], P_RANGE[1], n_bins_p,
    )

    if method == "Adaptive EM":
        hq, hp, sput, success = simulate_adaptive_em(*common, Q0, P0, seed)
    elif method == "Adaptive symplectic":
        hq, hp, sput, success = simulate_adaptive_symplectic(*common, Q0, P0, seed)
    elif method == "Fixed EM":
        hq, hp, sput, success = simulate_fixed_em(
            T, T_BURN, parameter,
            Q_RANGE[0], Q_RANGE[1], n_bins_q,
            P_RANGE[0], P_RANGE[1], n_bins_p,
            Q0, P0, seed,
        )
    elif method == "Fixed symplectic":
        hq, hp, sput, success = simulate_fixed_symplectic(
            T, T_BURN, parameter,
            Q_RANGE[0], Q_RANGE[1], n_bins_q,
            P_RANGE[0], P_RANGE[1], n_bins_p,
            Q0, P0, seed,
        )
    else:
        raise ValueError(f"Unknown Langevin method: {method}")

    result = {
        "scheme": method,
        "parameter": parameter,
        "steps_per_unit_time": sput,
        "steps": int(round(sput * T)),
        "hist_q": hq if success else None,
        "hist_p": hp if success else None,
        "finite": bool(success),
    }

    if success:
        result["tv_q"], *_ = compute_tv_error(hq, exact_q, *Q_RANGE)
        result["tv_p"], *_ = compute_tv_error(hp, exact_p, *P_RANGE)
    else:
        result["tv_q"] = np.nan
        result["tv_p"] = np.nan

    return result


def density_rows(result, tolerance):
    """Convert marginal histograms into rows for the density plots."""
    rows = []
    for variable, hist, exact_fn, limits in (
        ("q", result["hist_q"], exact_q, Q_RANGE),
        ("p", result["hist_p"], exact_p, P_RANGE),
    ):
        if hist is None:
            continue
        edges = np.linspace(*limits, len(hist) + 1)
        centres = 0.5 * (edges[:-1] + edges[1:])
        exact = exact_fn(centres)
        for x, y, target in zip(centres, hist, exact):
            rows.append({
                "scheme": result["scheme"],
                "variable": variable,
                "tolerance": tolerance,
                "coordinate": x,
                "density": y,
                "exact": target,
            })
    return rows


def run_all_experiments():
    """Run all unique adaptive and fixed experiments, reusing shared runs."""
    cache = {}
    tv_rows = []
    density_data = {"Adaptive EM": [], "Adaptive symplectic": []}

    density_taus = {
        "Adaptive EM": TAUS_FIG3_EM,
        "Adaptive symplectic": TAUS_FIG4_SYM,
    }

    print("\nRunning adaptive Numba simulations...")
    for method in ("Adaptive EM", "Adaptive symplectic"):
        for tau in TAUS_FIG5:
            result = run_one_experiment(method, tau)
            cache[(method, tau)] = result

            tv_rows.append({
                "scheme": method,
                "tolerance": tau,
                "steps_per_unit_time": result["steps_per_unit_time"],
                "tv_q": result["tv_q"],
                "tv_p": result["tv_p"],
                "status": "ok" if result["finite"] else "failed",
            })

            if tau in density_taus[method]:
                density_data[method].extend(density_rows(result, tau))

            print(
                f"{method}: tau={tau:g}, "
                f"steps/unit={result['steps_per_unit_time']:.3f}, "
                f"TV(q)={result['tv_q']:.4e}, "
                f"TV(p)={result['tv_p']:.4e}, "
                f"success={result['finite']}"
            )

    print("\nRunning fixed-step Numba simulations...")
    for method in ("Fixed EM", "Fixed symplectic"):
        for h in FIXED_STEPS:
            result = run_one_experiment(method, float(h))
            tv_rows.append({
                "scheme": method,
                "tolerance": np.nan,
                "steps_per_unit_time": result["steps_per_unit_time"],
                "tv_q": result["tv_q"],
                "tv_p": result["tv_p"],
                "status": "ok" if result["finite"] else "failed",
            })

            print(
                f"{method}: h={h:.6g}, "
                f"steps/unit={result['steps_per_unit_time']:.3f}, "
                f"TV(q)={result['tv_q']:.4e}, "
                f"TV(p)={result['tv_p']:.4e}, "
                f"success={result['finite']}"
            )

    return tv_rows, density_data