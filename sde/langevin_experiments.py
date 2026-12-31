import numpy as np
from .models import Langevin
from .schemes import Scheme, time_scale, ticks
from .schemes_extended import SymplecticScheme

T = 1e4
T_BURN = 1e2
DMAX = 0.2
Q0, P0 = 0.0, 0.0
SEED = 42

TAUS_FIG4 = [0.001, 0.0075, 0.05, 0.075, 0.2, 0.75]
TAUS_FIG5 = [0.001, 0.005, 0.0075, 0.01, 0.025, 0.05, 0.075, 0.1, 0.2, 0.5, 0.75]

FIXED_STEPS_PER_UNIT = np.logspace(1, 4, 12)
FIXED_STEPS = 1.0 / FIXED_STEPS_PER_UNIT

Q_RANGE = (-4.0, 4.0)
P_RANGE = (-8.0, 8.0)


def exact_q(q):
    return Langevin.marginal_q(q)


def exact_p(p):
    return Langevin.marginal_p(p)


def simulate_histogram(model, scheme, T=T, T_burn=T_BURN, q0=Q0, p0=P0, q_range=Q_RANGE, p_range=P_RANGE, n_bins_q=120, n_bins_p=160, seed=SEED):
    """Simulate one trajectory and accumulate time-weighted histograms online."""
    if T <= T_burn or T_burn < 0:
        raise ValueError("Require T > T_burn >= 0.")

    rng = np.random.default_rng(seed)
    x = np.array([[q0, p0]], dtype=float)

    scale = time_scale(T, scheme.hmax)
    end = ticks(T, scale)
    burn = ticks(T_burn, scale)

    now = 0
    k_prev = np.array([scheme.initial_k], dtype=np.int64)

    hq = np.zeros(n_bins_q)
    hp = np.zeros(n_bins_p)

    q_lo, q_hi = q_range
    p_lo, p_hi = p_range
    dq = (q_hi - q_lo) / n_bins_q
    dp = (p_hi - p_lo) / n_bins_p

    total_weight = 0.0
    n_steps = 0
    finite = True

    while now < end:
        length, index, _, drift = scheme.propose(model, x, k_prev, scale)
        nominal_end = now + int(length[0])
        next_time = min(nominal_end, end)
        actual_ticks = next_time - now

        if actual_ticks <= 0:
            raise RuntimeError("Scheme selected a non-increasing step.")

        dt = actual_ticks / scale
        dw = np.sqrt(dt) * rng.standard_normal((1, model.noise_dimension))
        new_x = scheme.advance(model, x, np.array([dt]), dw, drift)

        if not np.isfinite(new_x).all():
            finite = False
            break

        # Exact overlap of this step with the sampling interval.
        weight_ticks = max(0, min(next_time, end) - max(now, burn))
        weight = weight_ticks / scale

        if weight > 0:
            total_weight += weight
            q, p = x[0]
            iq = int((q - q_lo) / dq)
            ip = int((p - p_lo) / dp)

            if 0 <= iq < n_bins_q:
                hq[iq] += weight
            if 0 <= ip < n_bins_p:
                hp[ip] += weight

        x = new_x
        now = next_time
        k_prev = index
        n_steps += 1

    if not finite or total_weight <= 0:
        return {"hist_q": None, "hist_p": None, "steps_per_unit_time": n_steps / max(now / scale, 1e-15), "steps": n_steps, "finite": False}

    hq /= total_weight * dq
    hp /= total_weight * dp

    return {"hist_q": hq, "hist_p": hp, "steps_per_unit_time": n_steps / (now / scale), "steps": n_steps, "finite": True}


def compute_tv_error(hist, exact_fn, lo, hi):
    """Approximate total variation error using a histogram."""
    if hist is None:
        return np.nan, None, None, None

    edges = np.linspace(lo, hi, len(hist) + 1)
    dx = edges[1] - edges[0]
    centres = 0.5 * (edges[:-1] + edges[1:])
    exact = exact_fn(centres)

    error = 0.5 * np.sum(np.abs(hist - exact)) * dx
    return error, hist, edges, centres


def make_schemes(tau, fixed_dt=0.01):
    """Return the four methods in a consistent order."""
    return {"Adaptive EM": Scheme.adaptive(tau=tau, hmax=DMAX), "Fixed EM": Scheme.euler(h=fixed_dt), "Adaptive symplectic": SymplecticScheme.adaptive(tau=tau, hmax=DMAX), "Fixed symplectic": SymplecticScheme.fixed(h=fixed_dt)}


def run_one_experiment(scheme, n_bins_q=120, n_bins_p=160, seed=SEED):
    """Run one scheme and calculate its two marginal TV errors."""
    model = Langevin()
    result = simulate_histogram(model, scheme, n_bins_q=n_bins_q, n_bins_p=n_bins_p, seed=seed)

    if not result["finite"]:
        result["tv_q"] = np.nan
        result["tv_p"] = np.nan
        return result

    result["tv_q"], *_ = compute_tv_error(result["hist_q"], exact_q, *Q_RANGE)
    result["tv_p"], *_ = compute_tv_error(result["hist_p"], exact_p, *P_RANGE)
    return result