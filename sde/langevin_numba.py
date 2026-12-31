import numpy as np
from numba import njit


@njit
def phi_prime(q):
    return q * (q * q - 1.0)


G_SCALE = 1

@njit
def g(q):
    return G_SCALE * 4.0 * (5.0 * q * q + 1.0) / (5.0 * (q * q + 1.0))


@njit
def delta(q):
    gq = g(q)
    return 0.5 * gq * gq


@njit
def drift(q, p):
    return p, -(phi_prime(q) + delta(q) * p)


@njit
def add_histogram(hq, hp, q, p, weight, q_lo, q_hi, n_bins_q, p_lo, p_hi, n_bins_p):
    if weight <= 0.0:
        return

    dq = (q_hi - q_lo) / n_bins_q
    dp = (p_hi - p_lo) / n_bins_p
    iq = int((q - q_lo) / dq)
    ip = int((p - p_lo) / dp)

    if 0 <= iq < n_bins_q:
        hq[iq] += weight
    if 0 <= ip < n_bins_p:
        hp[ip] += weight


@njit
def finish_histograms(hq, hp, total_weight, q_lo, q_hi, n_bins_q, p_lo, p_hi, n_bins_p):
    if total_weight <= 0.0:
        return False

    hq /= total_weight * (q_hi - q_lo) / n_bins_q
    hp /= total_weight * (p_hi - p_lo) / n_bins_p
    return True


@njit
def simulate_adaptive_symplectic(T, T_burn, dmax, tau, q_lo, q_hi, n_bins_q, p_lo, p_hi, n_bins_p, q0=0.0, p0=0.0, seed=42, max_refinements=50):
    np.random.seed(seed)
    q, p, t, k_prev, n_steps = q0, p0, 0.0, 0, 0
    hq, hp, total_weight = np.zeros(n_bins_q), np.zeros(n_bins_p), 0.0

    while t < T:
        k = max(k_prev - 1, 0)

        while True:
            dt = min(dmax * (2.0 ** (-k)), T - t)
            q_star = q + p * dt
            p_star = p - (phi_prime(q_star) + delta(q_star) * p) * dt

            f1 = p
            f2 = -(phi_prime(q_star) + delta(q_star) * p)
            q_mid, p_mid = 0.5 * (q + q_star), 0.5 * (p + p_star)
            fbar1 = p_mid
            fbar2 = -(phi_prime(q_mid) + delta(q_mid) * p_mid)
            error = np.hypot(f1 - fbar1, f2 - fbar2)

            if np.isfinite(error) and error <= tau:
                break
            if k >= max_refinements:
                return hq, hp, n_steps / max(t, 1e-15), False
            k += 1

        p_next = p_star + g(q_star) * np.sqrt(dt) * np.random.normal()
        t_end = t + dt
        weight = max(0.0, min(t_end, T) - max(t, T_burn))
        add_histogram(hq, hp, q, p, weight, q_lo, q_hi, n_bins_q, p_lo, p_hi, n_bins_p)
        total_weight += weight

        q, p, t, k_prev = q_star, p_next, t_end, k
        n_steps += 1

        if not (np.isfinite(q) and np.isfinite(p) and abs(q) < 1e6 and abs(p) < 1e6):
            return hq, hp, n_steps / max(t, 1e-15), False

    ok = finish_histograms(hq, hp, total_weight, q_lo, q_hi, n_bins_q, p_lo, p_hi, n_bins_p)
    return hq, hp, n_steps / t, ok


@njit
def simulate_fixed_symplectic(T, T_burn, dt, q_lo, q_hi, n_bins_q, p_lo, p_hi, n_bins_p, q0=0.0, p0=0.0, seed=42):
    np.random.seed(seed)
    q, p, t, n_steps = q0, p0, 0.0, 0
    hq, hp, total_weight = np.zeros(n_bins_q), np.zeros(n_bins_p), 0.0

    while t < T:
        h = min(dt, T - t)
        q_star = q + p * h
        p_star = p - (phi_prime(q_star) + delta(q_star) * p) * h
        p_next = p_star + g(q_star) * np.sqrt(h) * np.random.normal()

        t_end = t + h
        weight = max(0.0, min(t_end, T) - max(t, T_burn))
        add_histogram(hq, hp, q, p, weight, q_lo, q_hi, n_bins_q, p_lo, p_hi, n_bins_p)
        total_weight += weight

        q, p, t = q_star, p_next, t_end
        n_steps += 1

        if not (np.isfinite(q) and np.isfinite(p) and abs(q) < 1e6 and abs(p) < 1e6):
            return hq, hp, n_steps / max(t, 1e-15), False

    ok = finish_histograms(hq, hp, total_weight, q_lo, q_hi, n_bins_q, p_lo, p_hi, n_bins_p)
    return hq, hp, n_steps / t, ok


@njit
def simulate_adaptive_em(T, T_burn, dmax, tau, q_lo, q_hi, n_bins_q, p_lo, p_hi, n_bins_p, q0=0.0, p0=0.0, seed=42, max_refinements=50):
    np.random.seed(seed)
    q, p, t, k_prev, n_steps = q0, p0, 0.0, 0, 0
    hq, hp, total_weight = np.zeros(n_bins_q), np.zeros(n_bins_p), 0.0

    while t < T:
        k = max(k_prev - 1, 0)

        while True:
            dt = min(dmax * (2.0 ** (-k)), T - t)
            f1, f2 = drift(q, p)
            q_star, p_star = q + f1 * dt, p + f2 * dt
            f1_star, f2_star = drift(q_star, p_star)
            error = np.hypot(f1_star - f1, f2_star - f2)

            if np.isfinite(error) and error <= tau:
                break
            if k >= max_refinements:
                return hq, hp, n_steps / max(t, 1e-15), False
            k += 1

        q_next, p_next = q_star, p_star + g(q) * np.sqrt(dt) * np.random.normal()
        t_end = t + dt
        weight = max(0.0, min(t_end, T) - max(t, T_burn))
        add_histogram(hq, hp, q, p, weight, q_lo, q_hi, n_bins_q, p_lo, p_hi, n_bins_p)
        total_weight += weight

        q, p, t, k_prev = q_next, p_next, t_end, k
        n_steps += 1

        if not (np.isfinite(q) and np.isfinite(p) and abs(q) < 1e6 and abs(p) < 1e6):
            return hq, hp, n_steps / max(t, 1e-15), False

    ok = finish_histograms(hq, hp, total_weight, q_lo, q_hi, n_bins_q, p_lo, p_hi, n_bins_p)
    return hq, hp, n_steps / t, ok


@njit
def simulate_fixed_em(T, T_burn, dt, q_lo, q_hi, n_bins_q, p_lo, p_hi, n_bins_p, q0=0.0, p0=0.0, seed=42):
    np.random.seed(seed)
    q, p, t, n_steps = q0, p0, 0.0, 0
    hq, hp, total_weight = np.zeros(n_bins_q), np.zeros(n_bins_p), 0.0

    while t < T:
        h = min(dt, T - t)
        f1, f2 = drift(q, p)
        q_next = q + f1 * h
        p_next = p + f2 * h + g(q) * np.sqrt(h) * np.random.normal()

        t_end = t + h
        weight = max(0.0, min(t_end, T) - max(t, T_burn))
        add_histogram(hq, hp, q, p, weight, q_lo, q_hi, n_bins_q, p_lo, p_hi, n_bins_p)
        total_weight += weight

        q, p, t = q_next, p_next, t_end
        n_steps += 1

        if not (np.isfinite(q) and np.isfinite(p) and abs(q) < 1e6 and abs(p) < 1e6):
            return hq, hp, n_steps / max(t, 1e-15), False

    ok = finish_histograms(hq, hp, total_weight, q_lo, q_hi, n_bins_q, p_lo, p_hi, n_bins_p)
    return hq, hp, n_steps / t, ok