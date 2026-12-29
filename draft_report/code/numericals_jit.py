import numpy as np
import matplotlib.pyplot as plt
from numba import njit
from scipy.integrate import quad

def phi(q):
    return 0.25 * (1.0 - q**2)**2

@njit
def phi_prime(q):
    return q * (q**2 - 1.0)

@njit
def g(q):
    return 4.0 * (5.0 * q**2 + 1.0) / (5.0 * (q**2 + 1.0))

@njit
def delta(q):
    gq = g(q)
    return 0.5 * gq * gq

# Exact invariant marginal densities
Z_q, _ = quad(lambda q: np.exp(-phi(q)), -np.inf, np.inf)

def rho_q_exact(q):
    return np.exp(-phi(q)) / Z_q

def rho_p_exact(p):
    return np.exp(-0.5 * p**2) / np.sqrt(2.0 * np.pi)

@njit
def simulate_adaptive_symplectic(T, T_burn, dmax, tau, q_lo, q_hi, n_bins_q, p_lo, p_hi, n_bins_p, q0=0.0, p0=0.0, seed=42, max_refinements=50):
    np.random.seed(seed)
    q, p = q0, p0
    t = 0.0
    k_prev = 0
    n_steps = 0
    hq = np.zeros(n_bins_q, dtype=np.float64)
    hp = np.zeros(n_bins_p, dtype=np.float64)
    inv_dq, inv_dp = n_bins_q / (q_hi - q_lo), n_bins_p / (p_hi - p_lo)
    total_weight = 0.0

    while t < T:
        k = k_prev - 1 if k_prev > 0 else 0
        while True:
            dt = (2.0**(-k)) * dmax
            q_star = q + p * dt
            d_star = delta(q_star)
            dp_star = phi_prime(q_star)
            p_star = p - (dp_star + d_star * p) * dt

            f1 = p
            f2 = -(dp_star + d_star * p)
            q_mid = 0.5 * (q + q_star)
            p_mid = 0.5 * (p + p_star)
            fbar1 = p_mid
            fbar2 = -(phi_prime(q_mid) + delta(q_mid) * p_mid)
            error = np.hypot(f1 - fbar1, f2 - fbar2)

            if error <= tau:
                break
            if k >= max_refinements:
                raise RuntimeError("Maximum refinement reached without satisfying the symplectic tolerance.")
            k += 1

        # Accepted step
        eta = np.random.normal()
        q_next = q_star
        p_next = p_star + g(q_star) * np.sqrt(dt) * eta

        # Retain exact overlap with [T_burn, T]
        t_end = t + dt
        weight = (t_end if t_end < T else T) - (t if t > T_burn else T_burn)
        if weight > 0.0:
            total_weight += weight
            iq = int((q - q_lo) * inv_dq)
            if 0 <= iq < n_bins_q:
                hq[iq] += weight
            ip = int((p - p_lo) * inv_dp)
            if 0 <= ip < n_bins_p:
                hp[ip] += weight

        q, p = q_next, p_next
        t = t_end
        k_prev = k
        n_steps += 1

    hq /= (total_weight * (q_hi - q_lo) / n_bins_q)
    hp /= (total_weight * (p_hi - p_lo) / n_bins_p)
    return hq, hp, n_steps / t

@njit
def simulate_fixed_symplectic(T, T_burn, dt, q_lo, q_hi, n_bins_q, p_lo, p_hi, n_bins_p, q0=0.0, p0=0.0, seed=42):
    np.random.seed(seed)
    q, p = q0, p0
    t = 0.0
    sqrt_dt = np.sqrt(dt)
    n_steps = 0
    hq = np.zeros(n_bins_q, dtype=np.float64)
    hp = np.zeros(n_bins_p, dtype=np.float64)
    inv_dq, inv_dp = n_bins_q / (q_hi - q_lo), n_bins_p / (p_hi - p_lo)
    total_weight = 0.0

    while t < T:
        q_star = q + p * dt
        p_star = p - (phi_prime(q_star) + delta(q_star) * p) * dt
        eta = np.random.normal()
        q_next = q_star
        p_next = p_star + g(q_star) * sqrt_dt * eta

        t_end = t + dt
        weight = (t_end if t_end < T else T) - (t if t > T_burn else T_burn)
        if weight > 0.0:
            total_weight += weight
            iq = int((q - q_lo) * inv_dq)
            if 0 <= iq < n_bins_q:
                hq[iq] += weight
            ip = int((p - p_lo) * inv_dp)
            if 0 <= ip < n_bins_p:
                hp[ip] += weight

        q, p = q_next, p_next
        t = t_end
        n_steps += 1

        if not (np.isfinite(q) and np.isfinite(p) and abs(q) < 1e6 and abs(p) < 1e6):
            return hq, hp, n_steps / t, False

    hq /= (total_weight * (q_hi - q_lo) / n_bins_q)
    hp /= (total_weight * (p_hi - p_lo) / n_bins_p)
    return hq, hp, n_steps / t, True

def compute_tv_error(hist, exact_fn, lo, hi):
    edges = np.linspace(lo, hi, len(hist) + 1)
    dx = edges[1] - edges[0]
    centres = 0.5 * (edges[:-1] + edges[1:])
    exact = exact_fn(centres)
    error = 0.5 * np.sum(np.abs(hist - exact)) * dx
    return error, hist, edges, centres

if __name__ == "__main__":
    T = 1e5
    T_burn = 1e3
    dmax = 0.2
    q0, p0 = 0.0, 0.0

    taus_fig4 = [0.001, 0.0075, 0.05, 0.075, 0.2, 0.75]
    q_grid = np.linspace(-4, 4, 400)
    p_grid = np.linspace(-8, 8, 400)

    fig, axes = plt.subplots(len(taus_fig4), 2, figsize=(7.5, 9.0), sharex="col", sharey=True)
    print("Running Figure 4 simulations...")

    for row, tau in enumerate(taus_fig4):
        hq, hp, sput = simulate_adaptive_symplectic(T, T_burn, dmax, tau, -4.0, 4.0, 100, -8.0, 8.0, 120, q0=q0, p0=p0, seed=42)
        _, hq, eq, _ = compute_tv_error(hq, rho_q_exact, -4.0, 4.0)
        _, hp, ep, _ = compute_tv_error(hp, rho_p_exact, -8.0, 8.0)

        ax_q, ax_p = axes[row]
        ax_q.bar(0.5 * (eq[:-1] + eq[1:]), hq, width=eq[1] - eq[0], color="0.55", edgecolor="none")
        ax_q.plot(q_grid, rho_q_exact(q_grid), "k--", lw=1.0, label="Exact density")
        ax_q.set_xlim(-4, 4)
        ax_q.set_ylim(0, 0.5)
        ax_q.set_ylabel(rf"${tau:g}$")

        ax_p.bar(0.5 * (ep[:-1] + ep[1:]), hp, width=ep[1] - ep[0], color="0.55", edgecolor="none")
        ax_p.plot(p_grid, rho_p_exact(p_grid), "k--", lw=1.0, label="Exact density")
        ax_p.set_xlim(-8, 8)

        print(f"Figure 4: tau={tau:g}, steps/unit time={sput:.4f}")

    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[0, 1].legend(frameon=False, fontsize=8)
    axes[-1, 0].set_xlabel(r"$q$")
    axes[-1, 1].set_xlabel(r"$p$")
    fig.tight_layout()
    fig.savefig("fig_marginals.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 5: Total variation error versus tolerance and computational cost ---
    taus_fig5 = [0.001, 0.005, 0.0075, 0.01, 0.025, 0.05, 0.075, 0.1, 0.2, 0.5, 0.75]
    fixed_dts = np.logspace(np.log10(2.5e-4), np.log10(0.15), 7)

    res = {
        "sym_adapt": {"tau": [], "sput": [], "err_q": [], "err_p": []},
        "sym_fix": {"sput": [], "err_q": [], "err_p": []},
    }

    print("\nRunning adaptive symplectic simulations...")
    for tau in taus_fig5:
        hq, hp, sput = simulate_adaptive_symplectic(T, T_burn, dmax, tau, -4.0, 4.0, 120, -8.0, 8.0, 160, q0=q0, p0=p0, seed=42)
        eq, *_ = compute_tv_error(hq, rho_q_exact, -4.0, 4.0)
        ep, *_ = compute_tv_error(hp, rho_p_exact, -8.0, 8.0)

        res["sym_adapt"]["tau"].append(tau)
        res["sym_adapt"]["sput"].append(sput)
        res["sym_adapt"]["err_q"].append(eq)
        res["sym_adapt"]["err_p"].append(ep)
        print(f"Adaptive symplectic: tau={tau:.5g}, sput={sput:.2f}, q TV error={eq:.5e}, p TV error={ep:.5e}")

    print("\nRunning fixed-step symplectic simulations...")
    for dt in fixed_dts:
        hq, hp, sput, ok = simulate_fixed_symplectic(T, T_burn, dt, -4.0, 4.0, 120, -8.0, 8.0, 160, q0=q0, p0=p0, seed=42)
        if not ok:
            print(f"Fixed symplectic: dt={dt:.5g}, unstable (blow-up)")
            continue
        eq, *_ = compute_tv_error(hq, rho_q_exact, -4.0, 4.0)
        ep, *_ = compute_tv_error(hp, rho_p_exact, -8.0, 8.0)

        res["sym_fix"]["sput"].append(sput)
        res["sym_fix"]["err_q"].append(eq)
        res["sym_fix"]["err_p"].append(ep)
        print(f"Fixed symplectic: dt={dt:.5g}, sput={sput:.2f}, q TV error={eq:.5e}, p TV error={ep:.5e}")

    fig, axes = plt.subplots(2, 2, figsize=(8.5, 6.5))
    styles = {
        "sym_adapt": {"color": "0.55", "marker": "x", "linestyle": "-.", "mfc": "none", "label": "Sym Drift"},
        "sym_fix": {"color": "black", "marker": "D", "linestyle": "--", "mfc": "none", "label": "Sym Fixed"},
    }

    s = styles["sym_adapt"]
    axes[0, 0].loglog(res["sym_adapt"]["tau"], res["sym_adapt"]["err_q"],
                      color=s["color"], marker=s["marker"], linestyle=s["linestyle"], ms=4, label=s["label"])
    axes[1, 0].loglog(res["sym_adapt"]["tau"], res["sym_adapt"]["err_p"],
                      color=s["color"], marker=s["marker"], linestyle=s["linestyle"], ms=4, label=s["label"])

    for key in ["sym_adapt", "sym_fix"]:
        s = styles[key]
        axes[0, 1].loglog(res[key]["sput"], res[key]["err_q"], color=s["color"], marker=s["marker"], linestyle=s["linestyle"], mfc=s["mfc"], ms=4.5, label=s["label"])
        axes[1, 1].loglog(res[key]["sput"], res[key]["err_p"], color=s["color"], marker=s["marker"], linestyle=s["linestyle"], mfc=s["mfc"], ms=4.5, label=s["label"])

    axes[0, 0].set_title("Position")
    axes[1, 0].set_title("Momentum")

    for ax in axes[:, 0]:
        ax.set_xlabel("tau")
        ax.set_xlim(1e-4, 1e0)

    for ax in axes[:, 1]:
        ax.set_xlabel("steps per unit time")
        ax.set_xlim(1e0, 1e5)

    for ax in axes.ravel():
        ax.set_ylabel("tv error")
        ax.set_ylim(1e-3, 1e0)
        ax.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig("fig_tv_error.pdf", bbox_inches="tight")
    plt.close(fig)

    print("\nSaved figures:\n  fig_marginals.pdf\n  fig_tv_error.pdf")