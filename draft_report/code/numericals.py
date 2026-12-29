import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad

def phi(q):
    return 0.25 * (1.0 - q**2)**2

def phi_prime(q):
    return q * (q**2 - 1.0)

def g(q):
    return 4.0 * (5.0 * q**2 + 1.0) / (5.0 * (q**2 + 1.0))

def delta(q):
    gq = g(q)
    return 0.5 * gq * gq

# Exact invariant marginal densities
Z_q, _ = quad(lambda q: np.exp(-phi(q)), -np.inf, np.inf)

def rho_q_exact(q):
    return np.exp(-phi(q)) / Z_q

def rho_p_exact(p):
    return np.exp(-0.5 * p**2) / np.sqrt(2.0 * np.pi)

def simulate_adaptive_symplectic(T, T_burn, dmax, tau, q0=0.0, p0=0.0, seed=42, max_refinements=50):
    rng = np.random.default_rng(seed)
    q, p = q0, p0
    t = 0.0
    k_prev = 0
    qs, ps, dts = [], [], []
    n_steps = 0

    while t < T:
        k = max(0, k_prev - 1)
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
        eta = rng.standard_normal()
        q_next = q_star
        p_next = p_star + g(q_star) * np.sqrt(dt) * eta

        # Retain exact overlap with [T_burn, T]
        weight = max(0.0, min(t + dt, T) - max(t, T_burn))
        if weight > 0.0:
            qs.append(q)
            ps.append(p)
            dts.append(weight)

        q, p = q_next, p_next
        t += dt
        k_prev = k
        n_steps += 1

    steps_per_unit_time = n_steps / t
    return np.asarray(qs), np.asarray(ps), np.asarray(dts), steps_per_unit_time

def simulate_fixed_symplectic(T, T_burn, dt, q0=0.0, p0=0.0, seed=42):
    rng = np.random.default_rng(seed)
    q, p = q0, p0
    t = 0.0
    sqrt_dt = np.sqrt(dt)
    qs, ps, dts = [], [], []
    n_steps = 0

    while t < T:
        q_star = q + p * dt
        p_star = p - (phi_prime(q_star) + delta(q_star) * p) * dt
        eta = rng.standard_normal()
        q_next = q_star
        p_next = p_star + g(q_star) * sqrt_dt * eta

        weight = max(0.0, min(t + dt, T) - max(t, T_burn))
        if weight > 0.0:
            qs.append(q)
            ps.append(p)
            dts.append(weight)

        q, p = q_next, p_next
        t += dt
        n_steps += 1

        if not (np.isfinite(q) and np.isfinite(p) and abs(q) < 1e6 and abs(p) < 1e6):
            return None, None, None, n_steps / t

    return np.asarray(qs), np.asarray(ps), np.asarray(dts), n_steps / t

def compute_tv_error(samples, dts, exact_fn, lo, hi, n_bins=120):
    if len(samples) == 0 or np.sum(dts) <= 0.0:
        raise ValueError("No retained simulation samples.")

    hist, edges = np.histogram(samples, bins=n_bins, range=(lo, hi), weights=dts, density=False)
    dx = edges[1] - edges[0]
    hist = hist / (np.sum(dts) * dx)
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
        qs, ps, dts, sput = simulate_adaptive_symplectic(T, T_burn, dmax, tau, q0=q0, p0=p0, seed=42)
        _, hq, eq, _ = compute_tv_error(qs, dts, rho_q_exact, -4, 4, n_bins=100)
        _, hp, ep, _ = compute_tv_error(ps, dts, rho_p_exact, -8, 8, n_bins=120)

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
        qs, ps, dts, sput = simulate_adaptive_symplectic(T, T_burn, dmax, tau, q0=q0, p0=p0, seed=42)
        eq, *_ = compute_tv_error(qs, dts, rho_q_exact, -4, 4, n_bins=120)
        ep, *_ = compute_tv_error(ps, dts, rho_p_exact, -8, 8, n_bins=160)

        res["sym_adapt"]["tau"].append(tau)
        res["sym_adapt"]["sput"].append(sput)
        res["sym_adapt"]["err_q"].append(eq)
        res["sym_adapt"]["err_p"].append(ep)
        print(f"Adaptive symplectic: tau={tau:.5g}, sput={sput:.2f}, q TV error={eq:.5e}, p TV error={ep:.5e}")

    print("\nRunning fixed-step symplectic simulations...")
    for dt in fixed_dts:
        qs, ps, dts, sput = simulate_fixed_symplectic(T, T_burn, dt, q0=q0, p0=p0, seed=42)
        if qs is None:
            print(f"Fixed symplectic: dt={dt:.5g}, unstable (blow-up)")
            continue
        eq, *_ = compute_tv_error(qs, dts, rho_q_exact, -4, 4, n_bins=120)
        ep, *_ = compute_tv_error(ps, dts, rho_p_exact, -8, 8, n_bins=160)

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