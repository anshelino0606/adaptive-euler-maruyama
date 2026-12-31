"""Finite-time figure suite. All rendering uses the same local publication style."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from .experiments import write_csv
from .statistics import slope

STYLE = Path(__file__).with_name("paper.mplstyle")
BLUE, ORANGE, GREEN = "#204f80", "#bc5224", "#00776e"
METHODS = {
    "fixed Euler": ("Fixed-step EM", BLUE, "o", "-"),
    "adaptive": ("Adaptive EM", ORANGE, "s", "--"),
    "capped": ("Capped adaptive EM", GREEN, "^", "-."),
}
LABEL = r"Fixed step $h$ or tolerance $\tau$"
OBS = {"cos": r"$\cos(X_1)$", "energy": r"$\|X\|^2$"}


def save(fig, out, name):
    for fmt in ("pdf", "png"):
        fig.savefig(out / f"{name}.{fmt}", bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)


def panels(nrows=1, ncols=2, height=3.0):
    return plt.subplots(nrows, ncols, figsize=(7.1, height), layout="constrained")


def legend(fig, handles):
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=len(handles))


def groups(rows):
    for key, (label, color, marker, ls) in METHODS.items():
        subset = [r for r in rows if r["method"] == key and r["status"] == "ok"]
        if subset:
            yield (
                key,
                subset,
                dict(
                    label=label, color=color, marker=marker, linestyle=ls, markerfacecolor="white"
                ),
            )


def col(rows, key):
    return np.asarray([float(r[key]) for r in rows])


def methods_legend(fig, rows):
    legend(fig, [Line2D([], [], **style) for _, _, style in groups(rows)])


def section7(state, steps, out):
    with plt.style.context(STYLE):
        fig, axes = panels(3, 2, 6.45)
        for dim, (a, b) in enumerate(axes, 1):
            values = [r for r in state if int(r["dimension"]) == dim]
            x = col(values, "x")
            mean = col(values, "mean_log2_h")
            mean[col(values, "count") < 20] = np.nan
            a.plot(x, mean, color=BLUE, lw=1.15)
            for root in (-1, -1 / np.sqrt(3), 0, 1 / np.sqrt(3), 1):
                a.axvline(root, ls=":", color=ORANGE, lw=0.85)
            a.set_ylabel(rf"{dim}D  ·  mean $\log_2 h_n$")
            density = col(values, "density")
            b.fill_between(x, density, step="mid", color=GREEN, alpha=0.16)
            b.step(x, density, where="mid", color=GREEN, lw=0.95)
            b.plot(x, col(values, "analytic"), color="#202936", ls="--", lw=1.2)
            b.set(ylim=(0, max(0.52, 1.06 * density.max())), ylabel="Density")
            for axis in (a, b):
                axis.set_xlim(-2.5, 2.5)
                if dim == 3:
                    axis.set_xlabel(r"First coordinate $x_1$")
                else:
                    axis.tick_params(labelbottom=False)
        axes[0, 0].set_title("(a)  Step selection by state")
        axes[0, 1].set_title("(b)  Time-weighted marginal")
        legend(
            fig,
            [
                Line2D([], [], color=ORANGE, ls=":", label="Scalar critical points"),
                Line2D([], [], color=GREEN, label="Adaptive EM"),
                Line2D([], [], color="#202936", ls="--", label="Analytic density"),
            ],
        )
        save(fig, out, "fig_7_1")
        fig, axes = panels(3, 1, 4.55)
        lo, hi = np.min(col(steps, "log2_h")), np.max(col(steps, "log2_h"))
        for dim, (axis, color) in enumerate(zip(axes, [BLUE, ORANGE, GREEN], strict=True), 1):
            vals = [r for r in steps if int(r["dimension"]) == dim]
            axis.bar(col(vals, "log2_h"), col(vals, "fraction"), width=0.78, color=color)
            axis.set(
                ylabel=f"{dim}D  ·  fraction",
                xlim=(lo - 0.65, hi + 0.65),
                ylim=(0, 1.12 * max(col(steps, "fraction"))),
            )
            axis.set_xticks(np.arange(lo, hi + 0.01, max(1, int(np.ceil((hi - lo) / 17)))))
            axis.grid(False, axis="x")
            if dim < 3:
                axis.tick_params(labelbottom=False)
        axes[-1].set_xlabel(r"Nominal step $\log_2 h_n$")
        save(fig, out, "fig_7_2")


def convergence_plots(rows, out):
    slopes = []
    fig, axes = panels()
    for key, data, style in groups(rows):
        h = col(data, "parameter")
        error = col(data, "strong_rms")
        slopes.append(
            dict(
                method=key,
                metric="strong RMS vs parameter",
                slope=slope(h, error),
                points=len(data),
            )
        )
        for axis, x in zip(axes, [h, col(data, "mean_work")], strict=True):
            axis.errorbar(
                x, error, yerr=1.96 * col(data, "strong_se"), capsize=2, elinewidth=0.8, **style
            )
            axis.set(xscale="log", yscale="log", ylabel="Terminal RMS error")
    axes[0].set(title="(a)  Strong convergence", xlabel=LABEL)
    axes[1].set(title="(b)  Accuracy per unit of work", xlabel="Mean work per path")
    methods_legend(fig, rows)
    save(fig, out, "strong_convergence")
    fig, axes = panels()
    for axis, (name, obs) in zip(axes, OBS.items(), strict=True):
        for key, data, style in groups(rows):
            h = col(data, "parameter")
            b = abs(col(data, name + "_paired_bias"))
            half = 1.96 * col(data, name + "_paired_se")
            resolved = b > half
            axis.plot(h, np.where(resolved, b, np.nan), **style)
            axis.errorbar(
                h[resolved],
                b[resolved],
                yerr=half[resolved],
                fmt="none",
                ecolor=style["color"],
                capsize=2,
                elinewidth=0.8,
            )
            if np.any(~resolved):
                axis.scatter(
                    h[~resolved], (b + half)[~resolved], marker="v", color=style["color"], s=22
                )
            slopes.append(
                dict(
                    method=key,
                    metric=name + " paired weak bias (resolved only)",
                    slope=slope(h[resolved], b[resolved]),
                    points=int(resolved.sum()),
                )
            )
        axis.set(
            xscale="log",
            yscale="log",
            xlabel=LABEL,
            ylabel="Absolute paired bias",
            title="Weak convergence  ·  " + obs,
        )
    methods_legend(fig, rows)
    save(fig, out, "weak_rates")
    write_csv(out / "slopes.csv", slopes)
    fig, axes = panels(2, 2, 5.25)
    for (name, obs), pair in zip(OBS.items(), axes, strict=True):
        for axis, source, title in zip(
            pair, ["paired", "pde"], ["Paired path difference", "Direct MC minus PDE"], strict=True
        ):
            axis.axhline(0, color=".35", lw=0.8)
            for _, data, style in groups(rows):
                axis.errorbar(
                    col(data, "parameter"),
                    col(data, name + "_" + source + "_bias"),
                    yerr=1.96 * col(data, name + ("_paired_se" if source == "paired" else "_se")),
                    capsize=2,
                    elinewidth=0.85,
                    **style,
                )
            axis.set(xscale="log", xlabel=LABEL, ylabel="Signed bias", title=title + "  ·  " + obs)
            axis.yaxis.set_major_locator(MaxNLocator(5))
    methods_legend(fig, rows)
    save(fig, out, "weak_convergence")
    fig, axes = panels()
    for _, data, style in groups(rows):
        for axis, key in zip(axes, ["effective_h", "mean_steps"], strict=True):
            axis.loglog(col(data, "parameter"), col(data, key), **style)
    axes[0].set(title="(a)  Effective step", xlabel=LABEL, ylabel=r"$\mathbb{E}[\sum_n h_n^2]/T$")
    axes[1].set(title="(b)  Steps per trajectory", xlabel=LABEL, ylabel=r"$\mathbb{E}[N_T]$")
    methods_legend(fig, rows)
    save(fig, out, "adaptive_work")


def monte_carlo(mlrows, mcrows, pde, out):
    fig, axes = panels(1, 3, 2.55)
    for axis, key, title, color in zip(
        axes,
        ["pilot_var", "pilot_cost", "n"],
        ["(a)  Correction variance", "(b)  Work per sample", "(c)  Production draws"],
        [BLUE, ORANGE, GREEN],
        strict=True,
    ):
        levels = col(mlrows, "level")
        values = col(mlrows, key)
        if key == "n":
            axis.bar(levels, values, color=color, width=0.65)
        else:
            axis.plot(levels, values, "o-", color=color, mfc="white")
        if np.all(values > 0):
            axis.set_yscale("log")
        axis.set(title=title, xlabel="Level", xticks=levels)
    save(fig, out, "mlmc_levels")
    fig, (a, b) = panels()
    names = [r["estimator"] for r in mcrows]
    prod = col(mcrows, "production_work") / 1e6
    a.bar(names, prod, width=0.52, color=BLUE, label="Production")
    a.bar(
        names,
        col(mcrows, "pilot_work") / 1e6,
        bottom=prod,
        width=0.52,
        color="#aac8df",
        label="Pilot",
    )
    a.set(title="(a)  Computational cost", ylabel="Work units (millions)")
    a.set_ylim(0, 1.35 * max(col(mcrows, "total_work")) / 1e6)
    a.legend(ncol=2, loc="upper center")
    b.errorbar(
        names, col(mcrows, "mean"), yerr=1.96 * col(mcrows, "se"), fmt="o", color=GREEN, capsize=4
    )
    b.axhline(float(pde["cos"]), ls="--", color=ORANGE, label="Backward PDE")
    b.set(
        title="(b)  Expectation and 95% interval",
        ylabel=r"$\mathbb{E}[\cos(X_1(T))]$",
        xlim=(-0.5, 1.5),
    )
    b.margins(y=0.3)
    b.legend(loc="upper center")
    save(fig, out, "mc_vs_mlmc")


def plot_sweep(rows, out):
    with plt.style.context(STYLE):
        fig, axes = panels()
        for method, color, marker in [("MC", BLUE, "o"), ("MLMC", GREEN, "s")]:
            data = sorted(
                [r for r in rows if r["estimator"] == method], key=lambda r: float(r["epsilon"])
            )
            for axis, key in zip(axes, ["production_work", "total_work"], strict=True):
                axis.loglog(
                    col(data, "epsilon"),
                    col(data, key),
                    marker + "-",
                    color=color,
                    label=method,
                    mfc="white",
                )
                axis.set(xlabel=r"Sampling budget $\varepsilon$", ylabel="Work units")
                axis.legend()
        axes[0].set_title("(a)  Production only")
        axes[1].set_title("(b)  Including pilot samples")
        save(fig, out, "mc_sweep")


def plots(rows, mlrows, mcrows, pde, out):
    with plt.style.context(STYLE):
        convergence_plots(rows, out)
        if mlrows:
            monte_carlo(mlrows, mcrows, pde, out)


def stability_curve_plot(rows, out):
    """Plot all second-moment curves and one theoretical bound."""
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    schemes = {
        "fixed Euler": ("Fixed-step EM", BLUE),
        "adaptive": ("Adaptive EM", ORANGE),
        "capped": ("Capped adaptive EM", GREEN),
    }
    styles = ["-", "--", ":"]

    for scheme, (label, color) in schemes.items():
        selected = [r for r in rows if r["scheme"] == scheme]
        tolerances = sorted({r["tolerance"] for r in selected}, reverse=True)

        for i, tau in enumerate(tolerances):
            data = sorted([r for r in selected if r["tolerance"] == tau], key=lambda r: r["time"])
            t = np.array([r["time"] for r in data])
            mean = np.array([r["mean_square"] for r in data])
            error = np.array([r["standard_error"] for r in data])
            ax.plot(t, mean, color=color, linestyle=styles[i], linewidth=2.2, label=rf"{label}, $\tau={tau:g}$")
            ax.fill_between(t, mean - error, mean + error, color=color, alpha=0.10)

    data = sorted(
        [r for r in rows if r["scheme"] == "adaptive" and np.isclose(r["tolerance"], sorted({x["tolerance"] for x in rows if x["scheme"] == "adaptive"}, reverse=True)[0])],
        key=lambda r: r["time"],
    )
    if data:
        t = np.array([r["time"] for r in data])
        bound = np.array([r["theoretical_bound"] for r in data])
        ax.plot(t, bound, color="black", linestyle="-.", linewidth=2.4, label="Continuous SDE bound")

    ax.set_xlabel(r"Time $t$", fontsize=12)
    ax.set_ylabel(r"$\mathbb{E}[|X_t|^2]$", fontsize=12)
    ax.set_title("Mean-square moment", fontsize=12.5, fontweight="bold")
    ax.tick_params(labelsize=10.5)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=9, ncol=1, frameon=True, framealpha=0.9)
    fig.tight_layout()
    save(fig, out, "stability_curve")


def exponential_moment_plot(rows, out):
    """Plot exponential supremum moments with one clipped illustrative bound."""
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    schemes = {
        "fixed Euler": ("Fixed-step EM", BLUE),
        "adaptive": ("Adaptive EM", ORANGE),
        "capped": ("Capped adaptive EM", GREEN),
    }
    styles = ["-", "--", ":"]

    for scheme, (label, color) in schemes.items():
        selected = [r for r in rows if r["scheme"] == scheme]
        tolerances = sorted({r["tolerance"] for r in selected}, reverse=True)

        for i, tau in enumerate(tolerances):
            data = sorted([r for r in selected if r["tolerance"] == tau], key=lambda r: r["time"])
            t = np.array([r["time"] for r in data])
            mean = np.array([r["mean"] for r in data])
            error = np.array([r["standard_error"] for r in data])
            ax.plot(t, mean, color=color, linestyle=styles[i], linewidth=2.2, label=rf"{label}, $\tau={tau:g}$")
            ax.fill_between(t, mean - error, mean + error, color=color, alpha=0.10)

    lam, c, x0_squared = 0.05, 0.15, 0.25**2 + 0.5**2
    t = np.linspace(0, max(r["time"] for r in rows), 200)
    envelope = np.exp(lam * x0_squared + c * t)

    ax.plot(t, envelope, color="black", linestyle="-.", linewidth=2.4, label=rf"Illustrative envelope ($c={c}$)")
    ax.set_xlabel(r"Time horizon $T$", fontsize=12)
    ax.set_ylabel(r"$\mathbb{E}[\exp(\lambda\sup_{0\leq s\leq T}|X_s|^2)]$", fontsize=12)
    ax.set_title("Exponential supremum moment", fontsize=12.5, fontweight="bold")
    ax.set_ylim(0.95, 1.5)
    ax.tick_params(labelsize=10.5)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=9, ncol=1, frameon=True, framealpha=0.9)
    fig.tight_layout()
    save(fig, out, "exponential_moment")
    
def lyapunov_drift_plot(model, sigma, out):
    """Plot the Lyapunov generator and its theoretical upper bound."""
    if model.dimension != 2 or getattr(model, "kappa", 0.0) != 0:
        raise ValueError("This plot requires the 2D additive-noise model.")

    grid = np.linspace(-2.5, 2.5, 200)
    x1, x2 = np.meshgrid(grid, grid)

    V = x1**2 + x2**2
    LV = 2 * V - 2 * (x1**4 + x2**4) + 2 * sigma**2

    C = 2 * (2 + sigma**2)
    c = 2.0

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: Lyapunov generator with contour lines
    levels = np.linspace(LV.min(), LV.max(), 25)
    plot = axes[0].contourf(x1, x2, LV, levels=levels, cmap="RdYlBu_r")
    fig.colorbar(plot, ax=axes[0], label=r"$\mathcal{L}V(x)$")
    axes[0].contour(x1, x2, LV, levels=levels[::2], colors="black", linewidths=0.55, alpha=0.65)
    axes[0].contour(x1, x2, LV, levels=[0], colors="black", linewidths=2)
    axes[0].set_title(r"Lyapunov generator $\mathcal{L}V(x)$")
    axes[0].set_xlabel(r"$x_1$")
    axes[0].set_ylabel(r"$x_2$")
    axes[0].set_aspect("equal")

    # Right: exact minimum and maximum generator at each V
    v = np.linspace(0, 6.25, 400)
    lv_min = 2 * v - 2 * v**2 + 2 * sigma**2
    lv_max = 2 * v - v**2 + 2 * sigma**2
    upper = C - c * v

    axes[1].fill_between(v, lv_min, lv_max, color="cornflowerblue", alpha=0.4, label="Range of generator values")
    axes[1].plot(v, lv_min, color="blue", linewidth=1.8, label=r"$\mathcal{L}V_{\min}$")
    axes[1].plot(v, lv_max, color="navy", linewidth=1.8, label=r"$\mathcal{L}V_{\max}$")
    axes[1].plot(v, upper, color="black", linestyle="--", linewidth=2, label=r"Upper bound $C-cV$")
    axes[1].set_title("Generator range and theoretical upper bound")
    axes[1].set_xlabel(r"$V(x)=x_1^2+x_2^2$")
    axes[1].set_ylabel("Value")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    fig.suptitle(r"Lyapunov drift condition: $\mathcal{L}V(x)\leq C-cV(x)$")
    fig.tight_layout()
    save(fig, out, "lyapunov_drift")

def embedded_chain_plot(rows, out):
    """Plot embedded-chain convergence with Monte Carlo uncertainty."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    schemes = {0: (BLUE, "o"), 1: (ORANGE, "s"), 2: (GREEN, "^")}
    tolerances = sorted({r["tolerance"] for r in rows}, reverse=True)

    for i, tau in enumerate(tolerances):
        color, marker = schemes[i]
        data = sorted([r for r in rows if r["tolerance"] == tau], key=lambda r: r["index"])

        j = np.array([r["index"] for r in data])
        difference = np.array([r["absolute_difference"] for r in data])
        error = np.array([r["difference_error"] for r in data])

        floor = 1e-5
        lower = np.maximum(difference - error, floor)
        upper = np.maximum(difference + error, floor)

        ax.plot(j, np.maximum(difference, floor), color=color, marker=marker, markersize=3, linewidth=1.6, label=rf"$\tau={tau:g}$")
        ax.fill_between(j, lower, upper, color=color, alpha=0.13)

    ax.set_yscale("log")
    ax.set_xlabel("Embedded-chain index $j$")
    ax.set_ylabel(r"$|\mathbb{E}[|y_j|^2]-\widehat{\pi}(|y|^2)|$")
    ax.set_title("Geometric ergodicity: embedded adaptive chain")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(title="Adaptive tolerance")
    fig.tight_layout()
    save(fig, out, "embedded_chain")

LANGEVIN_METHODS = {"Adaptive EM": (BLUE, "o", "-"), "Adaptive symplectic": (ORANGE, "s", "--"), "Fixed EM": (GREEN, "^", "-."), "Fixed symplectic": ("#7651a8", "D", ":")}

def langevin_density_plot(rows, out, method, filename):
    """Plot q and p invariant densities, one row per tolerance."""
    with plt.style.context(STYLE):
        selected = [r for r in rows if r["scheme"] == method]
        if not selected:
            raise ValueError(f"No density data found for {method}.")

        tolerances = sorted({r["tolerance"] for r in selected})
        nrows = len(tolerances)
        fig, axes = plt.subplots(nrows, 2, figsize=(7.1, 1.65 * nrows), sharex="col", sharey="col", layout="constrained")

        if nrows == 1:
            axes = np.array([axes])

        for i, tau in enumerate(tolerances):
            for j, (variable, symbol, limits) in enumerate([("q", r"$q$", (-4, 4)), ("p", r"$p$", (-8, 8))]):
                ax = axes[i, j]
                data = sorted([r for r in selected if r["variable"] == variable and r["tolerance"] == tau], key=lambda r: r["coordinate"])
                if not data:
                    raise ValueError(f"No {variable}-density data for tolerance {tau}.")

                x = np.asarray([r["coordinate"] for r in data])
                density = np.asarray([r["density"] for r in data])
                exact = np.asarray([r["exact"] for r in data])
                width = x[1] - x[0]
                ax.bar(x, density, width=width, color="0.55", edgecolor="none", align="center")
                ax.plot(x, exact, "k--", linewidth=1.0, label="Exact density")
                ax.set_xlim(*limits)
                ax.set_ylabel(rf"$\tau={tau:g}$" if j == 0 else "")
                ax.grid(False)

                if i == 0:
                    ax.set_title("(a) Position" if j == 0 else "(b) Momentum")
                if i == nrows - 1:
                    ax.set_xlabel(symbol)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.015), frameon=False, fontsize=8)

        fig.suptitle(method)
        save(fig, out, filename)

def langevin_em_density_plot(rows, out):
    """adaptive Euler-Maruyama invariant densities."""
    langevin_density_plot(rows, out, "Adaptive EM", "fig_3_langevin_em")


def langevin_symplectic_density_plot(rows, out):
    """adaptive symplectic invariant densities."""
    langevin_density_plot(rows, out, "Adaptive symplectic", "fig_4_langevin_symplectic")


def langevin_tv_plot(rows, out):
    """TV errors versus tolerance and steps per unit time."""
    with plt.style.context(STYLE):
        fig, axes = panels(2, 2, 5.2)
        panels_info = [
            (axes[0, 0], "tv_q", "tolerance", r"TV error for $q$"),
            (axes[1, 0], "tv_p", "tolerance", r"TV error for $p$"),
            (axes[0, 1], "tv_q", "steps_per_unit_time", r"TV error for $q$"),
            (axes[1, 1], "tv_p", "steps_per_unit_time", r"TV error for $p$"),
        ]
        handles = []

        for ax, error_key, x_key, ylabel in panels_info:
            for method, (color, marker, linestyle) in LANGEVIN_METHODS.items():
                if x_key == "tolerance" and method.startswith("Fixed"):
                    continue
                data = [r for r in rows if r["scheme"] == method and r.get("status", "ok") == "ok" and np.isfinite(r[error_key]) and np.isfinite(r[x_key]) and r[x_key] > 0 and r[error_key] > 0]
                if not data:
                    continue
                sort_key = "tolerance" if method.startswith("Adaptive") else x_key
                data.sort(key=lambda r: r[sort_key])
                line, = ax.plot([r[x_key] for r in data], [r[error_key] for r in data], color=color, marker=marker, linestyle=linestyle, linewidth=1.15, markersize=4, label=method)
                if method not in [h.get_label() for h in handles]:
                    handles.append(line)

            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_ylabel(ylabel)
            ax.set_xlabel(r"Tolerance $\tau$" if x_key == "tolerance" else "Steps per unit time")
            ax.grid(True, which="both", alpha=0.2)

        if handles:
            legend(fig, handles)

        save(fig, out, "fig_5_langevin_tv")