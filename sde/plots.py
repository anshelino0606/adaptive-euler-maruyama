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
