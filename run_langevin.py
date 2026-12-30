import argparse
import csv
from pathlib import Path

import numpy as np

from sde.langevin_experiments import TAUS_FIG4, TAUS_FIG5, FIXED_STEPS, Q_RANGE, P_RANGE, exact_q, exact_p, make_schemes, run_one_experiment
from sde.plots import langevin_em_density_plot, langevin_symplectic_density_plot, langevin_tv_plot


def density_rows_for_scheme(scheme, name, tau, seed):
    """Run one adaptive scheme and prepare its q and p density curves."""
    result = run_one_experiment(scheme, seed=seed)
    if not result["finite"]:
        raise RuntimeError(f"{name}, tau={tau:g}: trajectory became non-finite.")

    rows = []
    for variable, hist, limits, exact_fn in [("q", result["hist_q"], Q_RANGE, exact_q), ("p", result["hist_p"], P_RANGE, exact_p)]:
        edges = np.linspace(*limits, len(hist) + 1)
        centres = 0.5 * (edges[:-1] + edges[1:])
        rows.append({"scheme": name, "variable": variable, "parameter": tau, "centres": centres, "density": hist, "exact": exact_fn(centres)})

    return rows


def tv_row(name, parameter_type, parameter, result):
    """Prepare one TV-error and computational-work result."""
    if not result["finite"]:
        return None

    return {"scheme": name, "parameter_type": parameter_type, "parameter": float(parameter), "tolerance": float(parameter) if parameter_type == "tolerance" else np.nan, "steps_per_unit_time": result["steps_per_unit_time"], "tv_q": result["tv_q"], "tv_p": result["tv_p"], "status": "ok"}


def save_tv_csv(rows, out):
    if not rows:
        return

    with (out / "langevin_tv_errors.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_density_csv(rows, out):
    """Save density curves in long format."""
    with (out / "langevin_densities.csv").open("w", newline="", encoding="utf-8") as file:
        fields = ["scheme", "variable", "tolerance", "coordinate", "density", "exact"]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for row in rows:
            for x, density, exact in zip(row["centres"], row["density"], row["exact"], strict=True):
                writer.writerow({"scheme": row["scheme"], "variable": row["variable"], "tolerance": row["parameter"], "coordinate": x, "density": density, "exact": exact})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/langevin"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bins-q", type=int, default=120)
    parser.add_argument("--bins-p", type=int, default=160)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    seed = args.seed

    density_rows = []
    tv_rows = []

    # Figures 3 and 4: six adaptive tolerances.
    for tau in TAUS_FIG4:
        schemes = make_schemes(tau)
        for name in ("Adaptive EM", "Adaptive symplectic"):
            print(f"Density experiment: {name}, tau={tau:g}")
            density_rows.extend(density_rows_for_scheme(schemes[name], name, tau, seed))

    # Figure 5: adaptive methods against tolerance.
    for tau in TAUS_FIG5:
        schemes = make_schemes(tau)
        for name in ("Adaptive EM", "Adaptive symplectic"):
            print(f"TV experiment: {name}, tau={tau:g}")
            result = run_one_experiment(schemes[name], seed=seed)
            row = tv_row(name, "tolerance", tau, result)
            if row is not None:
                tv_rows.append(row)

    # Figure 5: fixed methods against computational work.
    for h in FIXED_STEPS:
        schemes = make_schemes(tau=0.05, fixed_dt=float(h))
        for name in ("Fixed EM", "Fixed symplectic"):
            print(f"TV experiment: {name}, h={h:g}")
            result = run_one_experiment(schemes[name], seed=seed)
            row = tv_row(name, "fixed_step", h, result)
            if row is not None:
                tv_rows.append(row)

    # Save numerical data.
    save_density_csv(density_rows, args.out)
    save_tv_csv(tv_rows, args.out)

    # Generate the three figures.
    langevin_em_density_plot(density_rows, args.out)
    langevin_symplectic_density_plot(density_rows, args.out)
    langevin_tv_plot(tv_rows, args.out)

    print(f"\nLangevin experiments and figures saved in {args.out}")


if __name__ == "__main__":
    main()