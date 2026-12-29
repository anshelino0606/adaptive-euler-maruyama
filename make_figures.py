"""Render the complete comparison from recorded data, without resampling."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from sde.plots import plot_sweep, plots, section7


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    root = args.out
    capped = root / "capped"
    meta = json.loads((root / "run_metadata.json").read_text())
    other = json.loads((capped / "run_metadata.json").read_text())
    for key in ("initial", "T", "dimension", "kappa", "tolerances", "reference_h"):
        if meta[key] != other[key]:
            raise ValueError(f"Incompatible runs: {key}")
    if (
        meta["configuration"]["sigma"] != other["configuration"]["sigma"]
        or meta["configuration"]["capped"]
        or not other["configuration"]["capped"]
    ):
        raise ValueError("Expected matched original and capped runs.")
    rows = read(root / "convergence.csv")
    extra = [
        dict(r, method="capped") if r["method"] == "adaptive" else r
        for r in read(capped / "convergence.csv")
    ]
    plots(extra, [], [], {}, capped)
    rows.extend(r for r in extra if r["method"] == "capped")
    mc = read(root / "mc_comparison.csv")
    plots(rows, read(root / "mlmc_levels.csv"), mc, read(root / "pde_refinement.csv")[-1], root)
    section7(read(root / "section7_state.csv"), read(root / "section7_steps.csv"), root)
    sweep = read(root / "mc_sweep.csv")
    if (
        meta["profile"] == "standard"
        and meta["initial"] == [0.25, 0.5]
        and meta["T"] == 1
        and meta["kappa"] == 0
        and meta["configuration"]["sigma"] == 1
        and meta["configuration"]["hmax"] == 0.125
        and meta["configuration"]["tau0"] == 0.25
        and meta["mlmc_levels"] == 5
    ):
        sweep.extend(dict(r, epsilon=meta["epsilon_sampling_budget"]) for r in mc)
    plot_sweep(sweep, root)


if __name__ == "__main__":
    main()
