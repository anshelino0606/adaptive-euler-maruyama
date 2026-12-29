"""Repeat the same-finest-level comparison at additional sampling budgets."""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from sde.config import PROFILES
from sde.mlmc import compare
from sde.models import DoubleWell
from sde.plots import plot_sweep
from sde.references import backward_reference


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epsilon", nargs="+", type=float, default=[0.03, 0.005])
    p.add_argument("--pilot", type=int, default=512)
    p.add_argument("--seed", type=int, default=20264229)
    p.add_argument("--out", type=Path, default=Path("runs/sweep"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    model = DoubleWell(2)
    x0 = np.array([0.25, 0.5])
    T = 1.0
    pde_reference = backward_reference(x0, T, domain=6.0, dx=0.00625, nt=2048)["cos"]
    all_rows = []
    all_levels = []
    for i, eps in enumerate(a.epsilon):
        print(f"MC sweep sampling budget {eps}", flush=True)
        rows, est = compare(
            model,
            PROFILES["standard"].hierarchy(),
            x0,
            T,
            eps,
            a.pilot,
            a.seed + i,
        )
        for row in rows:
            all_levels.append(dict(epsilon=eps, seed=a.seed + i, **row))
        for row in est:
            all_rows.append(
                dict(
                    epsilon=eps,
                    seed=a.seed + i,
                    **row,
                    pde_bias=row["mean"] - pde_reference,
                )
            )
    for filename, rows in [("mc_sweep.csv", all_rows), ("mc_sweep_levels.csv", all_levels)]:
        with open(a.out / filename, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    plot_sweep(all_rows, a.out)


if __name__ == "__main__":
    main()
