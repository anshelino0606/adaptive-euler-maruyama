import csv
from pathlib import Path

from sde.langevin_experiments_numba import run_all_experiments
from sde.plots import (langevin_em_density_plot, langevin_symplectic_density_plot,langevin_tv_plot,)

OUT = Path("results/langevin")
OUT.mkdir(parents=True, exist_ok=True)


def save_csv(rows, path):
    if not rows:
        return
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    print("Starting Numba Langevin experiments...")
    tv_rows, density_data = run_all_experiments()

    save_csv(tv_rows, OUT / "langevin_tv.csv")
    print("Saved langevin_tv.csv")

    langevin_em_density_plot(density_data["Adaptive EM"], OUT)
    print("Saved Figure 3")

    langevin_symplectic_density_plot(
        density_data["Adaptive symplectic"], OUT
    )
    print("Saved Figure 4")

    langevin_tv_plot(tv_rows, OUT)
    print("Saved Figure 5")

    print(f"\nAll results saved in {OUT.resolve()}")


if __name__ == "__main__":
    main()
