import argparse
from pathlib import Path
from dataclasses import replace
import numpy as np

from sde.config import PROFILES
from sde.models import DoubleWell
from sde.experiments import stability_curve, exponential_moment, embedded_chain_curve
from sde.plots import stability_curve_plot, lyapunov_drift_plot, exponential_moment_plot, embedded_chain_plot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=list(PROFILES), default="standard")
    parser.add_argument("--dimension", type=int, choices=[1, 2, 3], default=2)
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--out", type=Path, default=Path("results/stability"))
    parser.add_argument("--paths", type=int, default=None)
    parser.add_argument("--kappa", type=float, default=0.0)
    args = parser.parse_args()

    study = PROFILES[args.profile]
    if args.paths is not None:
        study = replace(study, paths=args.paths)

    model = DoubleWell(args.dimension, study.sigma, args.kappa)
    x0 = np.array([0.25, 0.5, 0.75][:args.dimension])
    args.out.mkdir(parents=True, exist_ok=True)
    #lyapunov_drift_plot(model, study.sigma, args.out)
    rows = stability_curve(model, x0, study, args.seed, args.out)
    stability_curve_plot(rows, args.out)
    rows = exponential_moment(model, x0, study, args.seed, args.out, lam=0.05, c=0.15)
    exponential_moment_plot(rows, args.out)   
    print(f"Stability results saved in {args.out}")
    # rows = embedded_chain_curve(model, x0, study, args.seed, args.out,delta=1.0,n_embedded=60, n_paths=256,n_burn=100, n_reference=50,)
    # embedded_chain_plot(rows, args.out)


if __name__ == "__main__":
    main()