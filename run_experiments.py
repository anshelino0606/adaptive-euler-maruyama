"""Reproduce the finite-time study. All outputs are generated, never hard-coded."""

import argparse
import json
import platform
import time
from dataclasses import asdict, replace
from pathlib import Path

import matplotlib
import numpy as np
import scipy

from sde.config import PROFILES
from sde.experiments import convergence, coupled_batches, rms_stats, write_csv

matplotlib.use("Agg")
from sde.mlmc import compare
from sde.models import DoubleWell
from sde.plots import plots
from sde.references import reference_study
from sde.schemes import Scheme
from sde.statistics import observable, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=list(PROFILES), default="standard")
    parser.add_argument("--dimension", type=int, choices=[1, 2, 3], default=2)
    parser.add_argument(
        "--kappa", type=float, default=0.0, help="Optional bounded state-dependent diffusion."
    )
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--out", type=Path, default=Path("runs/latest"))
    parser.add_argument("--paths", type=int, default=None)
    parser.add_argument(
        "--epsilon",
        type=float,
        default=None,
        help="MC/MLMC sampling error budget parameter; bias separate.",
    )
    parser.add_argument("--skip-mlmc", action="store_true")
    parser.add_argument(
        "--initial", type=float, nargs="+", help="One initial coordinate per dimension."
    )
    parser.add_argument("--capped", action="store_true", help="Shrink maximum step with tolerance.")
    for name in (
        "hmax",
        "tau0",
        "horizon",
        "sigma",
        "reference_h",
        "batch",
        "pilot",
        "levels",
        "mlmc_levels",
    ):
        parser.add_argument(
            "--" + name.replace("_", "-"), type=type(getattr(PROFILES["standard"], name))
        )
    args = parser.parse_args()
    base = PROFILES[args.profile]
    study = replace(
        base, **{k: v for k, v in vars(args).items() if k in asdict(base) and v is not None}
    )
    n, ref_h, pilot, epsilon = study.paths, study.reference_h, study.pilot, study.epsilon
    mllevels = study.mlmc_levels
    if args.seed < 0:
        parser.error("Seed must be nonnegative.")
    if args.initial and len(args.initial) != args.dimension:
        parser.error("Initial state must match dimension.")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    model = DoubleWell(args.dimension, study.sigma, args.kappa)
    x0 = np.array(args.initial or [0.25, 0.5, 0.75][: args.dimension])
    T = study.horizon
    levels = study.tolerances(study.levels)
    print("Backward-Kolmogorov reference refinement...", flush=True)
    refs = reference_study(x0, T, model.sigma, model.kappa)
    write_csv(out / "pde_refinement.csv", refs)
    pde = refs[-1]
    print("Fine tamed reference refinement...", flush=True)
    r0, r1 = coupled_batches(
        model,
        [Scheme.reference(ref_h), Scheme.reference(ref_h / 2)],
        x0,
        T,
        min(n, 1024),
        args.seed + 1000,
        study.batch,
    )
    sr, ss = rms_stats(np.sum((r0.final - r1.final) ** 2, axis=1))
    refcheck = dict(h=ref_h, half_h=ref_h / 2, paths=len(r0.final), rms=sr, rms_se=ss)
    for k in ("cos", "energy"):
        refcheck[k + "_difference"], refcheck[k + "_se"] = summary(
            observable(r0.final, k) - observable(r1.final, k)
        )
    write_csv(out / "path_reference_refinement.csv", [refcheck])
    rows = convergence(model, x0, study, args.seed, pde, out)
    mlrows = []
    mcrows = []
    if not args.skip_mlmc:
        print("MC vs MLMC: independent pilot and production samples...", flush=True)
        mlrows, mcrows = compare(
            model, study.hierarchy(), x0, T, epsilon, pilot, args.seed + 2000, batch=study.batch
        )
        for row in mcrows:
            row["pde_bias"] = row["mean"] - pde["cos"]
        write_csv(out / "mlmc_levels.csv", mlrows)
        write_csv(out / "mc_comparison.csv", mcrows)
    if study.capped:
        rows = [dict(r, method="capped") if r["method"] == "adaptive" else r for r in rows]
    plots(rows, mlrows, mcrows, pde, out)
    meta = dict(
        configuration=asdict(study),
        profile=args.profile,
        seed=args.seed,
        dimension=args.dimension,
        kappa=args.kappa,
        initial=x0.tolist(),
        T=T,
        paths=n,
        tolerances=levels,
        reference_h=ref_h,
        mlmc_levels=mllevels,
        pilot=pilot,
        epsilon_sampling_budget=epsilon,
        skip_mlmc=args.skip_mlmc,
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        elapsed_seconds=time.perf_counter() - t0,
        work_definition="drift evaluations (including diagnostic) + updates; not wall time",
        disclaimer="Finite-time study only. No stability/ergodicity results; no proof of original-controller rates.",
    )
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
