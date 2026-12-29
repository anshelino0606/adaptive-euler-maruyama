"""Section 7 double-well diagnostics. Accumulate bins online to bound memory."""

import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit

from sde.experiments import write_csv
from sde.models import DoubleWell


@njit
def choose(x, previous, tau, hmax):
    """Scalar-loop specialization of the vector drift-defect controller."""
    for k in range(max(0, previous - 1), 53):
        h = hmax * 2.0 ** (-k)
        defect = 0.0
        for u in x:
            f = u - u**3
            y = u + h * f
            defect += (y - y**3 - f) ** 2
        if defect <= tau * tau:
            return k, h
    raise RuntimeError("Step resolution exhausted")


@njit
def collect(dim, paths, horizon, tau, hmax, seed, bins, radius):
    np.random.seed(seed)
    counts = np.zeros(bins, np.int64)
    logsum = np.zeros(bins)
    duration = np.zeros(bins)
    histogram = np.zeros(53, np.int64)
    for _ in range(paths):
        x = np.full(dim, 0.25)
        t = 0.0
        previous = 0
        while t < horizon:
            k, h = choose(x, previous, tau, hmax)
            previous = k
            dt = min(h, horizon - t)
            if t + dt <= t:
                raise RuntimeError("No progress")
            j = int(np.floor((x[0] + radius) * bins / (2 * radius)))
            histogram[k] += 1
            if 0 <= j < bins:
                counts[j] += 1
                logsum[j] += np.log2(h)
                duration[j] += dt
            for i in range(dim):
                x[i] += dt * (x[i] - x[i] ** 3) + np.sqrt(dt) * np.random.randn()
            t += dt
    return counts, logsum, duration, histogram


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--paths", type=int, default=200)
    parser.add_argument("--horizon", type=float, default=200.0)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--hmax", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=7190)
    args = parser.parse_args()
    settings = vars(args).copy()
    out = settings.pop("out")
    if args.paths < 1 or not all(
        np.isfinite(v) and v > 0 for v in (args.horizon, args.tau, args.hmax)
    ):
        parser.error("Use positive finite parameters.")
    out.mkdir(exist_ok=True, parents=True)
    bins, radius = 250, 2.5
    width = 2 * radius / bins
    centers = -radius + (np.arange(bins) + 0.5) * width
    density = DoubleWell(1).marginal_invariant_density(centers)
    state_rows = []
    step_rows = []
    for d in (1, 2, 3):
        counts, logs, times, hist = collect(
            d, args.paths, args.horizon, args.tau, args.hmax, args.seed + d, bins, radius
        )
        print(f"{d}D: {hist.sum():,} steps", flush=True)
        for i, x in enumerate(centers):
            state_rows.append(
                dict(
                    dimension=d,
                    x=x,
                    count=counts[i],
                    mean_log2_h=logs[i] / counts[i] if counts[i] else np.nan,
                    duration=times[i],
                    density=times[i] / (args.paths * args.horizon * width),
                    analytic=density[i],
                )
            )
        for k in np.flatnonzero(hist):
            step_rows.append(
                dict(
                    dimension=d,
                    k=k,
                    log2_h=np.log2(args.hmax) - k,
                    count=hist[k],
                    fraction=hist[k] / hist.sum(),
                )
            )
    write_csv(out / "section7_state.csv", state_rows)
    write_csv(out / "section7_steps.csv", step_rows)
    (out / "section7.json").write_text(
        json.dumps(dict(**settings, bins=bins, radius=radius, initial=0.25, initial_k=0), indent=2)
    )
    from sde.plots import section7

    section7(state_rows, step_rows, out)


if __name__ == "__main__":
    main()
