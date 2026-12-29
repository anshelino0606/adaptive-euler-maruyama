"""Fixed-finest-level MC vs MLMC. Independent pilots and production streams."""

import numpy as np

from .simulation import simulate
from .statistics import observable


def samples(model, fine, coarse, x0, T, n, rng, name="cos", batch=1024):
    values = []
    costs = []
    for start in range(0, n, batch):
        size = min(batch, n - start)
        r = simulate(model, [fine] if coarse is None else [fine, coarse], x0, T, size, rng)
        if any(not a.finite.all() for a in r):
            raise FloatingPointError("Nonfinite paths: MLMC estimate not trustworthy.")
        z = observable(r[0].final, name)
        if coarse is not None:
            z = z - observable(r[1].final, name)
        cost = sum(a.work for a in r)
        values.append(z)
        costs.append(cost)
    return np.concatenate(values), np.concatenate(costs)


def allocate(variance, cost, target_variance, max_samples=200_000):
    """Round up the minimum-work allocation. Keep two draws to estimate variance."""
    variance, cost = np.asarray(variance, float), np.asarray(cost, float)
    if (
        variance.shape != cost.shape
        or variance.ndim != 1
        or not variance.size
        or not np.all(np.isfinite(variance))
        or not np.all(np.isfinite(cost))
        or np.any(variance < 0)
        or np.any(cost <= 0)
        or not np.isfinite(target_variance)
        or target_variance <= 0
    ):
        raise ValueError("Invalid variances, costs or sampling target.")
    counts = np.maximum(
        2, np.ceil(np.sqrt(variance / cost) * np.sqrt(variance * cost).sum() / target_variance)
    )
    if counts.sum() > max_samples:
        raise RuntimeError("MLMC sample budget exceeded. Increase the budget or relax epsilon.")
    return counts.astype(int)


def compare(
    model,
    levels,
    x0,
    T,
    epsilon=0.025,
    pilot=256,
    seed=2027,
    name="cos",
    max_samples=200_000,
    batch=1024,
):
    """epsilon allocates sampling variance epsilon^2/2; no automatic bias guarantee.

    Return individual level statistics, estimators and measured work. MC uses
    exactly the same finest marginal. Pilot costs are included in total cost.
    """
    if len(levels) < 2 or pilot < 2 or not np.isfinite(epsilon) or epsilon <= 0 or batch < 1:
        raise ValueError("Invalid MLMC configuration.")
    streams = np.random.SeedSequence(seed).spawn(2 * len(levels) + 2)

    def rng(i):
        return np.random.default_rng(streams[i])

    pilot_rows = []
    for i, lev in enumerate(levels):
        z, c = samples(
            model, lev, None if i == 0 else levels[i - 1], x0, T, pilot, rng(i), name, batch
        )
        pilot_rows.append(
            dict(
                level=i,
                pilot_mean=float(z.mean()),
                pilot_var=float(z.var(ddof=1)),
                pilot_cost=float(c.mean()),
                pilot_work=int(c.sum()),
            )
        )
    V = np.array([r["pilot_var"] for r in pilot_rows])
    C = np.array([r["pilot_cost"] for r in pilot_rows])
    target = epsilon**2 / 2
    M = allocate(V, C, target, max_samples)

    rows = []
    for i, (lev, m) in enumerate(zip(levels, M, strict=True)):
        z, c = samples(
            model,
            lev,
            None if i == 0 else levels[i - 1],
            x0,
            T,
            int(m),
            rng(len(levels) + i),
            name,
            batch,
        )
        rows.append(
            dict(
                **pilot_rows[i],
                n=int(m),
                mean=float(z.mean()),
                variance=float(z.var(ddof=1)),
                cost_per_sample=float(c.mean()),
                production_work=int(c.sum()),
            )
        )
    p, pc = samples(model, levels[-1], None, x0, T, pilot, rng(-2), name, batch)
    n_mc = max(2, int(np.ceil(p.var(ddof=1) / target)))
    if n_mc > max_samples:
        raise RuntimeError("MC sample budget exceeded; relax epsilon.")
    z, c = samples(model, levels[-1], None, x0, T, n_mc, rng(-1), name, batch)
    ml_var = sum(r["variance"] / r["n"] for r in rows)
    estimates = [
        dict(
            estimator="MLMC",
            mean=sum(r["mean"] for r in rows),
            se=float(np.sqrt(ml_var)),
            pilot_work=sum(r["pilot_work"] for r in rows),
            production_work=sum(r["production_work"] for r in rows),
            n_samples=int(M.sum()),
            target_se=float(np.sqrt(target)),
        ),
        dict(
            estimator="MC",
            mean=float(z.mean()),
            se=float(z.std(ddof=1) / np.sqrt(n_mc)),
            pilot_work=int(pc.sum()),
            production_work=int(c.sum()),
            n_samples=n_mc,
            target_se=float(np.sqrt(target)),
        ),
    ]
    for row in estimates:
        row["total_work"] = row["pilot_work"] + row["production_work"]
    return rows, estimates
