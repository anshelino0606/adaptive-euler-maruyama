"""Finite-time Monte Carlo diagnostics for the independent double wells."""

import csv
import math

import numpy as np

from .schemes import Scheme
from .simulation import Result, simulate
from .statistics import observable, summary


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rms_stats(sq):
    mean, se = summary(sq)
    rms = math.sqrt(max(0.0, mean))
    return rms, (se / (2 * rms) if rms > 0 else 0.0)


def coupled_batches(model, schemes, x0, T, n, seed, batch=1024):
    rng = np.random.default_rng(seed)
    lists = [[] for _ in schemes]
    for start in range(0, n, batch):
        r = simulate(model, schemes, x0, T, min(batch, n - start), rng)
        for group, a in zip(lists, r, strict=True):
            group.append(a)
    return [
        Result(
            **{
                key: np.concatenate([getattr(a, key) for a in group])
                for key in Result.__dataclass_fields__
            }
        )
        for group in lists
    ]


def convergence(model, x0, study, seed, pde, out):
    """Compare adaptive and fixed Euler on the same path as the fine reference."""
    T, n, ref_h = study.horizon, study.paths, study.reference_h
    levels = study.tolerances(study.levels)
    rows = []
    for i, tau in enumerate(levels):
        methods = [study.adaptive(tau), Scheme.euler(tau / 2), Scheme.reference(ref_h)]
        print(f"convergence: tau={tau:.6g}, paths={n}", flush=True)
        a, b, ref = coupled_batches(model, methods, x0, T, n, seed + i, study.batch)
        if not ref.finite.all():
            raise RuntimeError("Reference failed.")
        for name, r, param in [("adaptive", a, tau), ("fixed Euler", b, tau / 2)]:
            row = dict(
                method=name,
                parameter=param,
                paths=n,
                failures=int((~r.finite).sum()),
                mean_steps=float(r.steps.mean()),
                effective_h=float(r.sum_h2.mean() / T),
                max_step=float(r.max_h.max()),
                mean_work=float(r.work.mean()),
            )
            if r.finite.all():
                with np.errstate(over="ignore", invalid="ignore"):
                    sq = np.sum((r.final - ref.final) ** 2, axis=1)
                    obs = {k: observable(r.final, k) for k in ("cos", "energy")}
                if np.isfinite(sq).all() and all(np.isfinite(v).all() for v in obs.values()):
                    row["strong_rms"], row["strong_se"] = rms_stats(sq)
                    for k, v in obs.items():
                        row[k + "_estimate"], row[k + "_se"] = summary(v)
                        row[k + "_pde_bias"] = row[k + "_estimate"] - pde[k]
                        row[k + "_paired_bias"], row[k + "_paired_se"] = summary(
                            v - observable(ref.final, k)
                        )
                else:
                    row["failures"] += int((~np.isfinite(sq)).sum())
                    row["status"] = "moment overflow"
            if "strong_rms" not in row:
                for key in (
                    "strong_rms",
                    "strong_se",
                    *[
                        k + s
                        for k in ("cos", "energy")
                        for s in ("_estimate", "_se", "_pde_bias", "_paired_bias", "_paired_se")
                    ],
                ):
                    row[key] = float("nan")
            row["status"] = (
                "ok"
                if row["failures"] == 0 and np.isfinite(row["strong_rms"])
                else "invalid; no moment estimate"
            )
            rows.append(row)
    write_csv(out / "convergence.csv", rows)
    return rows
