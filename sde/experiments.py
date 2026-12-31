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

def stability_curve(model, x0, study, seed, out):
    """Track empirical second moments for all three EM schemes."""
    rng = np.random.default_rng(seed)
    times = np.linspace(0, 5 * study.horizon, 101)
    tolerances = [study.tau0 / 2]
    methods = {"fixed Euler": lambda tau: Scheme.euler(tau), "adaptive": lambda tau: Scheme.adaptive(tau, study.hmax), "capped": lambda tau: Scheme.capped(tau, study.hmax)}

    dimension = len(x0)
    diffusion_bound = study.sigma * (1 + abs(getattr(model, "kappa", 0.0)))
    constant = dimension * (2 + diffusion_bound**2) / 2
    x0_squared = np.sum(np.asarray(x0)**2)
    bound = np.exp(-2 * times) * x0_squared + constant * (1 - np.exp(-2 * times))
    rows = []

    for name, factory in methods.items():
        for tau in tolerances:
            print(f"Second moment: {name}, tau={tau:g}")
            paths = []
            scheme = factory(tau)

            for _ in range(study.paths):
                results, histories = simulate(model, [scheme], x0, times[-1], 1, rng, record=True)
                if not results[0].finite[0]:
                    continue

                history = histories[0]
                path_times = np.array([item[0] for item in history])
                states = np.array([item[1] for item in history])
                values = np.sum(states**2, axis=1)
                paths.append(np.interp(times, path_times, values))

            paths = np.asarray(paths)
            mean = paths.mean(axis=0) if len(paths) else np.full(len(times), np.nan)
            error = paths.std(axis=0, ddof=1) / np.sqrt(len(paths)) if len(paths) > 1 else np.zeros(len(times))

            for t, value, se, theoretical in zip(times, mean, error, bound, strict=True):
                rows.append({"scheme": name, "tolerance": tau, "time": t, "mean_square": value, "standard_error": se, "theoretical_bound": theoretical, "paths": len(paths)})

    write_csv(out / "stability_curve.csv", rows)
    return rows


def exponential_moment(model, x0, study, seed, out, lam=0.05, c=0.15):
    """Estimate exponential supremum moments and plot one chosen envelope."""
    rng = np.random.default_rng(seed)
    times = np.linspace(0, 10 * study.horizon, 101)
    tolerances = [study.tau0 / 2]
    methods = {"fixed Euler": lambda tau: Scheme.euler(tau), "adaptive": lambda tau: Scheme.adaptive(tau, study.hmax), "capped": lambda tau: Scheme.capped(tau, study.hmax)}

    rows = []
    x0_squared = np.sum(np.asarray(x0)**2)
    envelope = np.exp(lam * x0_squared + c * times)

    for name, factory in methods.items():
        for tau in tolerances:
            print(f"Exponential moment: {name}, tau={tau:g}")
            samples = []
            scheme = factory(tau)

            for _ in range(study.paths):
                results, histories = simulate(model, [scheme], x0, times[-1], 1, rng, record=True)
                if not results[0].finite[0]:
                    continue

                history = histories[0]
                path_times = np.array([item[0] for item in history])
                states = np.array([item[1] for item in history])
                squared_norms = np.sum(states**2, axis=1)

                # Running maximum over the recorded numerical path.
                running_max = np.maximum.accumulate(squared_norms)
                indices = np.maximum(np.searchsorted(path_times, times, side="right") - 1, 0)
                samples.append(np.exp(lam * running_max[indices]))

            samples = np.asarray(samples)
            mean = samples.mean(axis=0) if len(samples) else np.full(len(times), np.nan)
            error = samples.std(axis=0, ddof=1) / np.sqrt(len(samples)) if len(samples) > 1 else np.zeros(len(times))

            for t, value, se, theoretical in zip(times, mean, error, envelope, strict=True):
                rows.append({"scheme": name, "tolerance": tau, "time": t, "mean": value, "standard_error": se, "envelope": theoretical, "lambda": lam, "c": c, "paths": len(samples)})

    write_csv(out / "exponential_moment.csv", rows)
    print(f"Using illustrative envelope constant c={c:g}")
    return rows


def embedded_chain_curve(model, x0, study, seed, out, delta=1.0, n_embedded=60, n_paths=256, n_burn=100, n_reference=50):
    """Estimate convergence of the adaptive embedded chain."""
    rng = np.random.default_rng(seed)

    if delta <= 5 * study.hmax:
        raise ValueError("Theorem 5.3 requires delta > 5*hmax.")

    tolerances = [study.tau0, study.tau0 / 2, study.tau0 / 4]
    n_paths = min(n_paths, study.paths)
    n_reference = min(n_reference, study.paths)

    def extract_embedded(history, count):
        """Extract (x_{N_j+1}, k_{N_j}) from a recorded trajectory."""
        starts = np.array([item[0] for item in history[:-1]])
        values = np.full(count, np.nan)
        indices = np.full(count, np.nan)
        previous_time = 0.0

        for j in range(count):
            target = previous_time + delta
            n = np.searchsorted(starts, target, side="left")
            if n >= len(starts):
                break

            # history[n+1] contains x_{n+1} and the index k_n.
            endpoint = history[n + 1]
            state = np.asarray(endpoint[1])
            values[j] = np.sum(state**2)
            indices[j] = endpoint[3]
            previous_time = starts[n]

        return values, indices

    rows = []

    for tau in tolerances:
        print(f"Embedded chain: tau={tau:g}")
        scheme = Scheme.adaptive(tau, study.hmax)

        # Main trajectories.
        main_T = n_embedded * (delta + scheme.hmax) + scheme.hmax
        values = np.full((n_paths, n_embedded), np.nan)
        indices = np.full((n_paths, n_embedded), np.nan)

        for p in range(n_paths):
            result, histories = simulate(model, [scheme], x0, main_T, 1, rng, record=True)
            if not result[0].finite[0]:
                continue
            values[p], indices[p] = extract_embedded(histories[0], n_embedded)

        counts = np.sum(np.isfinite(values), axis=0)
        means = np.full(n_embedded, np.nan)
        errors = np.full(n_embedded, np.nan)
        mean_indices = np.full(n_embedded, np.nan)

        for j in range(n_embedded):
            valid = np.isfinite(values[:, j])
            if np.any(valid):
                means[j] = np.mean(values[valid, j])
                mean_indices[j] = np.mean(indices[valid, j])
            if np.sum(valid) > 1:
                errors[j] = np.std(values[valid, j], ddof=1) / np.sqrt(np.sum(valid))

        # Independent long-run trajectories for estimating pi(h).
        reference_count = n_burn + n_reference
        reference_T = reference_count * (delta + scheme.hmax) + scheme.hmax
        reference_means = []

        for p in range(n_paths):
            result, histories = simulate(model, [scheme], x0, reference_T, 1, rng, record=True)
            if not result[0].finite[0]:
                continue

            reference_values, _ = extract_embedded(histories[0], reference_count)
            tail = reference_values[n_burn:]
            if np.isfinite(tail).all():
                reference_means.append(np.mean(tail))

        reference_means = np.asarray(reference_means)
        if len(reference_means) < 2:
            raise RuntimeError(f"Too few valid reference paths for tau={tau:g}.")

        pi_hat = np.mean(reference_means)
        pi_error = np.std(reference_means, ddof=1) / np.sqrt(len(reference_means))
        print(f"  estimated pi(h)={pi_hat:.5g}, reference SE={pi_error:.3g}, valid reference paths={len(reference_means)}")

        for j in range(n_embedded):
            difference = abs(means[j] - pi_hat)
            # Approximate combined Monte Carlo uncertainty.
            combined_error = np.sqrt(errors[j]**2 + pi_error**2)
            rows.append({"scheme": "adaptive", "tolerance": tau, "index": j + 1, "mean_square": means[j], "standard_error": errors[j], "stationary_estimate": pi_hat, "stationary_standard_error": pi_error, "absolute_difference": difference, "difference_error": combined_error, "mean_step_index": mean_indices[j], "paths": int(counts[j]), "reference_paths": len(reference_means)})

    write_csv(out / "embedded_chain.csv", rows)
    return rows