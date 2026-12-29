# Finite-time results (included run)

All numbers below come from the included CSVs; they are not theoretical or synthetic plots.

**Setup:** 2D double well, independent unit Brownian components, initial state (0.25, 0.5), T=1, fixed maximum adaptive step 1/8, 4,096 paths per setting. Terminal path reference: fine drift-tamed Euler with step 1/2048, coupled on the same Brownian path.

## Reference checks

Backward PDE at the finest domain/grid: E[cos(X_1(T))] = 0.65009016 and E[||X_T||²] = 1.62460757. Refining the spatial grid from 0.0125 to 0.00625 changes these expectations by about 4.7e-6 and 1.6e-5, respectively. Enlarging the final domain from [-5,5] to [-6,6] changes them negligibly at displayed precision. These are refinement diagnostics, not certified exact values.

Halving the path-reference step yields terminal RMS difference 0.000248 (1,024 coupled paths). The smallest measured strong errors are still appreciably above this diagnostic.

## Convergence

| Method | Parameter | Terminal strong RMS | Paired cosine bias | Paired energy bias | Mean steps |
|---|---:|---:|---:|---:|---:|
| Adaptive Euler | 0.25 | 0.06718 | -0.00779 | +0.05948 | 17.1 |
| Adaptive Euler | 0.015625 | 0.02905 | -0.00237 | +0.01800 | 200.2 |
| Fixed Euler | 0.125 | 0.11086 | +0.00468 | -0.01137 | 8 |
| Fixed Euler | 0.0078125 | 0.00536 | +0.00028 | -0.00056 | 128 |

There were no nonfinite trajectories in these finite-time convergence experiments. Descriptive fitted strong slopes: adaptive 0.275 in tolerance and fixed Euler 1.085 in step length. Resolved paired weak slopes for cosine: 0.441 and 0.999; energy: 0.420 and 1.059. The original controller continues accepting some maximum-size steps, so tolerance reduction is not equivalent to uniform mesh refinement. The finite-time error-versus-work plot favors the fixed baseline over this range at fine resolutions; adaptive long-time behavior is a different question and is **reserved for the partner**.

See [strong convergence](strong_convergence.pdf), [weak convergence](weak_convergence.pdf) and [adaptive work](adaptive_work.pdf). The weak plots use signed bias with approximate 95% sampling intervals. Direct MC intervals are much wider than paired-reference intervals; paired differences retain the fine reference's discretisation error.

## MC versus MLMC

Same finest adaptive tolerance 0.015625; the following budget is a sampling allocation parameter, not a certified total error target.

| Sampling budget | Estimator | Observed SE | Production work | Total work incl. pilot |
|---:|---|---:|---:|---:|
| 0.015 | MC | 0.01088 | 814,114 | 1,311,070 |
| 0.015 | MLMC | 0.01023 | 238,436 | 1,717,208 |
| 0.005 | MC | 0.00354 | 7,640,066 | 8,131,550 |
| 0.005 | MLMC | 0.00349 | 2,122,201 | 3,636,938 |

At the first budget, MLMC production work is 3.41x smaller with similar measured SE, but pilot overhead outweighs those savings. At the tighter budget, MLMC total work is 2.24x smaller. The finest-grid bias is assessed separately and is common in expectation; no guaranteed total RMSE or complexity order is asserted for the original controller.

See [level variances, costs, and sample allocation](mlmc_levels.pdf), [same-tolerance comparison](mc_vs_mlmc.pdf), and [additional budget sweep](mc_sweep.pdf). Work counts evaluations plus updates, not measured wall-clock time.

## Comparison across five refinement levels

| Method | Strong RMS | Weak cosine | Weak squared norm |
|---|---:|---:|---:|
| Fixed EM | 1.085 | 0.999 | 1.059 |
| Paper adaptive EM | 0.275 | 0.441 | 0.420 |
| Capped adaptive EM | 0.834 | 0.851 | 0.850 |

These log-log slopes use h for fixed EM and tolerance for the adaptive methods. All five paired weak intervals excluded zero for each observable. The capped run changes both the maximum step and the initial index. Each estimate uses a coupled reference within its own run. The two adaptive runs use different time grids, so the between-run comparison is descriptive. These five-level fits cannot establish asymptotic convergence orders. See [weak rates](weak_rates.pdf) and [the figure supplement](convergence_figures.pdf).
