# Adaptive Euler–Maruyama: finite-time convergence and Monte Carlo

Numerical Integration of Stochastic Differential Equations — group project.

## Problem statement

We investigate an explicit adaptive Euler–Maruyama discretisation of an Itô SDE with locally Lipschitz, potentially superlinear drift. The central questions treated in this part are whether the numerical terminal state converges in mean square, whether expectations of smooth observables converge, and how the work required for those expectations compares with fixed-step Euler and multilevel Monte Carlo (MLMC).

The source algorithm is Lamba, Mattingly & Stuart, *An Adaptive Euler–Maruyama Scheme for SDEs: Convergence and Stability* (arXiv:math/0601029). The convergence experiments use the independent double-well systems from Section 7; Section 9's Langevin model is fully specified in code to facilitate the partner's contribution. This is **one implemented adaptive method from the paper**. The baseline fixed-step Euler integrator and fine drift-tamed Euler reference are auxiliary comparisons; neither is presented as an additional method from the paper.

## Figures

Open [the annotated nine-page supplement](results/convergence_figures.pdf). To restyle all nine figures, edit `sde/paper.mplstyle` and run `python make_figures.py` from the project root after installing the requirements. This reads the archived CSVs and exports vector PDFs and 350 dpi PNGs without resampling. The optional `python report/figure_book.py` requires PyMuPDF and uses captions specific to the archived standard run. Update the captions before using it with other data.

Figures 7.1 and 7.2 are independent reconstructions of the [paper](https://arxiv.org/pdf/math/0601029). Each dimension uses 200 paths of duration 200. Our choices are unit maximum step, tolerance 0.005, initial coordinate 0.25, previous index zero and 250 equal bins over [-2.5, 2.5]. The histograms count nominal accepted steps. The marginal uses executed durations and divides by total simulated time and bin width. See `results/section7.json` for the seed. Section 9 and stability analysis remain with the project partner.

## Run

Python 3.10+ recommended. From this directory:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_experiments.py --profile quick --out results_quick
python run_experiments.py --profile standard --out results
python run_experiments.py --profile standard --capped --skip-mlmc --out results/capped
python run_mc_sweep.py --out results
python run_section7.py --out results
python make_figures.py
python report/generate_results.py
```

The archive contains a **completed standard run** with reproducible seed and saved CSVs and plots, so no rerun is needed to inspect results. The `quick` profile is for smoke testing, `full` increases sampling/resolution (potentially expensive). Use `--paths 8192`, `--seed 123`, `--epsilon 0.02`, `--dimension 1` or `--dimension 3` as needed. `--kappa 0.25` is an optional multiplicative-noise extension, not part of the default results. `--skip-mlmc` runs only the convergence experiments. Output directories are independently selectable.

## Extending the study

New runs default to `runs/latest` for convergence and `runs/sweep` for the separate MC sweep. Use a distinct output directory for each configuration. The commands above explicitly regenerate the archived results. The LaTeX generator reads the standard files in `results/`. Its surrounding text describes that benchmark.

```bash
python run_experiments.py --profile quick --dimension 3 --initial .2 .3 .4 --capped --out runs/capped
python run_experiments.py --profile quick --sigma .8 --horizon .5 --hmax .2 --tau0 .125 --levels 4 --out runs/noise
python run_experiments.py --help
```

All finite-time settings live in `sde/config.py`. Use `dataclasses.replace(PROFILES["quick"], capped=True)` to build a variant in Python. The fixed baseline uses half the tolerance as its nominal step. Choose simple decimal or dyadic times that fit the common tick scale. The standard run stores the seed, batch size, software versions and study configuration. Changing batch size changes random-number assignment.

The two structural interfaces in `sde/simulation.py` let additional models and integrators use the same path coupling. A model supplies state and noise dimensions, drift and noise action. An integrator implements `propose` and `advance`. The former selects a nominal step before new noise is available. The latter uses the actual step and its accumulated Brownian increment. See `tests/test_extensions.py` for a minimal independent integrator. The finite-time PDE and the plotted observables are specific to the independent double wells. A different benchmark needs its own reference.

For development, install Ruff and run `ruff check .`, `ruff format --check .` and the unit tests above.

## Structure

```text
sde/
  config.py          immutable study settings and refinement profiles
  experiments.py     batched finite-time error measurements
  plots.py           report graphics
  models.py          complete double-well and Langevin models; OU validation
  schemes.py         adaptive controller, fixed Euler, fine tamed reference
  simulation.py      vectorised common Brownian union-mesh simulator
  references.py      backward Kolmogorov PDE and refinement
  statistics.py      observables, sampling errors, fitted slopes
  mlmc.py            pilot allocation and MC/MLMC same-target comparison
  stability.py       RESERVED for partner
  symplectic.py      RESERVED for partner
tests/               sixteen unit / numerical sanity tests
run_experiments.py   reproducible driver
report/              merge-ready LaTeX sections; partner handoff
results/             actual experiment CSVs and figures
```

## Model and methods

The driving Brownian motion has independent components. The default experiment uses two independent scalar copies of

\[
dX=(X-X^3)\,dt+dW,
\]

with X(0)=(0.25,0.5), T=1. The vector drift satisfies one-sided Lipschitz constant 1 and dissipativity \(x\cdot f(x)\le m-\|x\|^2\). The diffusion is the identity. The critical set of \(Df(x)f(x)\) is the Cartesian product of the five scalar roots \(0,\pm1,\pm1/\sqrt3\). The 2D experiment is selected because the paper's degeneracy-avoidance hypothesis need not hold in 1D. A scalar experiment is supported but must not be interpreted as verifying that hypothesis.

The controller implements
\[
k_n=\min\{k\ge\max(0,k_{n-1}-1):\|f(x_n+2^{-k}H f(x_n))-f(x_n)\|\le\tau\}.
\]
The maximum step H is 1/8, **fixed independently of tolerance**, and the initial nominal step is chosen no larger than tau squared (dyadic). The last step is shortened to T *after* acceptance; this evaluates the continuous frozen-coefficient interpolant at T. No noise is generated during candidate refinement. The correct signed restriction is k_n >= k_(n-1)-1, which prevents step growth beyond a factor of two. It is not the reverse inequality in the early team draft.

Time is represented on an exact common rational lattice (2^-44 for the default dyadic parameters), avoiding floating-point endpoint ambiguity (no Brownian increments on unvisited ticks). If the requested step would be smaller than the lattice resolution or the event limit is exceeded, a descriptive exception is raised. No clipping of states, skipped failed paths, or silent step-size floors are permitted. Failed paths are counted; convergence and MC moment estimates are not reported for a sample containing failures.

## Experimental methodology

1. **Strong:** compute the terminal RMS norm against an independently refined fine drift-tamed Euler reference, driven by the *same* Brownian motion. Use the chronological union of the two meshes to aggregate Brownian increments. The fine reference is not exact; inspect path_reference_refinement.csv to assess its resolution. This is terminal RMS, not the supremum-in-time norm of Theorem 1.
2. **Weak:** smooth observables cos(x_1) and sum(x_i^2). Two estimates are recorded: (i) signed mean difference from the fine path reference, using paired increments and paired standard errors; (ii) direct Monte Carlo estimate minus an independent backward-PDE reference. The latter is noisier. The backward PDE uses Crank–Nicolson, central differences where nonnegative rates permit them, upwinding otherwise, and reflecting boundaries on a truncated interval. pde_refinement.csv checks spatial/temporal and domain refinement. No exact finite-time solution is assumed.
3. **Work:** compare average steps, effective step sum(h_n^2)/T and a deterministic work proxy (actual drift evaluations, including the diagnostic end-state check, plus one cost unit per numerical update). Work is not measured wall-clock time nor equivalent to floating-point operation counts. The same work definition is used in MC/MLMC.
4. **Monte Carlo:** compare direct MC and coupled MLMC at the *same finest adaptive tolerance* for cos(x_1). The level hierarchy uses the original uncapped controller. Pilot and production samples use independent random streams. Allocate sampling variance epsilon^2/2; the actual finest-grid bias is assessed against the PDE reference. The comparison does not guarantee RMSE <= epsilon unless the bias and measured sampling variance meet the budget. The CSV includes pilot costs and actual production sample counts. The signed difference from the PDE estimate includes sampling noise. Estimating total RMSE empirically requires independent repetitions.

The weak analysis shows signed bias with approximate 95% sampling intervals and absolute bias on logarithmic axes. slopes.csv fits strong RMS to the discretisation parameter; weak fits use absolute paired differences only when statistically distinguishable from zero (at least two resolved levels required). A fitted slope is descriptive, not a convergence theorem. Paired bias is relative to the fine *numerical* reference, while the direct-MC bias is relative to the independently refined deterministic PDE. Slope guides are illustrative.

## Partner handoff — deliberately not implemented

* Stability analysis (discrete Lyapunov bounds, ergodicity and invariant-measure convergence).
* Long-time Langevin numerical experiments and time-weighted empirical density comparisons.
* Adaptive symplectic scheme from Section 9, comparison with adaptive Euler for Langevin.
* Combined final discussion/conclusions after the two contributions are merged.

The complete Langevin drift, diffusion, potential, damping and exact stationary-density functions are already in models.py. The common simulator is not restricted to the double-well model:

```python
import numpy as np
from sde.models import Langevin
from sde.schemes import Scheme
from sde.simulation import simulate

model = Langevin()
results, histories = simulate(
    model,
    [Scheme.adaptive(tau=0.075, hmax=0.2, initial_k=0)],
    [0.0, 0.0],
    T=1.0,
    n_paths=1,
    rng=np.random.default_rng(42),
    record=True,
)
# Each history row: physical time, state, executed step length, accepted k.
```

This example is merely a finite-time integrator interface, not a long-time result. The shared rational time lattice supports the paper's H=0.2; extremely fine or large-time lattices may require a separate time representation. No long-time claims for the hypoelliptic Langevin system are made here. Integrating out the shared work should not overwrite either partner's files.

## References

* H. Lamba, J. C. Mattingly, A. M. Stuart, *An Adaptive Euler–Maruyama Scheme for SDEs: Convergence and Stability*, IMA J. Numer. Anal. (2007), https://arxiv.org/abs/math/0601029.
* M. Hutzenthaler, A. Jentzen, P. E. Kloeden, *Strong convergence of an explicit numerical method for SDEs with nonglobally Lipschitz continuous coefficients* (2012), https://arxiv.org/abs/1010.3756. Fine path reference only.
* M. B. Giles, *Multilevel Monte Carlo Path Simulation* (2008), https://people.maths.ox.ac.uk/~gilesm/mlmc.html.
* W. Fang, M. B. Giles, *Adaptive Euler-Maruyama method for SDEs with non-globally Lipschitz drift: Part I, Finite Time Interval*, https://arxiv.org/abs/1609.08101.
