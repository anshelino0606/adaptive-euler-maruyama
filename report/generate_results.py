"""Regenerate the short measured-results LaTeX block from archived standard CSVs."""

import csv
import json
from pathlib import Path

ROW_END = r"\\"
ROOT = Path(__file__).resolve().parents[1]


def read(name):
    with (ROOT / "results" / name).open() as f:
        return list(csv.DictReader(f))


def main():
    con = read("convergence.csv")
    sl = read("slopes.csv")
    mc = read("mc_comparison.csv")
    pr = read("path_reference_refinement.csv")[0]
    pde = read("pde_refinement.csv")[-1]
    meta = json.loads((ROOT / "results/run_metadata.json").read_text())
    adaptive = [r for r in con if r["method"] == "adaptive"]
    fixed = [r for r in con if r["method"] == "fixed Euler"]
    result = [r"\subsection{Measured finite-time results}"]
    result.append(
        f"The archived run used {meta['paths']:,} paths per convergence setting and seed {meta['seed']}. "
        f"The refined backward PDE gives $\\mathbb E[\\cos(X_1(T))]\\approx {float(pde['cos']):.7f}$ "
        f"and $\\mathbb E[\\|X_T\\|^2]\\approx {float(pde['energy']):.7f}$. "
        f"Halving the path-reference step gave a coupled RMS difference of {float(pr['rms']):.3g}. "
        "This is a numerical refinement diagnostic, not an exact error bound."
    )
    result += [
        r"\begin{center}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Method & Parameter & Mean steps & Strong RMS & Cosine paired bias\\",
        r"\midrule",
    ]
    for row in [adaptive[0], adaptive[-1], fixed[0], fixed[-1]]:
        result.append(
            f"{row['method']} & {float(row['parameter']):.5g} & {float(row['mean_steps']):.1f} & "
            f"{float(row['strong_rms']):.5f} & {float(row['cos_paired_bias']):+.5f}" + ROW_END
        )
    result += [r"\bottomrule", r"\end{tabular}", r"\end{center}"]
    slopes = {
        row["method"]: float(row["slope"])
        for row in sl
        if row["metric"] == "strong RMS vs parameter"
    }
    result.append(
        f"The fitted terminal RMS slopes are {slopes['adaptive']:.2f} in tolerance and "
        f"{slopes['fixed Euler']:.2f} in fixed step size. "
        "These estimates describe the chosen refinement range. The two parameters "
        "have different meanings, so we also compare the errors at similar work."
    )
    result += [
        r"\begin{center}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Estimator & Estimate & SE & Production work & Total work\\",
        r"\midrule",
    ]
    for row in mc:
        result.append(
            f"{row['estimator']} & {float(row['mean']):.5f} & {float(row['se']):.5f} & "
            f"{int(row['production_work'])} & {int(row['total_work'])}" + ROW_END
        )
    result += [r"\bottomrule", r"\end{tabular}", r"\end{center}"]
    methods = {row["estimator"]: row for row in mc}

    def ratio(field):
        return int(methods["MLMC"][field]) / int(methods["MC"][field])

    result.append(
        f"The ratios of MLMC work to ordinary MC work are {ratio('production_work'):.2f} "
        f"for production and {ratio('total_work'):.2f} including pilot simulations. "
        "The sampling budget excludes the common discretisation bias."
    )
    sweep = ROOT / "results/mc_sweep.csv"
    if sweep.exists():
        ext = read("mc_sweep.csv")
        result += [
            r"\begin{center}",
            r"\begin{tabular}{llrrr}",
            r"\toprule",
            r"Sampling budget & Method & SE & Production work & Total work\\",
            r"\midrule",
        ]
        for row in ext:
            result.append(
                f"{float(row['epsilon']):.3g} & {row['estimator']} & {float(row['se']):.4f} & "
                f"{int(row['production_work'])} & {int(row['total_work'])}" + ROW_END
            )
        result += [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{center}",
            "Additional sampling budgets use independently seeded pilot and production runs; they illustrate the amortisation of pilot work, not an asymptotic complexity fit.",
        ]
    (ROOT / "report/measured_results.tex").write_text("\n".join(result) + "\n")


if __name__ == "__main__":
    main()
