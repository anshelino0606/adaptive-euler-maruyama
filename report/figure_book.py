"""Assemble the annotated figure supplement for the archived standard run."""

from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[1] / "results"
PAGES = [
    (
        "fig_7_1",
        "Step selection in the double well",
        "Reconstruction of Figure 7.1 in Lamba, Mattingly and Stuart (2007), arXiv:math/0601029. Each dimension uses 200 trajectories of length 200 with unit additive noise and drift x - x cubed in each coordinate.",
        "The left panels average the nominal log step at update times. The right panels weight observations by elapsed time. Counting updates equally would overrepresent states where the solver takes short steps. The dashed curve is proportional to exp(x squared - x to the fourth / 2).",
    ),
    (
        "fig_7_2",
        "How dimension changes the step distribution",
        "Reconstruction of Figure 7.2. Each bar gives the fraction of proposals accepted at a given nominal step among all accepted steps, before final-time clipping. Larger dimensions shift mass toward shorter steps because the test combines defects across coordinates.",
        "For both reconstructions we chose a maximum step of 1, tolerance 0.005, initial coordinate 0.25 and previous index 0. These are independent simulations. The bars and density estimates need not coincide with the published samples.",
    ),
    (
        "strong_convergence",
        "Terminal strong error and computational work",
        "At T = 1, each estimate uses 4,096 paths starting at (0.25, 0.5). The root mean square distance pairs each approximation with drift-tamed Euler at step 1/2048 on the same Brownian path. Halving that reference step changed endpoints by 0.000248 RMS in a separate check.",
        "Fitted slopes are 1.085 for fixed Euler-Maruyama, 0.275 for adaptive and 0.834 for capped adaptive. The horizontal parameter is step size for fixed Euler and tolerance for adaptive methods. The work panel compares drift evaluations plus updates.",
    ),
    (
        "adaptive_work",
        "What the tolerance controls",
        "The effective step weights each executed step by its share of elapsed time. The original controller can take relatively large steps where the drift defect is small. Reducing the tolerance therefore has a different effect from uniformly halving the time step.",
        "The paper controller uses a maximum step of 1/8 and an initial previous step at most tolerance squared. Our extension also limits the maximum step by the tolerance and starts at index zero. Both settings change, so this comparison cannot isolate the effect of the cap.",
    ),
    (
        "weak_rates",
        "Weak error for two observables",
        "Each point is the magnitude of the sample mean of paired observable differences. Taking the absolute value after averaging preserves cancellation. Fits use levels whose approximate 95% signed intervals exclude zero. All five levels qualified in this run.",
        "For cosine the fitted slopes are 0.999, 0.441 and 0.851 in legend order. For squared norm they are 1.059, 0.420 and 0.850. These finite-range measurements depend on the observable and reference discretisation. They do not establish asymptotic orders.",
    ),
    (
        "weak_convergence",
        "Signed bias and sampling uncertainty",
        "Left panels use common Brownian increments to reduce the variance of differences. Right panels compare the sample mean directly with an independent backward Kolmogorov calculation. The PDE estimates are 0.650090 for cosine and 1.624608 for squared norm.",
        "Bars show approximate 95% sampling intervals. They exclude numerical reference uncertainty. An interval crossing zero leaves the sign unresolved, even if the corresponding paired estimate has a clear sign.",
    ),
    (
        "mlmc_levels",
        "Where multilevel sampling spends its effort",
        "Level zero estimates the coarsest expectation. Each finer level estimates a coupled difference between successive adaptive tolerances for the cosine observable. The level means telescope to the finest discretised expectation.",
        "The measured variance drops sharply after level zero. Finer samples cost more, so the allocation places most production draws on the coarse level. Work counts drift evaluations and updates.",
    ),
    (
        "mc_vs_mlmc",
        "Monte Carlo at a common finest tolerance",
        "Both estimators target the original adaptive scheme. At a sampling budget of 0.015, multilevel production used 238,436 work units versus 814,114 for direct Monte Carlo. The estimates agree within sampling uncertainty.",
        "Pilot sampling reverses the cost ranking in this run. Total work was 1.72 million units for multilevel and 1.31 million for direct sampling. The horizontal reference line is a numerical PDE estimate.",
    ),
    (
        "mc_sweep",
        "When pilot costs matter",
        "Each budget sets a target sampling standard error equal to the budget divided by the square root of two. Production work favours multilevel sampling at all three settings. Including pilots, multilevel sampling costs less only at the tightest tested budget.",
        "The finest tolerance stays fixed across this comparison. Discretisation bias remains, and realised sampling errors can exceed the targets. Three budgets provide a cost comparison for this experiment, without determining a complexity exponent.",
    ),
]


def main():
    book = fitz.open()
    ink = (0.08, 0.17, 0.25)
    teal = (0.01, 0.4, 0.39)
    for i, (name, title, description, interpretation) in enumerate(PAGES, 1):
        with fitz.open(ROOT / f"{name}.pdf") as source:
            rect = source[0].rect
            bottom = 94 + 515 * rect.height / rect.width
            page = book.new_page(width=595, height=bottom + 166)
            page.insert_text(
                (40, 32),
                "NUMERICAL SDEs     /     ADAPTIVE EULER-MARUYAMA",
                fontname="hebo",
                fontsize=9,
                color=teal,
            )
            page.insert_text((520, 32), f"{i:02} / 09", fontsize=9, color=teal)
            page.insert_text((40, 68), title, fontname="Times-Bold", fontsize=22, color=ink)
            page.show_pdf_page(fitz.Rect(40, 94, 555, bottom), source, 0)
            page.draw_line((40, bottom + 16), (555, bottom + 16), color=teal, width=0.65)
            for offset, paragraph in [(30, description), (92, interpretation)]:
                box = fitz.Rect(40, bottom + offset, 555, bottom + offset + 61)
                if page.insert_textbox(box, paragraph, fontsize=10, color=ink, lineheight=1.35) < 0:
                    raise ValueError(name)
    book.set_toc([[1, row[1], i] for i, row in enumerate(PAGES, 1)])
    book.save(ROOT / "convergence_figures.pdf", garbage=4, deflate=True)


if __name__ == "__main__":
    main()
