"""Reserved interface for the paper's second (adaptive symplectic) scheme."""


def run_adaptive_symplectic(model, x0, T, tau, hmax, rng):
    raise NotImplementedError(
        "Partner contribution: adaptively integrate the Langevin model using the symplectic scheme."
    )
