
import time
from sde.langevin_numba import (
    simulate_adaptive_em,
    simulate_fixed_em,
    simulate_adaptive_symplectic,
    simulate_fixed_symplectic,
)

args = (200.0, 20.0)
hist_args = (-4.0, 4.0, 120, -8.0, 8.0, 160)

tests = [
    ("Adaptive EM", simulate_adaptive_em, (*args, 0.2, 0.05, *hist_args)),
    ("Fixed EM", simulate_fixed_em, (*args, 0.01, *hist_args)),
    ("Adaptive symplectic", simulate_adaptive_symplectic, (*args, 0.2, 0.05, *hist_args)),
    ("Fixed symplectic", simulate_fixed_symplectic, (*args, 0.01, *hist_args)),
]

for name, function, parameters in tests:
    start = time.perf_counter()
    result = function(*parameters)
    elapsed = time.perf_counter() - start
    print(name, "time:", round(elapsed, 2), "s",
          "steps/unit:", result[2], "success:", result[3])
