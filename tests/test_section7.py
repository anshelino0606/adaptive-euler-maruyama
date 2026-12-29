import unittest

import numpy as np

from run_section7 import choose, collect
from sde.models import DoubleWell
from sde.schemes import TICKS, Scheme, select_step


class SectionSevenTests(unittest.TestCase):
    def test_controller_matches_batched_solver(self):
        for d in (1, 2, 3):
            x = np.random.default_rng(d).uniform(-2, 2, (80, d))
            previous = np.arange(len(x)) % 12
            h, k, _, _ = select_step(DoubleWell(d), Scheme("adaptive", 1.0, 0.005), x, previous)
            for i, state in enumerate(x):
                self.assertEqual(choose(state, previous[i], 0.005, 1.0), (k[i], h[i] / TICKS))

    def test_time_and_step_accounting(self):
        counts, _, duration, histogram = collect(2, 5, 1.17, 0.005, 1.0, 731, 100, 10.0)
        self.assertAlmostEqual(duration.sum(), 5 * 1.17)
        self.assertEqual(histogram.sum(), counts.sum())
