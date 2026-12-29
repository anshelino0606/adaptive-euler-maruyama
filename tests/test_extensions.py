"""Public contracts used by the numerical experiments and partner integrations."""

import unittest
from dataclasses import replace

import numpy as np

from sde.config import PROFILES
from sde.mlmc import allocate
from sde.models import DoubleWell
from sde.schemes import Scheme
from sde.simulation import simulate


class ExtensionTests(unittest.TestCase):
    def test_allocation_respects_variance_and_budget(self):
        variances = np.array([0.1, 0.003, 0.0])
        sizes = allocate(variances, [1, 5, 10], 0.001)
        self.assertLessEqual(np.sum(variances / sizes), 0.001)
        self.assertEqual(sizes[-1], 2)
        with self.assertRaises(RuntimeError):
            allocate(variances, [1, 5, 10], 1.0e-12, max_samples=10)

    def test_invalid_inputs(self):
        for value in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                Scheme.adaptive(value)
            with self.assertRaises(ValueError):
                replace(PROFILES["quick"], sigma=value)

    def test_capped_hierarchy(self):
        study = replace(PROFILES["quick"], capped=True, tau0=0.08)
        for scheme in study.hierarchy():
            self.assertLessEqual(scheme.hmax, scheme.tau)
            self.assertLessEqual(scheme.hmax, study.hmax)

    def test_duplicate_schemes_follow_same_path(self):
        scheme = Scheme.adaptive(0.0625)
        first, second = simulate(
            DoubleWell(), [scheme, scheme], [0.25, 0.5], 1.0, 64, np.random.default_rng(42)
        )
        np.testing.assert_array_equal(first.final, second.final)
        np.testing.assert_array_equal(first.steps, second.steps)

    def test_event_budget(self):
        with self.assertRaises(RuntimeError):
            simulate(
                DoubleWell(),
                [Scheme.euler(0.25)],
                [0.0, 0.0],
                1.0,
                2,
                np.random.default_rng(5),
                max_events=3,
            )

    def test_integrator_can_be_supplied_without_changing_simulator(self):
        class Translation:
            hmax = 0.25
            initial_k = 0

            def propose(self, model, x, previous, scale):
                return (
                    np.full(len(x), scale // 4),
                    previous,
                    np.zeros(len(x), dtype=int),
                    np.zeros_like(x),
                )

            def advance(self, model, x, h, dw, drift):
                return x + h[:, None]

        (path,) = simulate(
            DoubleWell(), [Translation()], [0.0, 1.0], 0.875, 3, np.random.default_rng(15)
        )
        np.testing.assert_allclose(path.final, np.tile([0.875, 1.875], (3, 1)))
