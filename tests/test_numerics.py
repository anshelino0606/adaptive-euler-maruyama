import unittest

import numpy as np

from sde.mlmc import compare
from sde.models import DoubleWell, Langevin, OrnsteinUhlenbeck
from sde.references import backward_reference
from sde.schemes import TICKS, Scheme, select_step
from sde.simulation import simulate


class Brownian:
    dimension = noise_dimension = 1

    def drift(self, x):
        return np.zeros_like(x)

    def noise(self, x, dw):
        return dw


class NumericalTests(unittest.TestCase):
    def test_controller_matches_search(self):
        model = DoubleWell(2)
        x = np.array([[0.25, 0.5], [2.0, -3.0], [0, 0], [1.0, 1.0]])
        previous = np.array([5, 2, 7, 3])
        scheme = Scheme.adaptive(0.0625, initial_k=3)
        ht, k, counts, f = select_step(model, scheme, x, previous)
        for j in range(len(x)):
            expected = max(0, previous[j] - 1)
            while (
                np.linalg.norm(model.drift(x[j] + scheme.hmax * 2.0 ** (-expected) * f[j]) - f[j])
                > scheme.tau
            ):
                expected += 1
            self.assertEqual(k[j], expected)
            self.assertLessEqual(ht[j] / TICKS, 2 * scheme.hmax * 2.0 ** (-int(previous[j])))
            self.assertGreaterEqual(counts[j], 2)

    def test_controller_exact_at_equilibrium(self):
        scheme = Scheme.adaptive(0.01, initial_k=8)
        h, k, _, _ = select_step(DoubleWell(1), scheme, np.array([[1.0]]), np.array([8]))
        self.assertEqual(k[0], 7)
        self.assertEqual(h[0] / TICKS, scheme.hmax / 2**7)

    def test_coupled_brownian_nonmatching(self):
        r = simulate(
            Brownian(),
            [Scheme.euler(0.125), Scheme.euler(0.1875), Scheme.adaptive(0.25)],
            [0.0],
            0.9375,
            1000,
            np.random.default_rng(42),
        )
        for a in r:
            np.testing.assert_allclose(a.final, a.brownian, atol=2e-15, rtol=0.0)
            self.assertTrue(a.finite.all())
        self.assertLess(abs(r[0].final.mean()), 0.1)
        self.assertLess(abs(r[0].final.var() - 0.9375), 0.12)

    def test_terminal_history_and_growth(self):
        scheme = Scheme.adaptive(0.02)
        model = DoubleWell(2)
        r, h = simulate(
            model, [scheme], [0.25, 0.5], 0.9375, 1, np.random.default_rng(14), record=True
        )
        ts = np.array([a[0] for a in h[0]])
        accepted = np.array([a[2] for a in h[0][1:]])
        k = np.array([a[3] for a in h[0]])
        self.assertEqual(ts[-1], 0.9375)
        self.assertTrue(np.all(np.diff(ts) > 0))
        self.assertTrue(np.all(np.diff(k) >= -1))
        self.assertAlmostEqual(accepted.sum(), 0.9375)
        self.assertEqual(len(ts) - 1, r[0].steps[0])
        for a, b in zip(h[0][:-1], h[0][1:], strict=True):
            nominal = scheme.hmax * 2.0 ** (-b[3])
            self.assertLessEqual(
                np.linalg.norm(model.drift(a[1] + nominal * model.drift(a[1])) - model.drift(a[1])),
                scheme.tau + 1e-14,
            )

    def test_decimal_langevin_maximum_step(self):
        r, h = simulate(
            Langevin(),
            [Scheme.adaptive(0.075, hmax=0.2, initial_k=0)],
            [0.0, 0.0],
            1.0,
            1,
            np.random.default_rng(42),
            record=True,
        )
        self.assertTrue(r[0].finite.all())
        self.assertEqual(h[0][-1][0], 1.0)
        self.assertAlmostEqual(sum(a[2] for a in h[0]), 1.0)

    def test_ou_fixed_mean_variance(self):
        model = OrnsteinUhlenbeck()
        a = simulate(model, [Scheme.euler(2**-7)], [0.4], 1.0, 8192, np.random.default_rng(123))[0]
        self.assertLess(abs(a.final.mean() - float(model.mean(1.0, 0.4))), 0.03)
        self.assertLess(abs(a.final.var() - model.variance(1.0)), 0.035)

    def test_reference_refinement(self):
        a = backward_reference([0.25, 0.5], 1.0, dx=0.025, nt=256)
        b = backward_reference([0.25, 0.5], 1.0, dx=0.0125, nt=512)
        self.assertLess(abs(a["cos"] - b["cos"]), 5e-4)
        self.assertLess(abs(a["energy"] - b["energy"]), 1e-3)

    def test_langevin_model(self):
        model = Langevin()
        x = np.array([[0.0, 0.0], [1.0, 2.0]])
        np.testing.assert_allclose(model.drift(x)[0], [0.0, 0.0])
        self.assertEqual(model.diffusion_matrix(x).shape, (2, 2, 1))
        self.assertAlmostEqual(model.g(0.0), 0.8)
        self.assertAlmostEqual(model.delta(0.0), 0.32)
        self.assertTrue(np.all(model.invariant_density(x) > 0))

    def test_mlmc_same_terminal_law_for_brownian(self):
        rows, est = compare(
            Brownian(),
            [Scheme.euler(0.25), Scheme.euler(0.125)],
            [0.0],
            1.0,
            epsilon=0.3,
            pilot=64,
            seed=10,
        )
        self.assertLess(rows[1]["variance"], 1e-25)
        self.assertEqual(rows[1]["n"], 2)
        self.assertTrue(all(r["total_work"] > 0 for r in est))

    def test_double_well_dissipativity(self):
        x = np.random.default_rng(0).normal(size=(100, 3)) * 3
        f = DoubleWell(3).drift(x)
        self.assertTrue(np.all(np.sum(x * f, axis=-1) <= 3 - np.sum(x * x, axis=-1) + 1e-10))


if __name__ == "__main__":
    unittest.main()
