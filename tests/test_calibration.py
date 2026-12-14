"""Offline numerical checks for the population identities and calibration API."""

import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import ndtr, roots_hermitenorm

from calibration import fit_target, forecast, logistic, matched_loss
from calibration.folds import Sample
from calibration.losses import inverse
from calibration.transfer import joint_probability, logistic_transfer
from experiments.calibration.design import REPETITIONS, split


class Transfer(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(17)
        self.x = rng.normal(size=(160, 24))
        self.y = rng.choice([-1, 1], 160)
        self.x[:, 0] += 0.5 * self.y

    def test_gaussian_matching_and_pair_identity(self):
        z, w = roots_hermitenorm(80)
        w /= np.sqrt(2 * np.pi)
        b = 1.6
        s = np.linspace(-5, 5, 21)
        for d in (0.0, 0.45, 1.7):
            u = s[:, None] + np.sqrt(d) * z
            expected = ndtr(-s / np.sqrt(b * b + d))
            np.testing.assert_allclose(ndtr(-u / b) @ w, expected, atol=1e-12)
            np.testing.assert_allclose(
                joint_probability(-u / b, b, d) @ w, expected**2, atol=1e-11
            )
        np.testing.assert_allclose(
            joint_probability(s, b, b * b), np.maximum(0, 2 * ndtr(s) - 1)
        )
        with self.assertRaises(ValueError):
            joint_probability(s, b, b * b + 0.01)

    def test_matching_constructs_a_convex_loss(self):
        b, k = 1.6, 2.5
        u = np.linspace(-6, 6, 41)
        p = ndtr(-u / b)
        score = u + k * p
        actual, grad, curvature = inverse(score, b, k)
        np.testing.assert_allclose(u, actual, atol=1e-10)
        np.testing.assert_allclose(p, grad, atol=1e-10)
        self.assertTrue((curvature >= 0).all())
        self.assertEqual(matched_loss(0.0, b, k), 0)
        eps = 1e-5
        delta = matched_loss(score + eps, b, k) - matched_loss(score - eps, b, k)
        np.testing.assert_allclose(delta / (2 * eps), -p, atol=1e-9)

    def test_no_extrapolation_equals_primal_cv(self):
        risk = []
        square = []
        for ids in np.array_split(np.arange(160), 5):
            mask = np.ones(160, dtype=bool)
            mask[ids] = False
            x, y = self.x[mask], self.y[mask]
            w = fit_target(x, y, 0.1)
            risk.extend(logistic(self.y[ids] * (self.x[ids] @ w)))
            ridge = np.linalg.solve(
                x.T @ x + len(x) * 0.1 / 2 * np.eye(x.shape[1]), x.T @ y
            )
            square.extend((self.y[ids] - self.x[ids] @ ridge) ** 2)
        for method, expected in [("fixed", risk), ("square", square)]:
            row = forecast(self.x, self.y, [128], 0.1, method=method).iloc[0]
            self.assertAlmostEqual(row.forecast, np.mean(expected), places=8)

    def test_trace_equations_against_feature_space(self):
        x = self.x * self.y[:, None]
        sample = Sample(x)
        r = 0.32
        values = []
        for ids in np.array_split(np.arange(160), 5):
            f, v = np.delete(x, ids, axis=0), x[ids]
            K = np.linalg.solve(f.T @ f + len(f) * r * np.eye(f.shape[1]), f.T)
            values.append(
                [1 - np.trace(f @ K) / len(f), np.linalg.norm(v @ K) ** 2 / len(v)]
            )
        h, q = np.mean(values, axis=0)
        nu = 0.1 * h / r
        np.testing.assert_allclose(
            sample.scalars(r, 0.1), [(1 - h) / nu, nu, q], atol=1e-12
        )

    def test_forecast_uses_only_calibration_and_scalars(self):
        signs = np.where(np.arange(160) % 2, 1, -1)
        with (
            patch("calibration.fit.fit_target", side_effect=AssertionError),
            patch("calibration.fit_target", side_effect=AssertionError),
        ):
            for method in ("fixed", "matched"):
                params = [128, 256, 1024]
                a = forecast(self.x, self.y, params, 0.1, method=method)
                b = forecast(
                    self.x * signs[:, None], self.y * signs, params, 0.1, method=method
                )
                self.assertTrue(a.status.eq("ok").all())
                np.testing.assert_allclose(a.forecast, b.forecast)
                self.assertEqual(a.d.iloc[0], 0)
                rows = a[a.n > 128]
                np.testing.assert_allclose(rows.kn, rows.km * 128 / rows.n)
                self.assertTrue(((rows.d > 0) & (rows.d <= rows.alpha_m2)).all())
                if method == "matched":
                    np.testing.assert_allclose(a.bn**2, a.b**2 + a.d)
                    self.assertEqual(a.raw.nunique(), 1)
                    self.assertLess(a.residual.max(), 1e-10)
                else:
                    np.testing.assert_allclose(rows["shift"], (rows.km - rows.kn) / 2)

    def test_logistic_correction(self):
        u = np.linspace(-3.0, 3.0, 121)
        self.assertEqual(logistic_transfer(u, 0), logistic(u).mean())
        self.assertAlmostEqual(logistic_transfer(u, 1e-8), logistic(u).mean(), places=8)
        self.assertLess(logistic_transfer(u, 0.5), logistic(u).mean())

    def test_invalid_or_infeasible_inputs(self):
        for x, y in [(self.x[:19], self.y[:19]), (self.x, (self.y + 1) / 2)]:
            with self.assertRaises(ValueError):
                forecast(x, y, [1024])
        with self.assertRaises(ValueError):
            forecast(self.x, self.y, [127])
        a = forecast(self.x, self.y, [1024], method="matched", width=0.001)
        self.assertNotEqual(a.status.iloc[0], "ok")
        self.assertTrue(a.forecast.isna().all())

    def test_disjoint_partitions(self):
        for rep in REPETITIONS:
            indices = split(rep)
            self.assertEqual(list(map(len, indices)), [640, 12288, 32736])
            self.assertEqual(len(np.unique(np.concatenate(indices))), 45664)


if __name__ == "__main__":
    unittest.main()
