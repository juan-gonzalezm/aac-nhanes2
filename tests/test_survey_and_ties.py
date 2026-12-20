"""Unit tests for Cox regression, tie-aware C-index, tie-averaged screening, and geometry."""

import unittest

import numpy as np

from aac.geometry import anterior_band_bounds, vertebral_band_bounds
from aac.prognosis.fusion import fit_cox_ridge, fit_logit_ridge
from aac.survey import c_index, cox_fit, logistic_l2_fit, tie_averaged_hits


class TestSurveyAndGeometry(unittest.TestCase):
    def test_c_index_credits_exact_ties_with_half_point(self):
        # Event at t=10 ties with t=20 (0.5) and beats t=30 (1.0) -> 0.75
        ci = c_index(np.array([2.0, 2.0, 1.0]), np.array([1, 0, 0]), np.array([10.0, 20.0, 30.0]))
        self.assertAlmostEqual(ci, 0.75)

        # Weighted invariance under exact doubling of all observations
        w2 = np.array([2.0, 2.0, 2.0])
        self.assertAlmostEqual(
            c_index(np.array([2.0, 2.0, 1.0]), np.array([1, 0, 0]), np.array([10.0, 20.0, 30.0]), weights=w2),
            0.75,
        )

    def test_tie_averaged_hits_with_duplicated_weights(self):
        # Two patients with score 2.0 (one event, one non-event), each with weight 2 (e.g., doubled PSU).
        # Budget of 2 alerts out of 4 weighted slots must yield exact expectation 1.0 regardless of row order.
        s = np.array([2.0, 2.0, 1.0])
        y1 = np.array([1.0, 0.0, 0.0])
        y2 = np.array([0.0, 1.0, 0.0])
        w = np.array([2.0, 2.0, 2.0])
        h1 = float(tie_averaged_hits(s, y1, 2.0, weights=w))
        h2 = float(tie_averaged_hits(s, y2, 2.0, weights=w))
        self.assertAlmostEqual(h1, 1.0)
        self.assertAlmostEqual(h2, 1.0)

    def test_cox_and_logistic_converge_on_synthetic_data(self):
        rng = np.random.default_rng(7)
        X = rng.normal(size=(200, 3))
        t = rng.exponential(scale=np.exp(-(0.6 * X[:, 0] - 0.3 * X[:, 1])))
        ev = (t < np.median(t)).astype(float)
        b, V, score, _, _ = cox_fit(X, t, ev)
        self.assertTrue(np.isfinite(b).all() and b[0] > 0)
        self.assertEqual(score.shape, X.shape)

        X1 = np.column_stack([np.ones(len(X)), X])
        beta = logistic_l2_fit(X1, ev, lam=2.0)
        self.assertTrue(np.isfinite(beta).all() and beta[1] > 0)

    def test_anterior_and_vertebral_bands_geometry(self):
        q = np.array(
            [
                [[0.45, 0.15], [0.60, 0.15], [0.44, 0.30], [0.59, 0.30]],
                [[0.43, 0.33], [0.58, 0.33], [0.42, 0.48], [0.57, 0.48]],
                [[0.42, 0.51], [0.57, 0.51], [0.43, 0.66], [0.58, 0.66]],
                [[0.44, 0.69], [0.59, 0.69], [0.45, 0.84], [0.60, 0.84]],
            ]
        )
        y0, y1, a_edges = anterior_band_bounds(q)
        _, _, v_edges = vertebral_band_bounds(q)
        ys = np.linspace(y0, y1, 10)
        al, ar = a_edges(ys)
        vl, vr = v_edges(ys)
        self.assertTrue(np.all(al < vl) and np.all(ar < vr))

    def test_lbfgs_cox_and_logit_ridge_match_newton(self):
        rng = np.random.default_rng(19)
        X = rng.normal(size=(180, 10))
        days = rng.integers(10, 400, size=180).astype(float)
        ev = rng.binomial(1, 0.35, size=180).astype(float)
        w = rng.choice([1.0, 2.0], size=180)
        b_newton, *_ = cox_fit(X, days, ev, weights=w, l2=5.0)
        b_lbfgs = fit_cox_ridge(X, days, ev, weights=w, pen_vec=np.full(10, 5.0))
        self.assertLess(float(np.max(np.abs(b_newton - b_lbfgs))), 1e-5)

        X1 = np.column_stack([np.ones(180), X])
        l_newton = logistic_l2_fit(X1, ev, weights=w, lam=2.0)
        l_lbfgs = fit_logit_ridge(X1, ev, weights=w, pen_vec=np.r_[0.0, np.full(10, 2.0)])
        self.assertLess(float(np.max(np.abs(l_newton - l_lbfgs))), 1e-5)


if __name__ == "__main__":
    unittest.main()
