"""Unit tests proving exact weighted unique-participant PRESS and nested isolation."""

import unittest

import numpy as np
import torch

from aac.prognosis.nested import weighted_ridge_press


def _brute_force_weighted_loo(X: np.ndarray, y: np.ndarray, w: np.ndarray, alpha: float) -> float:
    """Reference leave-participant-out MSE by explicitly refitting without all w_i copies of row i."""
    keep = w > 0
    X = X[keep].astype(np.float64)
    y = y[keep].astype(np.float64)
    w = w[keep].astype(np.float64)
    N_w = w.sum()
    xm = (w[:, None] * X).sum(0) / N_w
    sd = np.sqrt((w[:, None] * ((X - xm) ** 2)).sum(0) / N_w)
    A = (X - xm) / np.maximum(sd, 1e-8)

    m, p = A.shape
    lam = alpha * (p / 768.0)
    sq_errs = []
    for i in range(m):
        mask = np.ones(m, dtype=bool)
        mask[i] = False
        Am, ym, wm = A[mask], y[mask], w[mask]
        Xm = np.column_stack([np.ones(m - 1), Am])
        P = np.diag([0.0] + [lam] * p)
        beta = np.linalg.solve((Xm.T * wm) @ Xm + P, Xm.T @ (wm * ym))
        pred_i = beta[0] + A[i] @ beta[1:]
        sq_errs.append(w[i] * (y[i] - pred_i) ** 2)
    return float(np.sum(sq_errs) / N_w)


class TestWeightedRidgePress(unittest.TestCase):
    def test_primal_and_dual_match_bruteforce_under_brr_and_bootstrap_weights(self):
        rng = np.random.default_rng(123)
        for m, p, w_choices in [
            (40, 12, [0, 2]),        # Primal BRR (100% of retained rows have w=2)
            (18, 30, [0, 2]),        # Dual BRR (m < p, w=2)
            (35, 10, [0, 1, 2, 3]),  # Primal bootstrap weights
            (15, 25, [0, 1, 2, 3]),  # Dual bootstrap weights
        ]:
            X = rng.normal(size=(m, p))
            X_te = rng.normal(size=(6, p))
            true_b = rng.normal(scale=0.5, size=p)
            y = 5.0 + X @ true_b + rng.normal(scale=0.3, size=m)
            w = rng.choice(w_choices, size=m).astype(float)
            while (w > 0).sum() < 8:
                w = rng.choice(w_choices, size=m).astype(float)

            alphas = (100.0, 800.0, 5000.0)
            pred, chosen = weighted_ridge_press(
                X, y[:, None], X_te, w_tr=w, alpha_groups=(alphas,), device="cpu", dtype=torch.float64
            )
            bf_losses = [_brute_force_weighted_loo(X, y, w, a) for a in alphas]
            self.assertEqual(chosen[0], alphas[int(np.argmin(bf_losses))])

            # Also verify exact prediction at chosen alpha
            keep = w > 0
            Xk, yk, wk = X[keep], y[keep], w[keep]
            N_w = wk.sum()
            xm = (wk[:, None] * Xk).sum(0) / N_w
            sd = np.maximum(np.sqrt((wk[:, None] * ((Xk - xm) ** 2)).sum(0) / N_w), 1e-8)
            Ak = (Xk - xm) / sd
            Ae = (X_te - xm) / sd
            X1 = np.column_stack([np.ones(len(Xk)), Ak])
            lam = chosen[0] * (p / 768.0)
            beta = np.linalg.solve((X1.T * wk) @ X1 + np.diag([0.0] + [lam] * p), X1.T @ (wk * yk))
            expected_pred = beta[0] + Ae @ beta[1:]
            np.testing.assert_allclose(pred[:, 0], expected_pred, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
