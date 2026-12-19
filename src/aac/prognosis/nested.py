"""Nested PSU-grouped cross-fitting with exact weighted unique-participant PRESS."""

import os

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

from ..survey import cox_fit
from .data import cohort_indices, load_study

DEVICE = os.environ.get("AAC_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")

AGE_ALPHAS = (300.0, 800.0, 2000.0)
MORT_ALPHAS = (1500.0, 4000.0, 10000.0)


def outer_psu_folds(cohort_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Build 5 outer PSU folds on `cohort_name` and extend fold IDs to all 5,814 participants.

    PSUs absent from `cohort_name` receive fold ID -1 and stay eligible for Stage-1 training only.
    """
    st = load_study()
    ix = cohort_indices(cohort_name)
    folds = np.full(st.N, -1, dtype=int)
    for j, (_, te) in enumerate(GroupKFold(5).split(ix, groups=st.psu[ix])):
        folds[np.isin(st.psu, np.unique(st.psu[ix[te]]))] = j
    assert np.all(folds[ix] >= 0)
    return ix, folds


def weighted_martingale_targets(idx_unique: np.ndarray, w_unique: np.ndarray) -> np.ndarray:
    """Compute [age, all-cause martingale residual, circulatory martingale residual] on allowed rows only."""
    st = load_study()
    C = st.C_basic[idx_unique]
    ts = st.days[idx_unique]
    Y = st.Y_mort[idx_unique]
    res = []
    for col in range(2):
        y = Y[:, col]
        b, _, _, days, jump = cox_fit(C, ts, y, weights=w_unique)
        cum_h = np.interp(ts, days, jump.cumsum())
        res.append(y - np.exp(np.clip(C @ b, -20.0, 20.0)) * cum_h)
    return np.column_stack([st.age[idx_unique], res[0], res[1]])


def weighted_ridge_press(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    w_tr: np.ndarray | None = None,
    alpha_groups: tuple[tuple[float, ...], ...] = (AGE_ALPHAS, MORT_ALPHAS, MORT_ALPHAS),
    device: str | None = None,
    dtype=torch.float64,
) -> tuple[np.ndarray, list[float]]:
    """Solve weighted Ridge on unique rows and select penalty via exact leave-participant-out PRESS.

    For unique participant i with weight w_i > 0 and total weight N_w = sum_i w_i,
    removing participant i completely (all w_i copies) from the weighted normal equations
    with unpenalized intercept yields exact LOO residual:
        e_i^{(-i)} = r_i / (1 - h_i),   h_i = w_i / N_w + w_i * a_i^T (A^T W A + lam I)^{-1} a_i.
    This eliminates twin-row leakage under PSU resampling (BRR, bootstrap, jackknife).
    """
    dev = DEVICE if device is None else device
    X_tr = np.asarray(X_tr)
    y_tr = np.asarray(y_tr, dtype=np.float64)
    if y_tr.ndim == 1:
        y_tr = y_tr[:, None]
    X_te = np.asarray(X_te)
    if w_tr is None:
        w = np.ones(len(X_tr), dtype=np.float64)
    else:
        w = np.asarray(w_tr, dtype=np.float64)
    keep = w > 0
    X_tr = X_tr[keep]
    y_tr = y_tr[keep]
    w = w[keep]

    m, p = X_tr.shape
    K = y_tr.shape[1]
    assert len(alpha_groups) == K

    x_t = torch.as_tensor(X_tr, device=dev, dtype=dtype)
    e_t = torch.as_tensor(X_te, device=dev, dtype=dtype)
    y_t = torch.as_tensor(y_tr, device=dev, dtype=dtype)
    w_t = torch.as_tensor(w, device=dev, dtype=dtype)
    N_w = w_t.sum()
    sw = torch.sqrt(w_t)

    # Weighted standardization of features and centering of targets
    xm = (w_t[:, None] * x_t).sum(0) / N_w
    xc = x_t - xm
    sd = torch.sqrt((w_t[:, None] * (xc * xc)).sum(0) / N_w).clamp_min(1e-8)
    a = xc / sd
    e = (e_t - xm) / sd

    ym = (w_t[:, None] * y_t).sum(0) / N_w
    t = y_t - ym

    aw = a * sw[:, None]
    tw = t * sw[:, None]

    # Collect unique penalties scaled by dimensionality (p / 768)
    scale = p / 768.0
    unique_alphas = sorted({float(al) for grp in alpha_groups for al in grp})
    alpha_to_idx = {al: i for i, al in enumerate(unique_alphas)}

    gram = aw.T @ aw if m >= p else aw @ aw.T
    eye_m = torch.eye(m, device=dev, dtype=dtype) if m < p else None

    losses = []
    preds = []
    for al in unique_alphas:
        lam = al * scale
        G = gram.clone()
        G.diagonal().add_(lam)
        chol = torch.linalg.cholesky(G)
        if m >= p:
            H = torch.linalg.solve_triangular(chol, aw.T, upper=False)
            h_slope = H.square().sum(0)
            beta = torch.cholesky_solve(aw.T @ tw, chol)
            res = t - a @ beta
        else:
            H = torch.linalg.solve_triangular(chol, eye_m, upper=False)
            h_slope = 1.0 - lam * H.square().sum(0)
            u_sol = torch.cholesky_solve(tw, chol)
            beta = aw.T @ u_sol
            res = (lam * u_sol) / sw[:, None]

        h_total = (w_t / N_w) + h_slope
        denom = (1.0 - h_total).clamp_min(1e-6)[:, None]
        loo_err = res / denom
        w_press = (w_t[:, None] * (loo_err * loo_err)).sum(0) / N_w
        losses.append(w_press)
        preds.append(e @ beta + ym)

    loss_mat = torch.stack(losses).detach().cpu().numpy()  # (n_alphas, K)
    pred_arr = torch.stack(preds).detach().cpu().numpy()  # (n_alphas, n_te, K)

    out = np.empty((len(X_te), K), dtype=np.float64)
    chosen = []
    for col, grp in enumerate(alpha_groups):
        cand_idx = [alpha_to_idx[float(al)] for al in grp]
        best_local = int(np.argmin(loss_mat[cand_idx, col]))
        best_idx = cand_idx[best_local]
        out[:, col] = pred_arr[best_idx, :, col]
        chosen.append(unique_alphas[best_idx])
    return out, chosen


def fit_nested_stage1(
    cohort_name: str,
    weights: np.ndarray,
    X_emb: np.ndarray | None = None,
    restrict_to_cohort: bool = False,
    custom_folds: np.ndarray | None = None,
    dtype=torch.float32,
) -> np.ndarray:
    """Generate strict outer-fold Stage-1 features H of shape (5, len(ix), 3).

    H[j] contains Stage-1 predictions [age_gap, mart_allcause, mart_circulatory] for
    outer fold j: test rows (f == j) are fitted on (f != j), and training rows in
    inner fold h != j are fitted on (f != j) & (f != h). Symmetry yields 5 + C(5,2) = 15 fits.
    """
    st = load_study()
    X = st.emb_three_view if X_emb is None else X_emb
    ix, folds = outer_psu_folds(cohort_name)
    if custom_folds is not None:
        folds = custom_folds
    take = np.ones(st.N, dtype=bool) if not restrict_to_cohort else np.isin(st.all_idx, ix)
    w_all = np.asarray(weights, dtype=np.float64)

    H = np.zeros((5, len(ix), 3), dtype=np.float32)
    for j in range(5):
        for h in range(j, 5):
            train_mask = (folds != j) & (folds != h) & take & (w_all > 0)
            tr_idx = st.all_idx[train_mask]
            sub_mask = (folds[ix] == j) | (folds[ix] == h)
            te_idx = ix[sub_mask]
            if np.intersect1d(st.psu[tr_idx], st.psu[te_idx]).size:
                raise ValueError("A primary sampling unit crossed the holdout boundary")

            y_tr = weighted_martingale_targets(tr_idx, w_all[tr_idx])
            pred, _ = weighted_ridge_press(
                X[tr_idx],
                y_tr,
                X[te_idx],
                w_tr=w_all[tr_idx],
                dtype=dtype,
            )
            pred[:, 0] -= st.age[te_idx]

            if j == h:
                H[j, sub_mask] = pred
            else:
                H[j, folds[ix] == h] = pred[folds[te_idx] == h]
                H[h, folds[ix] == j] = pred[folds[te_idx] == j]

    assert np.isfinite(H).all() and (H != 0).any(axis=2).all()
    return H
