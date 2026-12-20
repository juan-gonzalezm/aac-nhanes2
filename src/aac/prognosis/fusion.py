"""Direct multimodal fusion (0 vs 1 vs 3 vs 768 visual dims) via differentiated Cox-Ridge and Logistic-Ridge."""

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import t as student_t
from sklearn.metrics import roc_auc_score

from ..survey import c_index, cox_fit, logistic_l2_fit, tie_averaged_hits
from .data import CLINICAL_50_64_COLS, CLINICAL_ALL_COLS, load_study
from .nested import fit_nested_stage1, outer_psu_folds

LAMBDAS = (100000.0, 30000.0, 10000.0, 3000.0, 1000.0, 300.0)
FUSION_MODELS = ("baseline_0d", "age_gap_1d", "projected_3d", "direct_768d")
FUSION_DIMS = {"baseline_0d": 0, "age_gap_1d": 1, "projected_3d": 3, "direct_768d": 768}


def _wstd(v: np.ndarray, tr: np.ndarray, w: np.ndarray) -> np.ndarray:
    wt = w[tr]
    mu = (wt[:, None] * v[tr]).sum(0) / wt.sum()
    sd = np.sqrt((wt[:, None] * ((v[tr] - mu) ** 2)).sum(0) / wt.sum())
    return (v - mu) / np.maximum(sd, 1e-8)


def _prep_breslow(days: np.ndarray, events: np.ndarray, weights: np.ndarray, normalize: bool = True):
    w_use = weights / weights.mean() if normalize else weights
    order = np.argsort(-days, kind="mergesort")
    t_s = days[order]
    y_s = events[order]
    w_s = w_use[order]
    change = np.empty(len(t_s), dtype=bool)
    change[:-1] = t_s[:-1] != t_s[1:]
    change[-1] = True
    unique_idx = np.flatnonzero(change)
    inv_idx = np.repeat(np.arange(len(unique_idx)), np.diff(np.r_[-1, unique_idx]))
    d_t = np.bincount(inv_idx, weights=w_s * y_s, minlength=len(unique_idx))
    return order, t_s, y_s, w_s, unique_idx, inv_idx, d_t


def _breslow_negloglik_and_grad(
    beta: np.ndarray,
    X: np.ndarray,
    order: np.ndarray,
    t_sorted: np.ndarray,
    y_sorted: np.ndarray,
    w_sorted: np.ndarray,
    unique_idx: np.ndarray,
    inv_idx: np.ndarray,
    d_t: np.ndarray,
    pen_vec: np.ndarray,
):
    eta = X @ beta
    eta_s = eta[order]
    m = float(eta_s.max())
    e_s = w_sorted * np.exp(eta_s - m)
    S_t = np.cumsum(e_s)[unique_idx]
    wy = w_sorted * y_sorted
    nll = float(-np.dot(wy, eta_s - m) + np.dot(d_t, np.log(np.maximum(S_t, 1e-300))))
    nll += 0.5 * float(np.dot(pen_vec, beta * beta))
    ratio_t = d_t / np.maximum(S_t, 1e-300)
    cum_suffix = np.cumsum(ratio_t[::-1])[::-1]
    g_eta_s = -wy + e_s * cum_suffix[inv_idx]
    g_eta = np.empty_like(g_eta_s)
    g_eta[order] = g_eta_s
    grad = X.T @ g_eta + pen_vec * beta
    return nll, grad


def _breslow_loglik_only(eta: np.ndarray, prep) -> float:
    order, _, y_s, w_s, unique_idx, _, d_t = prep
    eta_s = eta[order]
    m = float(eta_s.max())
    e_s = w_s * np.exp(eta_s - m)
    S_t = np.cumsum(e_s)[unique_idx]
    return float(np.dot(w_s * y_s, eta_s - m) - np.dot(d_t, np.log(np.maximum(S_t, 1e-300))))


def fit_cox_ridge(
    X: np.ndarray,
    days: np.ndarray,
    events: np.ndarray,
    weights: np.ndarray,
    pen_vec: np.ndarray,
    beta0: np.ndarray | None = None,
) -> np.ndarray:
    """Fit Breslow Cox model with coordinate-specific L2 penalties in O(n*p) per L-BFGS iteration."""
    prep = _prep_breslow(days, events, weights)
    if beta0 is None:
        beta0 = np.zeros(X.shape[1], dtype=float)
    res = minimize(
        _breslow_negloglik_and_grad,
        beta0,
        args=(X, *prep, pen_vec),
        jac=True,
        method="L-BFGS-B",
        options={"gtol": 1e-6, "ftol": 1e-11, "maxiter": 200},
    )
    return res.x


def fit_logit_ridge(
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    pen_vec: np.ndarray,
    beta0: np.ndarray | None = None,
) -> np.ndarray:
    """Fit weighted logistic regression with coordinate-specific L2 penalties."""
    if beta0 is None:
        beta0 = np.zeros(X.shape[1], dtype=float)

    def fn(b):
        eta = X @ b
        p = expit(eta)
        loss = float(np.dot(weights, np.logaddexp(0.0, eta) - y * eta) + 0.5 * np.dot(pen_vec, b * b))
        grad = X.T @ (weights * (p - y)) + pen_vec * b
        return loss, grad

    res = minimize(fn, beta0, jac=True, method="L-BFGS-B", options={"gtol": 1e-6, "ftol": 1e-11, "maxiter": 200})
    return res.x


_G: dict = {}


def _fusion_worker(omit_psu: int) -> tuple[int, np.ndarray]:
    psu_sub = _G["psu_sub"]
    fsub_c = _G["fsub_c"]
    B_c = _G["B_c"]
    X_full_c = _G["X_full_c"]
    days_c = _G["days_c"]
    ev_c = _G["ev_c"]
    H_full = _G["H_full_map"][omit_psu]
    p_clin, p_emb = B_c.shape[1], X_full_c.shape[1]

    w_sub = np.ones(len(B_c), dtype=float)
    if omit_psu:
        partner = omit_psu + (1 if omit_psu % 10 == 1 else -1)
        w_sub[psu_sub == omit_psu] = 0.0
        w_sub[psu_sub == partner] = 2.0

    res = np.zeros((3, 4), dtype=float)
    for e_i in range(3):
        y = ev_c[:, e_i]
        lps = np.zeros((len(B_c), 4), dtype=float)
        for fj in range(5):
            tr = (fsub_c != fj) & (w_sub > 0)
            te = np.flatnonzero(fsub_c == fj)
            wt = w_sub[tr]

            mats = [
                B_c,
                np.column_stack([B_c, H_full[fj, :, :1]]),
                np.column_stack([B_c, H_full[fj, :, :3]]),
            ]
            for m_i, mat in enumerate(mats):
                Xs = _wstd(mat, tr, w_sub)
                b, *_ = cox_fit(Xs[tr], days_c[tr], y[tr], weights=wt)
                lps[te, m_i] = Xs[te] @ b

            # Differentiated Cox-Ridge: clinical unpenalized (1e-6), 768 visual dims L2-penalized via inner PSU CV
            X_comb = np.column_stack([_wstd(B_c, tr, w_sub), _wstd(X_full_c, tr, w_sub)])
            tr_idx = np.flatnonzero(tr)
            w_cv = w_sub / w_sub[tr_idx].mean()
            prep_all_tr = _prep_breslow(days_c[tr_idx], y[tr_idx], w_cv[tr_idx], normalize=False)
            cv_scores = np.zeros(len(LAMBDAS), dtype=float)
            for k_in in [k for k in range(5) if k != fj]:
                in_tr_idx = np.flatnonzero(tr & (fsub_c != k_in))
                prep_in = _prep_breslow(days_c[in_tr_idx], y[in_tr_idx], w_cv[in_tr_idx], normalize=False)
                b_warm = None
                for li, lam in enumerate(LAMBDAS):
                    pen = np.r_[np.full(p_clin, 1e-6), np.full(p_emb, lam)]
                    b_in = fit_cox_ridge(X_comb[in_tr_idx], days_c[in_tr_idx], y[in_tr_idx], w_cv[in_tr_idx], pen, beta0=b_warm)
                    b_warm = b_in
                    ll_full = _breslow_loglik_only(X_comb[tr_idx] @ b_in, prep_all_tr)
                    ll_in = _breslow_loglik_only(X_comb[in_tr_idx] @ b_in, prep_in)
                    cv_scores[li] += ll_full - ll_in

            best_lam = LAMBDAS[int(np.argmax(cv_scores))]
            pen_best = np.r_[np.full(p_clin, 1e-6), np.full(p_emb, best_lam)]
            b_final = fit_cox_ridge(X_comb[tr_idx], days_c[tr_idx], y[tr_idx], w_sub[tr_idx], pen_best)
            lps[te, 3] = X_comb[te] @ b_final

        for m_i in range(4):
            res[e_i, m_i] = c_index(lps[:, m_i], y, days_c, weights=w_sub)
    return omit_psu, res


def run_multimodal_fusion(prog_dir: Path) -> None:
    """Compare 0, 1, 3, and 768 visual dimensions on clinical_all (64-PSU jackknife) and clinical_50_64."""
    prog_dir.mkdir(parents=True, exist_ok=True)
    st = load_study()
    w1 = np.ones(st.N, dtype=float)

    ix_c, folds_c = outer_psu_folds("clinical_all")
    fsub_c = folds_c[ix_c]
    df_c = st.df.iloc[ix_c].reset_index(drop=True)
    B_c = df_c[CLINICAL_ALL_COLS].to_numpy(float)
    days_c = df_c["days"].to_numpy(float)
    ev_c = np.column_stack([df_c[col].to_numpy(float) for col in ("death", "cv", "ascvd")])

    tasks = [0] + [int(p) for p in st.psus]
    H_full_map = {}
    for pid in tasks:
        w = np.ones(st.N, dtype=float)
        if pid:
            partner = pid + (1 if pid % 10 == 1 else -1)
            w[st.psu == pid] = 0.0
            w[st.psu == partner] = 2.0
        H_full_map[pid] = fit_nested_stage1("clinical_all", w, X_emb=st.emb_views["full_xray"]).astype(np.float64)

    _G.update(
        psu_sub=st.psu[ix_c].copy(),
        fsub_c=fsub_c.copy(),
        B_c=B_c.copy(),
        X_full_c=st.emb_views["full_xray"][ix_c].astype(np.float64).copy(),
        days_c=days_c.copy(),
        ev_c=ev_c.copy(),
        H_full_map=H_full_map,
    )
    results_map = {}
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        for pid, arr in ex.map(_fusion_worker, tasks):
            results_map[pid] = arr

    jk_fus = np.stack([results_map[pid] for pid in tasks])
    crit = float(student_t.ppf(0.975, 32))
    pairs = (
        ("age_gap_1d", "baseline_0d"),
        ("projected_3d", "baseline_0d"),
        ("direct_768d", "baseline_0d"),
        ("direct_768d", "age_gap_1d"),
        ("direct_768d", "projected_3d"),
        ("projected_3d", "age_gap_1d"),
    )
    rows = []
    for e_i, ep_name in enumerate(("all_cause", "circulatory", "vascular")):
        for cand, ref in pairs:
            ci, ri = FUSION_MODELS.index(cand), FUSION_MODELS.index(ref)
            dlt = jk_fus[:, e_i, ci] - jk_fus[:, e_i, ri]
            se = float(np.sqrt(((dlt[1:] - dlt[0]) ** 2).sum() / 2.0))
            rows.append(
                {
                    "endpoint": ep_name,
                    "model": cand,
                    "visual_dims": FUSION_DIMS[cand],
                    "reference": ref,
                    "ref_c_index": float(jk_fus[0, e_i, ri]),
                    "model_c_index": float(jk_fus[0, e_i, ci]),
                    "delta": float(dlt[0]),
                    "lo": float(dlt[0] - crit * se),
                    "hi": float(dlt[0] + crit * se),
                }
            )
    pd.DataFrame(rows).to_csv(prog_dir / "multimodal_fusion.csv", index=False)

    # Screening comparison on clinical_50_64 (n = 1,911)
    ix50, folds50 = outer_psu_folds("clinical_50_64")
    fsub50 = folds50[ix50]
    sub50 = st.df.iloc[ix50]
    Xb50 = sub50[CLINICAL_50_64_COLS].to_numpy(float)
    Xemb50 = st.emb_views["full_xray"][ix50].astype(float)
    Hf50 = fit_nested_stage1("clinical_50_64", w1, X_emb=st.emb_views["full_xray"])
    fc50 = np.bincount(fsub50, minlength=5)
    raw_q = 0.10 * fc50
    qf50 = np.floor(raw_q).astype(int)
    need = int(round(0.10 * len(ix50)) - qf50.sum())
    if need > 0:
        qf50[np.lexsort((np.arange(5), -(raw_q - qf50)))[:need]] += 1

    sc_rows = []
    for ep_name, ep_col in (("all_cause_10y", "dead10"), ("circulatory_10y", "cv10"), ("vascular_10y", "ascvd10")):
        y = sub50[ep_col].to_numpy(float)
        scores_map = {m: np.zeros(len(ix50)) for m in FUSION_MODELS}
        for fj in range(5):
            tr, te = fsub50 != fj, np.flatnonzero(fsub50 == fj)
            xb = (Xb50 - Xb50[tr].mean(0)) / np.maximum(Xb50[tr].std(0), 1e-8)
            bm = np.column_stack([np.ones(len(ix50)), xb])

            for mn, ex in (("baseline_0d", None), ("age_gap_1d", Hf50[fj, :, :1]), ("projected_3d", Hf50[fj, :, :3])):
                Xm = bm if ex is None else np.column_stack([bm, (ex - ex[tr].mean(0)) / np.maximum(ex[tr].std(0), 1e-8)])
                scores_map[mn][te] = Xm[te] @ logistic_l2_fit(Xm[tr], y[tr], lam=2.0)

            xe = (Xemb50 - Xemb50[tr].mean(0)) / np.maximum(Xemb50[tr].std(0), 1e-8)
            Xcomb = np.column_stack([bm, xe])
            p_b, p_e = bm.shape[1], xe.shape[1]
            w_ones = np.ones(len(ix50))
            cv_ll = np.zeros(len(LAMBDAS))
            for k_in in [k for k in range(5) if k != fj]:
                in_tr = tr & (fsub50 != k_in)
                in_val = tr & (fsub50 == k_in)
                b_warm = None
                for li, lam in enumerate(LAMBDAS):
                    pen = np.r_[0.0, np.full(p_b - 1, 2.0), np.full(p_e, lam)]
                    b_in = fit_logit_ridge(Xcomb[in_tr], y[in_tr], w_ones[in_tr], pen, beta0=b_warm)
                    b_warm = b_in
                    eta_v = Xcomb[in_val] @ b_in
                    cv_ll[li] += float(np.sum(np.logaddexp(0.0, eta_v) - y[in_val] * eta_v))
            best_lam = LAMBDAS[int(np.argmin(cv_ll))]
            pen_best = np.r_[0.0, np.full(p_b - 1, 2.0), np.full(p_e, best_lam)]
            scores_map["direct_768d"][te] = Xcomb[te] @ fit_logit_ridge(Xcomb[tr], y[tr], w_ones[tr], pen_best)

        for mn in FUSION_MODELS:
            sc_v = scores_map[mn]
            hits = sum(float(tie_averaged_hits(sc_v[fsub50 == fj], y[fsub50 == fj], float(qf50[fj]))) for fj in range(5))
            sc_rows.append(
                {
                    "cohort": "clinical_50_64",
                    "endpoint": ep_name,
                    "model": mn,
                    "visual_dims": FUSION_DIMS[mn],
                    "n": len(ix50),
                    "cases": int(y.sum()),
                    "alerts": int(qf50.sum()),
                    "auc": float(roc_auc_score(y, sc_v)),
                    "hits": hits,
                    "hits_per_1000": hits * 1000.0 / len(ix50),
                }
            )
    pd.DataFrame(sc_rows).to_csv(prog_dir / "multimodal_fusion_screening.csv", index=False)
