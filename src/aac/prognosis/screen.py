"""Annotation-free fixed-budget screening, 64-rep Hadamard BRR, 30-split stability, and fold audit."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import hadamard
from scipy.special import expit
from scipy.stats import t as student_t
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score

from ..survey import logistic_l2_fit, tie_averaged_hits
from .data import AGE_SEX_COLS, CLINICAL_50_64_COLS, cohort_indices, load_study
from .nested import AGE_ALPHAS, fit_nested_stage1, outer_psu_folds, weighted_ridge_press

ENDPOINTS = ("all_cause_10y", "circulatory_10y", "vascular_10y")
ENDPOINT_COLS = ("dead10", "cv10", "ascvd10")
MODEL_NAMES = ("baseline", "age_gap_only", "aorta_blurred", "full_xray", "three_view")
BUDGETS = np.array([0.05, 0.10, 0.15, 0.20, 0.25, 0.30], dtype=float)


def _design_baseline(cohort_name: str, ix: np.ndarray) -> np.ndarray:
    st = load_study()
    sub = st.df.iloc[ix]
    if cohort_name == "age_sex_50_64":
        a = sub["a"].to_numpy(float)
        a2 = sub["a2"].to_numpy(float)
        hinge = np.maximum(a - 0.5, 0.0)
        fem = sub["female"].to_numpy(float)
        return np.column_stack([a, a2, hinge, fem, fem * a, fem * a2, fem * hinge])
    if cohort_name == "clinical_50_64":
        return sub[CLINICAL_50_64_COLS].to_numpy(float)
    return sub[AGE_SEX_COLS].to_numpy(float)


def _weighted_standardize(v: np.ndarray, tr_mask: np.ndarray, w_sub: np.ndarray) -> np.ndarray:
    wt = w_sub[tr_mask]
    mu = (wt[:, None] * v[tr_mask]).sum(0) / wt.sum()
    sd = np.sqrt((wt[:, None] * ((v[tr_mask] - mu) ** 2)).sum(0) / wt.sum())
    return (v - mu) / np.maximum(sd, 1e-8)


def _allocate_quotas(folds_sub: np.ndarray, w_sub: np.ndarray, budgets: np.ndarray) -> np.ndarray:
    fold_counts = np.array([int(round(w_sub[folds_sub == j].sum())) for j in range(5)], dtype=int)
    quotas = np.zeros((len(budgets), 5), dtype=float)
    total_q = np.round(fold_counts.sum() * budgets).astype(int)
    raw = np.outer(budgets, fold_counts)
    q_floor = np.floor(raw).astype(int)
    rem = raw - q_floor
    for r in range(len(budgets)):
        need = int(total_q[r] - q_floor[r].sum())
        if need > 0:
            order = np.lexsort((np.arange(5), -rem[r]))
            q_floor[r, order[:need]] += 1
        quotas[r] = q_floor[r]
    return quotas


def evaluate_screening(
    cohort_name: str,
    folds_sub: np.ndarray,
    H_three: np.ndarray,
    H_full: np.ndarray,
    H_blur: np.ndarray,
    weights_all: np.ndarray,
) -> np.ndarray:
    """Fit Stage-2 L2 logistic models per outer fold for annotation-free views.

    Returns stats with shape (3 endpoints, 5 models, 2 + 6 budgets):
      [auc, brier, hits_per_1000 @ budgets...]
    """
    st = load_study()
    ix = cohort_indices(cohort_name)
    X_base = _design_baseline(cohort_name, ix)
    Y = st.df.iloc[ix][list(ENDPOINT_COLS)].to_numpy(float)
    w_sub = np.asarray(weights_all[ix], dtype=float)
    n_eff = float(w_sub.sum())
    quotas = _allocate_quotas(folds_sub, w_sub, BUDGETS)

    scores = np.zeros((3, len(MODEL_NAMES), len(ix)), dtype=float)
    for j in range(5):
        tr_mask = (folds_sub != j) & (w_sub > 0)
        te_idx = np.flatnonzero(folds_sub == j)
        xb = _weighted_standardize(X_base, tr_mask, w_sub) if cohort_name == "clinical_50_64" else X_base
        base_mat = np.column_stack([np.ones(len(ix)), xb])
        extras = [
            None,
            H_three[j, :, :1].astype(float),  # age_gap_only (zero mortality labels in stage 1)
            H_blur[j, :, :3].astype(float),   # aorta_blurred
            H_full[j, :, :3].astype(float),   # full_xray
            H_three[j, :, :3].astype(float),  # three_view
        ]
        for m, extra in enumerate(extras):
            Xmat = base_mat if extra is None else np.column_stack([base_mat, _weighted_standardize(extra, tr_mask, w_sub)])
            for e in range(3):
                beta = logistic_l2_fit(Xmat[tr_mask], Y[tr_mask, e], weights=w_sub[tr_mask], lam=2.0)
                scores[e, m, te_idx] = Xmat[te_idx] @ beta

    stats = np.zeros((3, len(MODEL_NAMES), 2 + len(BUDGETS)), dtype=float)
    active = w_sub > 0
    for e in range(3):
        for m in range(len(MODEL_NAMES)):
            sc = scores[e, m]
            pr = expit(sc)
            stats[e, m, 0] = roc_auc_score(Y[active, e], sc[active], sample_weight=w_sub[active])
            stats[e, m, 1] = float(np.average((pr[active] - Y[active, e]) ** 2, weights=w_sub[active]))
            for j in range(5):
                fmask = (folds_sub == j) & active
                if not np.any(fmask):
                    continue
                hits = tie_averaged_hits(sc[fmask], Y[fmask, e], quotas[:, j], weights=w_sub[fmask])
                stats[e, m, 2:] += hits * 1000.0 / n_eff
    return stats


def run_age_prediction_benchmark(out_dir: Path) -> None:
    """Out-of-fold 5-fold PSU-grouped chronological age prediction accuracy across views."""
    st = load_study()
    _, folds = outer_psu_folds("all_adults")
    rows = []
    view_map = {"three_view": st.emb_three_view, **st.emb_views}
    for name, X in view_map.items():
        pred = np.zeros(st.N, dtype=float)
        for j in range(5):
            tr = st.all_idx[folds != j]
            te = st.all_idx[folds == j]
            p, _ = weighted_ridge_press(X[tr], st.age[tr, None], X[te], alpha_groups=(AGE_ALPHAS,))
            pred[te] = p[:, 0]
        rows.append(
            {
                "view": name,
                "n": st.N,
                "dim": X.shape[1],
                "r2": float(r2_score(st.age, pred)),
                "mae_years": float(mean_absolute_error(st.age, pred)),
            }
        )
    pd.DataFrame(rows).to_csv(out_dir / "age_prediction.csv", index=False)


def run_fold_audit_and_invariance(out_dir: Path, H_cache: dict[str, np.ndarray]) -> None:
    """Verify PSU disjointness across all outer/inner pairs and run adversarial label-flip check."""
    st = load_study()
    checks = []
    for cname in ("age_sex_50_64", "clinical_50_64", "all_adults", "clinical_all"):
        ix, folds = outer_psu_folds(cname)
        for j in range(5):
            for h in range(5):
                tr = st.all_idx[(folds != j) & (folds != h)]
                te = ix[folds[ix] == j]
                val = ix[folds[ix] == h]
                shared = int(np.intersect1d(st.psu[tr], st.psu[np.r_[te, val]]).size)
                assert shared == 0
                checks.append([cname, j, h, len(tr), len(te), len(val), shared])
    pd.DataFrame(
        checks,
        columns=["cohort", "outer", "heldout", "n_training", "n_test", "n_scored", "shared_psu"],
    ).to_csv(out_dir / "audit_folds.csv", index=False)

    w1 = np.ones(st.N, dtype=float)
    for cname in ("age_sex_50_64", "clinical_50_64"):
        _, folds = outer_psu_folds(cname)
        q = H_cache[cname]
        loc = folds == 0
        backup = st.Y_mort[loc].copy()
        st.Y_mort[loc] = 1.0 - st.Y_mort[loc]
        try:
            r = fit_nested_stage1(cname, w1)
        finally:
            st.Y_mort[loc] = backup
        assert np.allclose(q[0], r[0], atol=1e-4), f"Leakage detected in outer fold 0 ({cname})"
        assert not np.allclose(q[1], r[1]), f"Positive control failed in outer fold 1 ({cname})"
        print(f"Invariance verified ({cname}): max |delta fold 0| = {float(np.abs(q[0] - r[0]).max()):.2e}", flush=True)


def run_all_screening(out_dir: Path) -> None:
    """Run annotation-free point screening, fold audit, age benchmark, 64-rep BRR, and 30-split stability."""
    st = load_study()
    out_dir.mkdir(parents=True, exist_ok=True)
    w1 = np.ones(st.N, dtype=float)

    run_age_prediction_benchmark(out_dir)

    groups, gi = np.unique(st.psu, return_inverse=True)
    pair = groups.reshape(32, 2)
    assert np.all(pair[:, 0] // 10 == pair[:, 1] // 10)
    signs = hadamard(64)[:, 1:33]
    assert np.all(signs.sum(0) == 0) and np.array_equal(signs.T @ signs, 64 * np.eye(32))

    contrast_pairs = [(1, 0), (2, 0), (3, 0), (4, 0), (3, 2), (4, 1)]
    crit = float(student_t.ppf(0.975, 32))

    screen_rows = []
    brr_rows = []
    H_cache = {}
    for cname in ("age_sex_50_64", "clinical_50_64"):
        ix, folds = outer_psu_folds(cname)
        H3 = fit_nested_stage1(cname, w1)
        Hf = fit_nested_stage1(cname, w1, X_emb=st.emb_views["full_xray"])
        Hb = fit_nested_stage1(cname, w1, X_emb=st.emb_views["aorta_blurred"])
        H_cache[cname] = H3

        full_st = evaluate_screening(cname, folds[ix], H3, Hf, Hb, w1)
        Y = st.df.iloc[ix][list(ENDPOINT_COLS)].to_numpy(float)
        for e, ep in enumerate(ENDPOINTS):
            cases = int(Y[:, e].sum())
            for m, mname in enumerate(MODEL_NAMES):
                for b_i, b in enumerate(BUDGETS):
                    h1000 = float(full_st[e, m, 2 + b_i])
                    screen_rows.append(
                        {
                            "cohort": cname,
                            "endpoint": ep,
                            "model": mname,
                            "budget": float(b),
                            "n": len(ix),
                            "cases": cases,
                            "alerts": int(round(b * len(ix))),
                            "auc": float(full_st[e, m, 0]),
                            "hits": h1000 * len(ix) / 1000.0,
                            "hits_per_1000": h1000,
                            "delta_vs_baseline": h1000 - float(full_st[e, 0, 2 + b_i]),
                        }
                    )

        rep_stats = []
        for rep_i, s in enumerate(signs):
            w_rep = np.c_[1 + s, 1 - s].ravel()[gi].astype(float)
            assert len(np.unique(folds[ix][w_rep[ix] > 0])) == 5
            rep_stats.append(
                evaluate_screening(
                    cname,
                    folds[ix],
                    fit_nested_stage1(cname, w_rep),
                    fit_nested_stage1(cname, w_rep, X_emb=st.emb_views["full_xray"]),
                    fit_nested_stage1(cname, w_rep, X_emb=st.emb_views["aorta_blurred"]),
                    w_rep,
                )
            )
            if rep_i % 16 == 0:
                print(f"BRR {cname}: {rep_i + 1}/64", flush=True)
        R = np.stack(rep_stats)
        for e, ep in enumerate(ENDPOINTS):
            for cand_i, ref_i in contrast_pairs:
                delta = full_st[e, cand_i] - full_st[e, ref_i]
                se = np.sqrt(np.mean((R[:, e, cand_i] - R[:, e, ref_i] - delta) ** 2, axis=0))
                margin = crit * se
                metric_specs = [("auc", 0.0), ("brier", 0.0)] + [("hits_per_1000", float(b)) for b in BUDGETS]
                for idx_m, (mcol, bval) in enumerate(metric_specs):
                    brr_rows.append(
                        {
                            "cohort": cname,
                            "endpoint": ep,
                            "model": MODEL_NAMES[cand_i],
                            "reference": MODEL_NAMES[ref_i],
                            "metric": mcol,
                            "budget": bval,
                            "delta": float(delta[idx_m]),
                            "lo": float(delta[idx_m] - margin[idx_m]),
                            "hi": float(delta[idx_m] + margin[idx_m]),
                        }
                    )

    pd.DataFrame(screen_rows).to_csv(out_dir / "screening.csv", index=False)
    pd.DataFrame(brr_rows).to_csv(out_dir / "brr.csv", index=False)
    run_fold_audit_and_invariance(out_dir, H_cache)

    # 30 alternative PSU splits @ 10% for full_xray and three_view
    stab_raw = []
    for seed in range(31, 61):
        rng = np.random.default_rng(seed)
        f_alt = np.full(st.N, -1, dtype=int)
        for j, grp in enumerate(np.array_split(rng.permutation(st.psus), 5)):
            f_alt[np.isin(st.psu, grp)] = j
        Hf_all = fit_nested_stage1("all_adults", w1, X_emb=st.emb_views["full_xray"], custom_folds=f_alt)
        H3_all = fit_nested_stage1("all_adults", w1, custom_folds=f_alt)
        for cname in ("age_sex_50_64", "clinical_50_64"):
            ix = cohort_indices(cname)
            fsub = f_alt[ix]
            Xb = _design_baseline(cname, ix)
            q10 = _allocate_quotas(fsub, w1[ix], np.array([0.10]))[0]
            for ep_name, ep_col in zip(ENDPOINTS, ENDPOINT_COLS):
                y = st.df.iloc[ix][ep_col].to_numpy(float)
                res_m = {}
                for mn, ex_arr in (("baseline", None), ("full_xray", Hf_all[:, ix, :3]), ("three_view", H3_all[:, ix, :3])):
                    sc_all = np.zeros(len(ix))
                    for fj in range(5):
                        tr, te = fsub != fj, np.flatnonzero(fsub == fj)
                        xb = _weighted_standardize(Xb, tr, w1[ix]) if cname == "clinical_50_64" else Xb
                        bm = np.column_stack([np.ones(len(ix)), xb])
                        Xm = bm if ex_arr is None else np.column_stack([bm, _weighted_standardize(ex_arr[fj], tr, w1[ix])])
                        sc_all[te] = Xm[te] @ logistic_l2_fit(Xm[tr], y[tr], lam=2.0)
                    hits = sum(float(tie_averaged_hits(sc_all[fsub == fj], y[fsub == fj], float(q10[fj]))) for fj in range(5))
                    res_m[mn] = (float(roc_auc_score(y, sc_all)), hits * 1000.0 / len(ix))
                for mn in ("full_xray", "three_view"):
                    stab_raw.append(
                        {
                            "seed": seed,
                            "cohort": cname,
                            "endpoint": ep_name,
                            "model": mn,
                            "auc": res_m[mn][0],
                            "delta_auc": res_m[mn][0] - res_m["baseline"][0],
                            "delta_hits": res_m[mn][1] - res_m["baseline"][1],
                        }
                    )
        if seed % 10 == 0:
            print(f"Stability split {seed}/60", flush=True)
    pd.DataFrame(stab_raw).groupby(["cohort", "endpoint", "model"], as_index=False).agg(
        mean_auc=("auc", "mean"),
        mean_delta_auc=("delta_auc", "mean"),
        mean_gain=("delta_hits", "mean"),
        min_gain=("delta_hits", "min"),
        max_gain=("delta_hits", "max"),
        n_positive=("delta_hits", lambda x: int((x > 1e-8).sum())),
    ).to_csv(out_dir / "stability.csv", index=False)
