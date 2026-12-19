"""Fixed-budget screening, 64-replicate Hadamard BRR, 30-split stability, and fold audit."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import hadamard
from scipy.special import expit
from scipy.stats import t as student_t
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score

from ..survey import fold_quotas, logistic_l2_fit, tie_averaged_hits
from .data import CLINICAL_50_64_COLS, AGE_SEX_COLS, cohort_indices, load_study
from .nested import AGE_ALPHAS, fit_nested_stage1, outer_psu_folds, weighted_ridge_press

ENDPOINTS = ("all_cause_10y", "circulatory_10y", "vascular_10y")
ENDPOINT_COLS = ("dead10", "cv10", "ascvd10")
MODEL_NAMES = ("baseline", "supervised_aac", "global_embeddings", "combined")
BUDGETS = np.array([0.05, 0.10, 0.15, 0.20, 0.25, 0.30], dtype=float)


def _design_baseline(cohort_name: str, ix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    st = load_study()
    sub = st.df.iloc[ix]
    a = sub["a"].to_numpy(float)
    if cohort_name == "age_sex_50_64":
        a2 = sub["a2"].to_numpy(float)
        hinge = np.maximum(a - 0.5, 0.0)
        fem = sub["female"].to_numpy(float)
        X = np.column_stack([a, a2, hinge, fem, fem * a, fem * a2, fem * hinge])
    elif cohort_name == "clinical_50_64":
        X = sub[CLINICAL_50_64_COLS].to_numpy(float)
    else:
        X = sub[AGE_SEX_COLS].to_numpy(float)
    return X, a


def _weighted_standardize(v: np.ndarray, tr_mask: np.ndarray, w_sub: np.ndarray) -> np.ndarray:
    wt = w_sub[tr_mask]
    mu = (wt[:, None] * v[tr_mask]).sum(0) / wt.sum()
    sd = np.sqrt((wt[:, None] * ((v[tr_mask] - mu) ** 2)).sum(0) / wt.sum())
    return (v - mu) / np.maximum(sd, 1e-8)


def evaluate_screening(cohort_name: str, folds_sub: np.ndarray, H: np.ndarray, weights_all: np.ndarray):
    """Fit Stage-2 L2 logistic models per outer fold and return (stats, probs).

    stats has shape (3 endpoints, 4 models, 2 + 6 budgets):
      [auc, brier, hits_per_1000 @ budgets...]
    """
    st = load_study()
    ix = cohort_indices(cohort_name)
    X_base, age_c = _design_baseline(cohort_name, ix)
    sup_aac = st.df.iloc[ix][["focal_score", "extent_score"]].to_numpy(float)
    Y = st.df.iloc[ix][list(ENDPOINT_COLS)].to_numpy(float)
    w_sub = np.asarray(weights_all[ix], dtype=float)
    n_eff = float(w_sub.sum())

    # Allocate exact per-fold quotas respecting replicate weights
    fold_counts = np.array([int(round(w_sub[folds_sub == j].sum())) for j in range(5)], dtype=int)
    quotas = np.zeros((len(BUDGETS), 5), dtype=float)
    total_q = np.round(fold_counts.sum() * BUDGETS).astype(int)
    raw = np.outer(BUDGETS, fold_counts)
    q_floor = np.floor(raw).astype(int)
    rem = raw - q_floor
    for r in range(len(BUDGETS)):
        need = int(total_q[r] - q_floor[r].sum())
        if need > 0:
            order = np.lexsort((np.arange(5), -rem[r]))
            q_floor[r, order[:need]] += 1
        quotas[r] = q_floor[r]

    scores = np.zeros((3, 4, len(ix)), dtype=float)
    for j in range(5):
        tr_mask = (folds_sub != j) & (w_sub > 0)
        te_idx = np.flatnonzero(folds_sub == j)
        xb = _weighted_standardize(X_base, tr_mask, w_sub) if cohort_name == "clinical_50_64" else X_base
        base_mat = np.column_stack([np.ones(len(ix)), xb])
        hh = H[j].astype(float)
        # Models: baseline, supervised_aac, global_embeddings, combined
        extras = [None, sup_aac, hh[:, :3], np.column_stack([sup_aac, hh[:, :2]])]
        for m, extra in enumerate(extras):
            if extra is None:
                Xmat = base_mat
            else:
                if cohort_name == "all_adults":
                    extra = np.column_stack([extra, extra[:, :2] * age_c[:, None]])
                Xmat = np.column_stack([base_mat, _weighted_standardize(extra, tr_mask, w_sub)])
            for e in range(3):
                beta = logistic_l2_fit(Xmat[tr_mask], Y[tr_mask, e], weights=w_sub[tr_mask], lam=2.0)
                scores[e, m, te_idx] = Xmat[te_idx] @ beta

    stats = np.zeros((3, 4, 2 + len(BUDGETS)), dtype=float)
    active = w_sub > 0
    for e in range(3):
        for m in range(4):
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
    return stats, expit(scores)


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

    # Adversarial negative control: flip outer fold 0 mortality outcomes in memory
    w1 = np.ones(st.N, dtype=float)
    for cname in ("age_sex_50_64", "clinical_50_64"):
        ix, folds = outer_psu_folds(cname)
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
    """Run point screening, fold audit, age benchmark, 64-rep BRR, and 30-split stability."""
    st = load_study()
    out_dir.mkdir(parents=True, exist_ok=True)
    w1 = np.ones(st.N, dtype=float)

    run_age_prediction_benchmark(out_dir)

    screen_rows = []
    point_stats = {}
    H_cache = {}
    for cname in ("age_sex_50_64", "clinical_50_64", "all_adults"):
        ix, folds = outer_psu_folds(cname)
        modes = ("nested", "subcohort_only") if cname != "all_adults" else ("nested",)
        for mode in modes:
            H = fit_nested_stage1(cname, w1, restrict_to_cohort=(mode == "subcohort_only"))
            if mode == "nested":
                H_cache[cname] = H
            stats, _ = evaluate_screening(cname, folds[ix], H, w1)
            if mode == "nested":
                point_stats[cname] = stats
            Y = st.df.iloc[ix][list(ENDPOINT_COLS)].to_numpy(float)
            for e, ep in enumerate(ENDPOINTS):
                cases = int(Y[:, e].sum())
                for m, mname in enumerate(MODEL_NAMES):
                    for b_i, b in enumerate(BUDGETS):
                        h1000 = float(stats[e, m, 2 + b_i])
                        ref1000 = float(stats[e, 0, 2 + b_i])
                        screen_rows.append(
                            {
                                "cohort": cname,
                                "mode": mode,
                                "endpoint": ep,
                                "n": len(ix),
                                "cases": cases,
                                "model": mname,
                                "budget": float(b),
                                "alerts": int(round(b * len(ix))),
                                "auc": float(stats[e, m, 0]),
                                "brier": float(stats[e, m, 1]),
                                "hits": h1000 * len(ix) / 1000.0,
                                "hits_per_1000": h1000,
                                "delta_vs_baseline": h1000 - ref1000,
                            }
                        )
    pd.DataFrame(screen_rows).to_csv(out_dir / "screening.csv", index=False)
    run_fold_audit_and_invariance(out_dir, H_cache)

    # 64-replicate orthogonal Hadamard BRR on 32 strata (both stages refitted with fixed weighted PRESS)
    groups, gi = np.unique(st.psu, return_inverse=True)
    pair = groups.reshape(32, 2)
    assert np.all(pair[:, 0] // 10 == pair[:, 1] // 10)
    signs = hadamard(64)[:, 1:33]
    assert np.all(signs.sum(0) == 0) and np.array_equal(signs.T @ signs, 64 * np.eye(32))

    # Contrasts: (candidate_idx, reference_idx)
    contrast_pairs = [(1, 0), (2, 0), (3, 0), (3, 1), (3, 2)]
    brr_rows = []
    crit = float(student_t.ppf(0.975, 32))
    for cname in ("age_sex_50_64", "clinical_50_64"):
        ix, folds = outer_psu_folds(cname)
        rep_stats = []
        for rep_i, s in enumerate(signs):
            w_rep = np.c_[1 + s, 1 - s].ravel()[gi].astype(float)
            assert len(np.unique(folds[ix][w_rep[ix] > 0])) == 5
            H_rep = fit_nested_stage1(cname, w_rep)
            rep_stats.append(evaluate_screening(cname, folds[ix], H_rep, w_rep)[0])
            if rep_i % 16 == 0:
                print(f"BRR {cname}: {rep_i + 1}/64", flush=True)
        R = np.stack(rep_stats)  # (64, 3, 4, 8)
        full = point_stats[cname]
        for e, ep in enumerate(ENDPOINTS):
            for cand_i, ref_i in contrast_pairs:
                delta = full[e, cand_i] - full[e, ref_i]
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
                            "se": float(se[idx_m]),
                        }
                    )
    pd.DataFrame(brr_rows).to_csv(out_dir / "brr.csv", index=False)

    # 30 alternative PSU splits to separate fold-partition variability from sampling variance
    stab_raw = []
    for seed in range(31, 61):
        rng = np.random.default_rng(seed)
        f_alt = np.full(st.N, -1, dtype=int)
        for j, grp in enumerate(np.array_split(rng.permutation(st.psus), 5)):
            f_alt[np.isin(st.psu, grp)] = j
        H_all = fit_nested_stage1("all_adults", w1, custom_folds=f_alt)
        for cname in ("age_sex_50_64", "clinical_50_64"):
            ix = cohort_indices(cname)
            st_alt, _ = evaluate_screening(cname, f_alt[ix], H_all[:, ix], w1)
            for e, ep in enumerate(ENDPOINTS):
                for m in (1, 2, 3):
                    for b_i, b in enumerate(BUDGETS):
                        stab_raw.append(
                            {
                                "seed": seed,
                                "cohort": cname,
                                "endpoint": ep,
                                "model": MODEL_NAMES[m],
                                "budget": float(b),
                                "auc": float(st_alt[e, m, 0]),
                                "delta_auc": float(st_alt[e, m, 0] - st_alt[e, 0, 0]),
                                "delta_hits": float(st_alt[e, m, 2 + b_i] - st_alt[e, 0, 2 + b_i]),
                                "vs_supervised": float(st_alt[e, m, 2 + b_i] - st_alt[e, 1, 2 + b_i]),
                            }
                        )
        if seed % 10 == 0:
            print(f"Stability split seed {seed}/60", flush=True)
    stab_df = pd.DataFrame(stab_raw)
    stab_df.groupby(["cohort", "endpoint", "model", "budget"], as_index=False).agg(
        mean_auc=("auc", "mean"),
        mean_delta_auc=("delta_auc", "mean"),
        mean_gain=("delta_hits", "mean"),
        min_gain=("delta_hits", "min"),
        max_gain=("delta_hits", "max"),
        n_positive=("delta_hits", lambda x: int((x > 1e-8).sum())),
        mean_vs_supervised=("vs_supervised", "mean"),
    ).to_csv(out_dir / "stability.csv", index=False)
