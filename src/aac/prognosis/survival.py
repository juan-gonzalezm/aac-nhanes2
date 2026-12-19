"""Full follow-up Cox survival, competing-risk evaluation, view ablation, and refit jackknife."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.metrics import roc_auc_score

from ..survey import c_index, cox_fit, crossfit_competing_risk
from .data import AGE_SEX_COLS, CLINICAL_ALL_COLS, cohort_indices, load_study
from .nested import fit_nested_stage1, outer_psu_folds

SURV_ENDPOINTS = (("all_cause", "death"), ("circulatory", "cv"), ("vascular", "ascvd"))


def run_all_survival(out_dir: Path) -> None:
    """Compute nested full-follow-up survival metrics and 64-PSU full-refit jackknife C-index contrasts."""
    st = load_study()
    out_dir.mkdir(parents=True, exist_ok=True)
    w1 = np.ones(st.N, dtype=float)

    rows = []
    for cname, base_cols in (("clinical_all", CLINICAL_ALL_COLS), ("age_sex_all", AGE_SEX_COLS)):
        data_cohort = "clinical_all" if cname == "clinical_all" else "all_adults"
        ix, _ = outer_psu_folds(data_cohort)
        df_sub = st.df.iloc[ix].reset_index(drop=True)
        B = df_sub[base_cols].to_numpy(float)
        sup_aac = df_sub[["focal_score", "extent_score"]].to_numpy(float)

        H_three = fit_nested_stage1(data_cohort, w1)
        model_feats = {
            "baseline": [B for _ in range(5)],
            "supervised_aac": [np.column_stack([B, sup_aac]) for _ in range(5)],
            "global_embeddings": [np.column_stack([B, H_three[j, :, :3]]) for j in range(5)],
            "combined": [np.column_stack([B, sup_aac, H_three[j, :, :2]]) for j in range(5)],
        }

        if cname == "clinical_all":
            for vname, Xv in st.emb_views.items():
                Hv = fit_nested_stage1(data_cohort, w1, X_emb=Xv)
                model_feats[f"view_{vname}"] = [np.column_stack([B, Hv[j, :, :3]]) for j in range(5)]

        days = df_sub["days"].to_numpy(float)
        for ep_name, ep_col in SURV_ENDPOINTS:
            ev = df_sub[ep_col].to_numpy(float)
            y10 = (ev > 0) & (days <= 3652)
            for mname, f_list in model_feats.items():
                pred = crossfit_competing_risk(df_sub, base_cols, ep_col, n_splits=5, fold_features=f_list)
                rows.append(
                    {
                        "cohort": cname,
                        "endpoint": ep_name,
                        "n": len(df_sub),
                        "events": int(ev.sum()),
                        "model": mname,
                        "c_index": c_index(pred[:, 0], ev, days),
                        "auc10": float(roc_auc_score(y10, pred[:, 2])),
                        "brier10": float(np.mean((y10.astype(float) - pred[:, 2]) ** 2)),
                    }
                )
    surv_df = pd.DataFrame(rows)
    surv_df.to_csv(out_dir / "survival.csv", index=False)

    # Full-refit 64-PSU paired delete-one jackknife for clinical_all (n = 4,900)
    ix, folds = outer_psu_folds("clinical_all")
    folds_sub = folds[ix]
    df_sub = st.df.iloc[ix].reset_index(drop=True)
    B = df_sub[CLINICAL_ALL_COLS].to_numpy(float)
    sup_aac = df_sub[["focal_score", "extent_score"]].to_numpy(float)
    days = df_sub["days"].to_numpy(float)
    ev_mat = np.column_stack([df_sub[col].to_numpy(float) for _, col in SURV_ENDPOINTS])

    def eval_replicate(omit_psu: int) -> np.ndarray:
        w = np.ones(st.N, dtype=float)
        if omit_psu:
            partner = omit_psu + (1 if omit_psu % 10 == 1 else -1)
            w[st.psu == omit_psu] = 0.0
            w[st.psu == partner] = 2.0
        w_sub = w[ix]
        H_rep = fit_nested_stage1("clinical_all", w)

        out_c = np.zeros((3, 4), dtype=float)  # endpoints x models
        for e_i in range(3):
            y = ev_mat[:, e_i]
            lp_all = np.zeros((len(ix), 4), dtype=float)
            for f_j in range(5):
                tr_mask = (folds_sub != f_j) & (w_sub > 0)
                te_idx = np.flatnonzero(folds_sub == f_j)
                wt = w_sub[tr_mask]
                feats = [
                    B,
                    np.column_stack([B, sup_aac]),
                    np.column_stack([B, H_rep[f_j, :, :3]]),
                    np.column_stack([B, sup_aac, H_rep[f_j, :, :2]]),
                ]
                for m_i, feat in enumerate(feats):
                    mu = (wt[:, None] * feat[tr_mask]).sum(0) / wt.sum()
                    sd = np.sqrt((wt[:, None] * ((feat[tr_mask] - mu) ** 2)).sum(0) / wt.sum())
                    X_std = (feat - mu) / np.maximum(sd, 1e-8)
                    beta, *_ = cox_fit(X_std[tr_mask], days[tr_mask], y[tr_mask], weights=wt)
                    lp_all[te_idx, m_i] = X_std[te_idx] @ beta
            for m_i in range(4):
                out_c[e_i, m_i] = c_index(lp_all[:, m_i], y, days, weights=w_sub)
        return out_c

    est = [eval_replicate(0)]
    for idx_p, p_id in enumerate(st.psus, 1):
        est.append(eval_replicate(int(p_id)))
        if idx_p % 16 == 0:
            print(f"Survival jackknife: {idx_p}/64", flush=True)
    est_arr = np.stack(est)  # (65, 3, 4)

    # Cross-check full-sample C-index against survival.csv
    mnames = ("baseline", "supervised_aac", "global_embeddings", "combined")
    for e_i, (ep_name, _) in enumerate(SURV_ENDPOINTS):
        ref_slice = surv_df.query("cohort == 'clinical_all' and endpoint == @ep_name").set_index("model")
        assert np.allclose(ref_slice.loc[list(mnames), "c_index"].to_numpy(), est_arr[0, e_i], atol=1e-5)

    crit = float(student_t.ppf(0.975, 32))
    pairs = [(1, 0), (2, 0), (3, 0), (3, 1)]
    refit_rows = []
    for e_i, (ep_name, _) in enumerate(SURV_ENDPOINTS):
        for cand_i, ref_i in pairs:
            delta = est_arr[:, e_i, cand_i] - est_arr[:, e_i, ref_i]
            se = float(np.sqrt(((delta[1:] - delta[0]) ** 2).sum() / 2.0))
            refit_rows.append(
                {
                    "endpoint": ep_name,
                    "model": mnames[cand_i],
                    "reference": mnames[ref_i],
                    "ref_c_index": float(est_arr[0, e_i, ref_i]),
                    "model_c_index": float(est_arr[0, e_i, cand_i]),
                    "delta": float(delta[0]),
                    "lo": float(delta[0] - crit * se),
                    "hi": float(delta[0] + crit * se),
                    "se": se,
                }
            )
    pd.DataFrame(refit_rows).to_csv(out_dir / "survival_refit.csv", index=False)
