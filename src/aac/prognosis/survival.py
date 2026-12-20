"""Annotation-free full follow-up Cox survival and 64-PSU full-refit jackknife contrasts."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from ..survey import c_index, cox_fit
from .data import CLINICAL_ALL_COLS, load_study
from .nested import fit_nested_stage1, outer_psu_folds

SURV_ENDPOINTS = (("all_cause", "death"), ("circulatory", "cv"), ("vascular", "ascvd"))
SURV_MODELS = (
    "baseline",
    "age_gap_only",
    "vertebral_band",
    "anterior_band",
    "aorta_blurred",
    "full_xray",
    "three_view",
)
SURV_CONTRASTS = (
    ("age_gap_only", "baseline"),
    ("vertebral_band", "baseline"),
    ("anterior_band", "baseline"),
    ("aorta_blurred", "baseline"),
    ("full_xray", "baseline"),
    ("three_view", "baseline"),
    ("full_xray", "aorta_blurred"),
    ("anterior_band", "vertebral_band"),
    ("three_view", "age_gap_only"),
)


def _wstd(v: np.ndarray, tr: np.ndarray, w: np.ndarray) -> np.ndarray:
    wt = w[tr]
    mu = (wt[:, None] * v[tr]).sum(0) / wt.sum()
    sd = np.sqrt((wt[:, None] * ((v[tr] - mu) ** 2)).sum(0) / wt.sum())
    return (v - mu) / np.maximum(sd, 1e-8)


def run_all_survival(out_dir: Path) -> None:
    """Compute nested Cox survival and 64-PSU full-refit jackknife C-index contrasts on clinical_all."""
    st = load_study()
    out_dir.mkdir(parents=True, exist_ok=True)

    ix_c, folds_c = outer_psu_folds("clinical_all")
    fsub_c = folds_c[ix_c]
    df_c = st.df.iloc[ix_c].reset_index(drop=True)
    B_c = df_c[CLINICAL_ALL_COLS].to_numpy(float)
    days_c = df_c["days"].to_numpy(float)
    ev_c = np.column_stack([df_c[col].to_numpy(float) for _, col in SURV_ENDPOINTS])

    def eval_surv_rep(omit_psu: int) -> np.ndarray:
        w = np.ones(st.N, dtype=float)
        if omit_psu:
            partner = omit_psu + (1 if omit_psu % 10 == 1 else -1)
            w[st.psu == omit_psu] = 0.0
            w[st.psu == partner] = 2.0
        w_sub = w[ix_c]

        H_three = fit_nested_stage1("clinical_all", w)
        H_vert = fit_nested_stage1("clinical_all", w, X_emb=st.emb_views["vertebral_band"])
        H_ant = fit_nested_stage1("clinical_all", w, X_emb=st.emb_views["anterior_band"])
        H_blur = fit_nested_stage1("clinical_all", w, X_emb=st.emb_views["aorta_blurred"])
        H_full = fit_nested_stage1("clinical_all", w, X_emb=st.emb_views["full_xray"])

        res_c = np.zeros((3, len(SURV_MODELS)), dtype=float)
        for e_i in range(3):
            y = ev_c[:, e_i]
            lps = np.zeros((len(ix_c), len(SURV_MODELS)), dtype=float)
            for fj in range(5):
                tr = (fsub_c != fj) & (w_sub > 0)
                te = np.flatnonzero(fsub_c == fj)
                wt = w_sub[tr]
                mats = [
                    B_c,
                    np.column_stack([B_c, H_three[fj, :, :1]]),
                    np.column_stack([B_c, H_vert[fj, :, :3]]),
                    np.column_stack([B_c, H_ant[fj, :, :3]]),
                    np.column_stack([B_c, H_blur[fj, :, :3]]),
                    np.column_stack([B_c, H_full[fj, :, :3]]),
                    np.column_stack([B_c, H_three[fj, :, :3]]),
                ]
                for m_i, mat in enumerate(mats):
                    X_std = _wstd(mat, tr, w_sub)
                    b, *_ = cox_fit(X_std[tr], days_c[tr], y[tr], weights=wt)
                    lps[te, m_i] = X_std[te] @ b
            for m_i in range(len(SURV_MODELS)):
                res_c[e_i, m_i] = c_index(lps[:, m_i], y, days_c, weights=w_sub)
        return res_c

    jk_surv = [eval_surv_rep(0)]
    for i_p, p_id in enumerate(st.psus, 1):
        jk_surv.append(eval_surv_rep(int(p_id)))
        if i_p % 16 == 0:
            print(f"Survival jackknife: {i_p}/64", flush=True)
    jk_arr = np.stack(jk_surv)
    crit = float(student_t.ppf(0.975, 32))

    rows = []
    for e_i, (ep_name, _) in enumerate(SURV_ENDPOINTS):
        for cand, ref in SURV_CONTRASTS:
            ci, ri = SURV_MODELS.index(cand), SURV_MODELS.index(ref)
            dlt = jk_arr[:, e_i, ci] - jk_arr[:, e_i, ri]
            se = float(np.sqrt(((dlt[1:] - dlt[0]) ** 2).sum() / 2.0))
            rows.append(
                {
                    "endpoint": ep_name,
                    "model": cand,
                    "reference": ref,
                    "ref_c": float(jk_arr[0, e_i, ri]),
                    "model_c": float(jk_arr[0, e_i, ci]),
                    "delta": float(dlt[0]),
                    "lo": float(dlt[0] - crit * se),
                    "hi": float(dlt[0] + crit * se),
                }
            )
    pd.DataFrame(rows).to_csv(out_dir / "survival_contrasts.csv", index=False)
