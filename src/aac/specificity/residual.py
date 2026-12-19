"""Anatomical specificity: blurred-view age gap, mortality-free focal residual, and phenotype contrasts."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from ..prognosis.data import CLINICAL_ALL_COLS, data_root, load_study
from ..survey import (
    c_index,
    cox_fit,
    logistic_influence,
    ratio_ci_from_influence,
    tie_averaged_hits,
)


def _psu_folds(indices: np.ndarray, psu: np.ndarray, n_splits: int):
    for tr, te in GroupKFold(n_splits).split(indices, groups=psu[indices]):
        yield indices[tr], indices[te]


def _read_nhanes_tape(path: Path, specs: dict[str, tuple[int, int]], index_ids: pd.Index) -> pd.DataFrame:
    id_col = (327, 332) if "5252" in path.name else (0, 5)
    df = pd.read_fwf(
        path,
        colspecs=[id_col] + [(lo - 1, hi) for lo, hi in specs.values()],
        names=["id", *specs.keys()],
    ).dropna(subset=["id"])
    df.index = df["id"].map(lambda x: f"L{int(x):05d}")
    assert df.index.is_unique
    return df.drop(columns="id").reindex(index_ids)


def _design_age_gap(df: pd.DataFrame, gap: np.ndarray) -> np.ndarray:
    a = df["a"].to_numpy(float)
    a2 = df["a2"].to_numpy(float)
    s = df["female"].to_numpy(float)
    return np.column_stack([a, a2, s, a * s, gap, gap * gap, a * gap, s * gap])


def _fit_age_ridge(X: np.ndarray, age: np.ndarray, tr: np.ndarray, te: np.ndarray, weights: np.ndarray | None = None, alpha: float = 1200.0) -> np.ndarray:
    x_tr = X[tr].astype(float)
    x_te = X[te].astype(float)
    if weights is None:
        sc = StandardScaler().fit(x_tr)
        return Ridge(alpha=alpha).fit(sc.transform(x_tr), age[tr]).predict(sc.transform(x_te))
    w = weights[tr].astype(float)
    mu = (w[:, None] * x_tr).sum(0) / w.sum()
    sd = np.sqrt((w[:, None] * ((x_tr - mu) ** 2)).sum(0) / w.sum())
    sd = np.maximum(sd, 1e-8)
    return Ridge(alpha=alpha).fit((x_tr - mu) / sd, age[tr], sample_weight=w).predict((x_te - mu) / sd)


def _paired_psu_bootstrap_weights(psu: np.ndarray, B: int = 2000, seed: int = 44):
    rng = np.random.default_rng(seed)
    groups, g_idx = np.unique(psu, return_inverse=True)
    G = len(groups)
    strata = np.unique(groups // 10)
    W = np.zeros((B + 1, G), dtype=float)
    W[0] = 1.0
    for s in strata:
        members = np.where((groups // 10) == s)[0]
        picks = rng.integers(0, 2, size=(B, 2))
        W[1:, members[0]] = (picks == 0).sum(1)
        W[1:, members[1]] = (picks == 1).sum(1)
    return g_idx, W


def _fit_cox_or_logit(sub: pd.DataFrame, cols: list[str], endpoint: str, kind: str = "cox", weighted: bool = False):
    X = sub[cols].to_numpy(float)
    X = (X - X.mean(0)) / np.maximum(X.std(0), 1e-12)
    w = sub["weight"].to_numpy(float) if weighted else None
    if kind == "cox":
        b, V, score, _, _ = cox_fit(X, sub["days"].to_numpy(float), sub[endpoint].to_numpy(float), weights=w)
        return b, score @ V
    return logistic_influence(X, sub[endpoint].to_numpy(float), weights=w)


def run_all_specificity(out_dir: Path) -> None:
    """Run mask recoverability, cause-specific HR, ECG/chest phenotype contrasts, and tie-safe refit jackknife."""
    st = load_study()
    out_dir.mkdir(parents=True, exist_ok=True)
    root = data_root()
    d = st.df.copy()
    psu = st.psu
    age = st.age
    focal = d["focal_score"].to_numpy(float)
    extent = d["extent_score"].to_numpy(float)

    # Load shifted blur controls
    ctrl_path = root / "aac-residual/cache/controls.npz"
    ctrl_x = np.load(ctrl_path)["x"]
    assert ctrl_x.shape == (st.N, 3, 768) and np.isfinite(ctrl_x).all()

    views = {
        "aorta_blurred": st.emb_views["aorta_blurred"],
        "full_xray": st.emb_views["full_xray"],
        "anterior_shift": ctrl_x[:, 0],
        "vertebral_shift": ctrl_x[:, 1],
        "random_shift": ctrl_x[:, 2],
    }

    # 1. Cross-fitted blurred-view age gap (G) and focal residual (R), without mortality labels
    foldset = list(_psu_folds(np.arange(st.N), psu, 5))
    G_occ = np.zeros(st.N, dtype=float)
    R_focal = np.zeros(st.N, dtype=float)
    age_preds = {}
    for vname, Xv in views.items():
        pred_age = np.zeros(st.N, dtype=float)
        for tr, te in foldset:
            pred_age[te] = _fit_age_ridge(Xv, age, tr, te)
            if vname == "aorta_blurred":
                ga = np.zeros(st.N, dtype=float)
                ga[te] = pred_age[te]
                for i_tr, i_te in _psu_folds(tr, psu, 4):
                    ga[i_te] = _fit_age_ridge(Xv, age, i_tr, i_te)
                gap = (ga - age) / 10.0
                B_des = _design_age_gap(d, gap)
                G_occ[te] = (gap - LinearRegression().fit(B_des[tr, :4], gap[tr]).predict(B_des[:, :4]))[te]
                R_focal[te] = (focal - LinearRegression().fit(B_des[tr], focal[tr]).predict(B_des))[te]
        age_preds[vname] = pred_age

    d["age_gap_blurred"] = G_occ
    d["focal_residual"] = R_focal

    # 2. Mask recoverability (5-fold PSU-grouped R² for focal_score, extent_score, age)
    g_idx, W_boot = _paired_psu_bootstrap_weights(psu, B=2000, seed=44)
    n_g = np.bincount(g_idx)

    def boot_mean(y):
        return (W_boot @ np.bincount(g_idx, weights=y)) / (W_boot @ n_g)

    def boot_r2(y, yhat):
        return 1.0 - boot_mean((y - yhat) ** 2) / (boot_mean(y**2) - boot_mean(y) ** 2)

    Y_targets = np.column_stack([focal, extent])
    rec_preds = {}
    for vname, Xv in views.items():
        pred_y = np.zeros_like(Y_targets)
        for tr, te in foldset:
            sc = StandardScaler().fit(Xv[tr])
            pred_y[te] = Ridge(alpha=1200.0).fit(sc.transform(Xv[tr]), Y_targets[tr]).predict(sc.transform(Xv[te]))
        rec_preds[vname] = pred_y

    mask_rows = []
    for t_idx, t_name in ((0, "focal_score"), (1, "extent_score"), (-1, "age")):
        scores = {}
        for vname in views:
            if t_name == "age":
                scores[vname] = boot_r2(age, age_preds[vname])
            else:
                scores[vname] = boot_r2(Y_targets[:, t_idx], rec_preds[vname][:, t_idx])
        for vname in views:
            diff = scores[vname] - scores["aorta_blurred"]
            lo, hi = np.quantile(diff[1:], [0.025, 0.975])
            mask_rows.append(
                {
                    "target": t_name,
                    "view": vname,
                    "r2": float(scores[vname][0]),
                    "delta_vs_aorta_blurred": float(diff[0]),
                    "lo": float(lo),
                    "hi": float(hi),
                }
            )
    pd.DataFrame(mask_rows).to_csv(out_dir / "mask_recoverability.csv", index=False)

    # 3. Link ECG (nh2ecg.dat), chest X-ray emphysema (5252.txt), and extended smoking history (5020.txt)
    ecg_path = root / "aac-residual/cache/nh2ecg.dat"
    chest_path = root / "aac-lab/local/k15/5252.txt"
    hist_path = root / "aac-lab/local/k15/5020.txt"

    ec = _read_nhanes_tape(ecg_path, {"major": (24, 24), "injury": (62, 62)}, d.index)
    d["ecg_major"] = ec["major"].where(ec["major"].isin([0, 1]))
    d["ecg_injury"] = ec["injury"].where(ec["injury"].isin([0, 1]))

    xr = _read_nhanes_tape(chest_path, {"final": (635, 635), "sex": (55, 55), "age": (190, 191)}, d.index)
    d["chest_emphysema"] = xr["final"].isin([2, 4]).where(xr["final"].isin([2, 4, 9])).astype(float)

    ah = _read_nhanes_tape(hist_path, {"start": (635, 636), "quit": (629, 630), "peak": (633, 634), "daily": (627, 628)}, d.index)
    dur = (
        d["age"]
        - ah["start"].where(ah["start"].between(1, 65))
        - ah["quit"].replace(77, 0.5).where(ah["quit"].between(1, 60) | (ah["quit"] == 77)).where(d["smoke"] != 1, 0)
    )
    d["smoke_duration"] = dur.where(dur >= 0).mask((d["ever"] == 2) | (ah["start"] == 98) | (ah["quit"] == 98), 0)
    d["smoke_peak"] = ah["peak"].where(ah["peak"].between(0, 97) & (ah["peak"] != 88)).mask(d["ever"] == 2, 0)
    d["smoke_daily"] = ah["daily"].where(ah["daily"].between(0, 97) & (ah["daily"] != 88)).mask(d["smoke"] == 0, 0)

    sub = d.dropna(subset=CLINICAL_ALL_COLS).copy()
    assert len(sub) == 4900

    # 4. Cause-specific Cox mortality associations (unweighted, survey-weighted, extended smoking)
    ep_map = [
        ("vascular", "ascvd"),
        ("ihd", "ihd"),
        ("circulatory", "cv"),
        ("respiratory", "resp"),
        ("cancer", "cancer"),
        ("all_cause", "death"),
    ]
    hr_rows = []
    for spec_name, extra_cols, weighted in [
        ("clinical", [], False),
        ("clinical_weighted", [], True),
        ("clinical_smoking_ext", ["smoke_duration", "smoke_peak", "smoke_daily"], False),
    ]:
        f = sub.dropna(subset=extra_cols) if extra_cols else sub
        cols = CLINICAL_ALL_COLS + extra_cols + ["age_gap_blurred", "focal_residual"]
        r_store = {}
        for ep_name, ep_col in ep_map:
            b, u = _fit_cox_or_logit(f, cols, ep_col, kind="cox", weighted=weighted)
            for term, idx_c in (("age_gap_blurred", -2), ("focal_residual", -1)):
                hr, lo, hi, pval = ratio_ci_from_influence(float(b[idx_c]), u[:, idx_c], f["psu"].to_numpy(), strata_ids=st.strata)
                hr_rows.append(
                    {
                        "model": spec_name,
                        "endpoint": ep_name,
                        "term": term,
                        "n": len(f),
                        "events": int(f[ep_col].sum()),
                        "hr": hr,
                        "lo": lo,
                        "hi": hi,
                        "p": pval,
                    }
                )
            r_store[ep_name] = (float(b[-1]), u[:, -1])
        # Direct cause ratios for focal_residual
        for num_ep, den_ep in (("vascular", "respiratory"), ("ihd", "respiratory")):
            bn, un = r_store[num_ep]
            bd, ud = r_store[den_ep]
            rat, lo, hi, pval = ratio_ci_from_influence(bn - bd, un - ud, f["psu"].to_numpy(), strata_ids=st.strata)
            hr_rows.append(
                {
                    "model": spec_name,
                    "endpoint": f"{num_ep}/{den_ep}",
                    "term": "focal_residual",
                    "n": len(f),
                    "events": None,
                    "hr": rat,
                    "lo": lo,
                    "hi": hi,
                    "p": pval,
                }
            )
    pd.DataFrame(hr_rows).to_csv(out_dir / "cause_specific_hr.csv", index=False)

    # 5. Cross-sectional phenotypes: ECG ischemic injury & chest X-ray emphysema
    pheno_rows = []
    for sample_name, mask in [
        ("available", pd.Series(True, index=sub.index)),
        ("common_ecg_chest", sub["ecg_injury"].notna() & sub["chest_emphysema"].notna()),
    ]:
        store = {}
        for ep_name in ("ecg_injury", "ecg_major", "chest_emphysema"):
            f = sub[mask].dropna(subset=[ep_name])
            cols = CLINICAL_ALL_COLS + ["age_gap_blurred", "focal_residual"]
            b, u = _fit_cox_or_logit(f, cols, ep_name, kind="logit")
            for term, idx_c in (("age_gap_blurred", -2), ("focal_residual", -1)):
                est_or, lo, hi, pval = ratio_ci_from_influence(float(b[idx_c]), u[:, idx_c], f["psu"].to_numpy(), strata_ids=st.strata)
                pheno_rows.append(
                    {
                        "sample": sample_name,
                        "phenotype": ep_name,
                        "term": term,
                        "n": len(f),
                        "positive": int(f[ep_name].sum()),
                        "or": est_or,
                        "lo": lo,
                        "hi": hi,
                        "p": pval,
                    }
                )
            rg_or, lo, hi, pval = ratio_ci_from_influence(float(b[-1] - b[-2]), u[:, -1] - u[:, -2], f["psu"].to_numpy(), strata_ids=st.strata)
            pheno_rows.append(
                {
                    "sample": sample_name,
                    "phenotype": ep_name,
                    "term": "residual_over_age_gap",
                    "n": len(f),
                    "positive": int(f[ep_name].sum()),
                    "or": rg_or,
                    "lo": lo,
                    "hi": hi,
                    "p": pval,
                }
            )
            store[ep_name] = (float(b[-1]), u[:, -1], f["psu"].to_numpy())
        if sample_name == "common_ecg_chest":
            b1, u1, p1 = store["ecg_injury"]
            b2, u2, _ = store["chest_emphysema"]
            rat, lo, hi, pval = ratio_ci_from_influence(b1 - b2, u1 - u2, p1, strata_ids=st.strata)
            pheno_rows.append(
                {
                    "sample": sample_name,
                    "phenotype": "ecg_injury/chest_emphysema",
                    "term": "focal_residual",
                    "n": len(p1),
                    "positive": None,
                    "or": rat,
                    "lo": lo,
                    "hi": hi,
                    "p": pval,
                }
            )
    pd.DataFrame(pheno_rows).to_csv(out_dir / "phenotypes.csv", index=False)

    # 6. Full-refit 64-PSU paired jackknife with tie-aware C-index and tie-averaged 10% alerts (Fixes D2)
    X_occ = views["aorta_blurred"]
    ok = d.index.isin(sub.index)
    ts = st.days
    ev_ascvd = d["ascvd"].to_numpy(float)
    y10_ascvd = ((ts <= 3652) & (ev_ascvd > 0)).astype(float)

    def run_jack_replicate(omit_psu: int, return_preds: bool = False):
        w = np.ones(st.N, dtype=float)
        if omit_psu:
            partner = omit_psu + (1 if omit_psu % 10 == 1 else -1)
            w[psu == omit_psu] = 0.0
            w[psu == partner] = 2.0

        vals = np.empty((st.N, 2), dtype=float)
        pred_models = np.zeros((st.N, 4, 2), dtype=float)  # [clinical, clinical+G, clinical+G+R, clinical+G+raw] x [lp, prob10]
        for tr, te in foldset:
            ga = np.zeros(st.N, dtype=float)
            tr_pos = tr[w[tr] > 0]
            ga[te] = _fit_age_ridge(X_occ, age, tr_pos, te, weights=w)
            for i_tr, i_te in _psu_folds(tr, psu, 4):
                i_pos = i_tr[w[i_tr] > 0]
                ga[i_te] = _fit_age_ridge(X_occ, age, i_pos, i_te, weights=w)
            gap = (ga - age) / 10.0
            B_des = _design_age_gap(d, gap)
            rr = focal - LinearRegression().fit(B_des[tr_pos], focal[tr_pos], sample_weight=w[tr_pos]).predict(B_des)
            ss = gap - LinearRegression().fit(B_des[tr_pos, :4], gap[tr_pos], sample_weight=w[tr_pos]).predict(B_des[:, :4])
            vals[te] = np.column_stack([ss, rr])[te]

            tr_c = tr[ok[tr] & (w[tr] > 0)]
            te_c = te[ok[te]]
            wt_c = w[tr_c]
            base_mat = d[CLINICAL_ALL_COLS].to_numpy(float)
            variants = [
                base_mat,
                np.column_stack([base_mat, ss]),
                np.column_stack([base_mat, ss, rr]),
                np.column_stack([base_mat, ss, focal]),
            ]
            for m_i, qmat in enumerate(variants):
                mu = (wt_c[:, None] * qmat[tr_c]).sum(0) / wt_c.sum()
                sd = np.sqrt((wt_c[:, None] * ((qmat[tr_c] - mu) ** 2)).sum(0) / wt_c.sum())
                sd = np.maximum(sd, 1e-8)
                u_tr = (qmat[tr_c] - mu) / sd
                v_te = (qmat[te_c] - mu) / sd
                b_cox, *_ = cox_fit(u_tr, ts[tr_c], ev_ascvd[tr_c], weights=wt_c)
                pred_models[te_c, m_i, 0] = v_te @ b_cox
                lr = LogisticRegression(C=1.0, max_iter=500, tol=1e-8).fit(u_tr, y10_ascvd[tr_c], sample_weight=wt_c)
                pred_models[te_c, m_i, 1] = lr.predict_proba(v_te)[:, 1]

        ok_pos = ok & (w > 0)
        w_ok = w[ok_pos]
        q_full = np.column_stack([d.loc[ok_pos, CLINICAL_ALL_COLS].to_numpy(float), vals[ok_pos]])
        mu = (w_ok[:, None] * q_full).sum(0) / w_ok.sum()
        sd = np.sqrt((w_ok[:, None] * ((q_full - mu) ** 2)).sum(0) / w_ok.sum())
        q_std = (q_full - mu) / np.maximum(sd, 1e-8)

        res = {}
        for ep_name, ep_col in ep_map:
            b, *_ = cox_fit(q_std, ts[ok_pos], d.loc[ok_pos, ep_col].to_numpy(float), weights=w_ok)
            res[ep_name] = float(b[-1])
        res["vascular/respiratory"] = res["vascular"] - res["respiratory"]

        n_eff = float(w_ok.sum())
        quota_10 = float(round(n_eff * 0.10))
        metrics = np.zeros((4, 3), dtype=float)  # [C, AUC10, hits_per_1000]
        for m_i in range(4):
            lp = pred_models[ok_pos, m_i, 0]
            pr = pred_models[ok_pos, m_i, 1]
            ci = c_index(lp, ev_ascvd[ok_pos], ts[ok_pos], weights=w_ok)
            auc10 = float(roc_auc_score(y10_ascvd[ok_pos], pr, sample_weight=w_ok))
            hits = float(tie_averaged_hits(pr, y10_ascvd[ok_pos], quota_10, weights=w_ok))
            metrics[m_i] = [ci, auc10, hits * 1000.0 / n_eff]

        for j_m, m_label in enumerate(("c_index", "auc10", "hits_per_1000")):
            res[f"{m_label}_vs_clinical"] = float(metrics[2, j_m] - metrics[0, j_m])
            res[f"{m_label}_vs_G"] = float(metrics[2, j_m] - metrics[1, j_m])
            res[f"{m_label}_vs_raw"] = float(metrics[2, j_m] - metrics[3, j_m])
        if return_preds:
            return res, pred_models[ok], metrics
        return res

    base_res, full_preds, full_metrics = run_jack_replicate(0, return_preds=True)
    # Export 10% alert table (global cohort cutoff, tie-averaged)
    y10_sub = y10_ascvd[ok]
    n_sub = len(y10_sub)
    q10 = float(round(n_sub * 0.10))
    alert_rows = []
    for m_i, m_label in enumerate(("clinical", "clinical_plus_G", "clinical_plus_G_R", "clinical_plus_G_raw")):
        hits = float(tie_averaged_hits(full_preds[:, m_i, 1], y10_sub, q10))
        alert_rows.append(
            {
                "cohort": "clinical_all",
                "endpoint": "vascular_10y",
                "n": n_sub,
                "cases": int(y10_sub.sum()),
                "alerts": int(q10),
                "model": m_label,
                "c_index": float(full_metrics[m_i, 0]),
                "auc10": float(full_metrics[m_i, 1]),
                "hits": hits,
                "hits_per_1000": hits * 1000.0 / n_sub,
            }
        )
    pd.DataFrame(alert_rows).to_csv(out_dir / "alerts.csv", index=False)

    jack_list = [base_res]
    for idx_p, p_id in enumerate(st.psus, 1):
        jack_list.append(run_jack_replicate(int(p_id)))
        if idx_p % 16 == 0:
            print(f"Residual jackknife: {idx_p}/64", flush=True)
    jdf = pd.DataFrame(jack_list)
    se = np.sqrt(((jdf.iloc[1:] - jdf.iloc[0]) ** 2).sum() / 2.0)
    crit = float(student_t.ppf(0.975, 32))
    est0 = jdf.iloc[0]
    out_j = pd.DataFrame({"estimate": est0, "lo": est0 - crit * se, "hi": est0 + crit * se, "se": se})
    log_scale_metrics = ["vascular", "ihd", "circulatory", "respiratory", "cancer", "all_cause", "vascular/respiratory"]
    out_j.loc[log_scale_metrics, ["estimate", "lo", "hi"]] = np.exp(out_j.loc[log_scale_metrics, ["estimate", "lo", "hi"]])
    out_j.to_csv(out_dir / "jackknife_refit.csv", index_label="metric")

    # 7. Linkage, separation, follow-up, and decorrelation checks
    ec_chk = _read_nhanes_tape(ecg_path, {"sex": (7, 7), "age": (9, 10), "stratum": (12, 13)}, d.index).dropna()
    dev_ids = set(np.load(root / "aac-lab/local/k13/data.npz")["ids"])
    checks = [
        ("ecg_linkage_5343", len(ec_chk) == 5343 and bool((d.loc[ec_chk.index, "sex"] == ec_chk["sex"]).all() and (d.loc[ec_chk.index, "age0"] == ec_chk["age"]).all() and (d.loc[ec_chk.index, "stratum"] == ec_chk["stratum"]).all())),
        ("chest_linkage_5814", bool((d["age"] == xr["age"]).all() and (d["sex"] == xr["sex"]).all())),
        ("dev_prognostic_disjoint", len(set(d.index) & dev_ids) == 0),
        ("all_psu_held_out", all(len(set(psu[tr]) & set(psu[te])) == 0 for tr, te in foldset)),
        ("survivor_followup_ge_10y", bool(sub.loc[sub["death"] == 0, "days"].min() > 3652)),
        ("residual_decorrelation", abs(float(np.corrcoef(G_occ, R_focal)[0, 1])) < 0.01 and abs(float(np.corrcoef(age, R_focal)[0, 1])) < 0.01),
    ]
    for name, passed in checks:
        assert passed, f"Check failed: {name}"
    pd.DataFrame([(n, "ok") for n, _ in checks], columns=["check", "status"]).to_csv(out_dir / "checks.csv", index=False)
