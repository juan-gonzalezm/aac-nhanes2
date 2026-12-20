"""Weak single-reader supervision ablation: Kauppila 0-24 and spatial 28x10 marks vs annotation-free views."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t as student_t
from sklearn.linear_model import LinearRegression, Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler

from ..survey import c_index, cox_fit, logistic_influence, logistic_l2_fit, ratio_ci_from_influence, tie_averaged_hits
from .data import CLINICAL_50_64_COLS, CLINICAL_ALL_COLS, data_root, load_study
from .nested import fit_nested_stage1, outer_psu_folds


def _wstd(v: np.ndarray, tr: np.ndarray, w: np.ndarray) -> np.ndarray:
    wt = w[tr]
    mu = (wt[:, None] * v[tr]).sum(0) / wt.sum()
    sd = np.sqrt((wt[:, None] * ((v[tr] - mu) ** 2)).sum(0) / wt.sum())
    return (v - mu) / np.maximum(sd, 1e-8)


def _read_tape(path: Path, specs: dict[str, tuple[int, int]], index_ids: pd.Index) -> pd.DataFrame:
    id_col = (327, 332) if "5252" in path.name else (0, 5)
    df = pd.read_fwf(
        path,
        colspecs=[id_col] + [(lo - 1, hi) for lo, hi in specs.values()],
        names=["id", *specs.keys()],
    ).dropna(subset=["id"])
    df.index = df["id"].map(lambda x: f"L{int(x):05d}")
    return df.drop(columns="id").reindex(index_ids)


def fit_kauppila_predictor() -> tuple[np.ndarray, dict]:
    """Fit RidgeCV predicting log1p(Kauppila 0-24) on 348 dev radiographs (8 aortic zones) and infer on N=5,814."""
    root = data_root()
    v1 = root / "aac-lab"
    d13 = np.load(v1 / "local/k13/data.npz")
    l13 = np.load(v1 / "local/k13/labels.npz")
    dev_ids = list(d13["ids"])
    y_kaup = l13["Y"].astype(float)
    y_log = np.log1p(y_kaup)

    t_a = np.load(v1 / "local/k07/tokens.npz")
    t_b = np.load(v1 / "local/ranking/pending.npz")
    map_a = {k: i for i, k in enumerate(t_a["ids"])}
    map_b = {k: i for i, k in enumerate(t_b["ids"])}
    tok28_dev = np.zeros((len(dev_ids), 28, 10, 768), dtype=np.float32)
    for idx, k in enumerate(dev_ids):
        tok28_dev[idx] = t_a["X"][map_a[k]] if k in map_a else t_b["X"][map_b[k]]

    dev_zone = np.stack(
        [tok28_dev[:, r * 7 : (r + 1) * 7, c * 5 : (c + 1) * 5, :].mean((1, 2)) for r in range(4) for c in range(2)],
        axis=1,
    ).reshape(len(dev_ids), -1).astype(float)

    st = load_study()
    assert len(set(dev_ids) & set(st.df.index)) == 0
    coh_zone = st.z["zone_aorta"].reshape(st.N, -1).astype(float)

    alphas = np.array([30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0]) * (dev_zone.shape[1] / 768.0)
    kf = KFold(5, shuffle=True, random_state=42)
    oof_log = np.zeros(len(dev_ids))
    for tr, te in kf.split(dev_zone):
        sc = StandardScaler().fit(dev_zone[tr])
        oof_log[te] = RidgeCV(alphas=alphas).fit(sc.transform(dev_zone[tr]), y_log[tr]).predict(sc.transform(dev_zone[te]))
    pred_exp = np.expm1(np.clip(oof_log, 0.0, 3.5))
    cv_stats = {
        "n_dev": len(dev_ids),
        "r2_original_scale": float(r2_score(y_kaup, pred_exp)),
        "mae_points": float(mean_absolute_error(y_kaup, pred_exp)),
        "spearman_rho": float(spearmanr(y_kaup, oof_log).statistic),
    }

    sc_all = StandardScaler().fit(dev_zone)
    pred_coh = RidgeCV(alphas=alphas).fit(sc_all.transform(dev_zone), y_log).predict(sc_all.transform(coh_zone))
    cv_stats["rho_with_focal_n5814"] = float(spearmanr(pred_coh, st.df["focal_score"]).statistic)
    return pred_coh, cv_stats


def run_weak_supervision_ablation(vision_dir: Path, prog_dir: Path, spec_dir: Path) -> None:
    """Compare Kauppila 0-24 and 28x10 spatial marks against annotation-free frozen views."""
    vision_dir.mkdir(parents=True, exist_ok=True)
    prog_dir.mkdir(parents=True, exist_ok=True)
    spec_dir.mkdir(parents=True, exist_ok=True)

    st = load_study()
    w1 = np.ones(st.N, dtype=float)
    kaup_log, cv_stats = fit_kauppila_predictor()
    pd.DataFrame([cv_stats]).to_csv(vision_dir / "kauppila_dev_cv.csv", index=False)

    # 1. 64-PSU full-refit jackknife on clinical_all (n = 4,900)
    ix_c, folds_c = outer_psu_folds("clinical_all")
    fsub_c = folds_c[ix_c]
    df_c = st.df.iloc[ix_c].reset_index(drop=True)
    B_c = df_c[CLINICAL_ALL_COLS].to_numpy(float)
    days_c = df_c["days"].to_numpy(float)
    ev_c = np.column_stack([df_c[col].to_numpy(float) for col in ("death", "cv", "ascvd")])
    sup_c = df_c[["focal_score", "extent_score"]].to_numpy(float)
    kaup_c = kaup_log[ix_c, None]

    abl_models = (
        "baseline",
        "kauppila_24",
        "spatial_marks_28x10",
        "full_xray",
        "three_view",
        "kauppila_plus_full_xray",
        "spatial_plus_full_xray",
        "kauppila_plus_three_view",
        "spatial_plus_three_view",
    )

    def eval_abl_rep(omit_psu: int) -> np.ndarray:
        w = np.ones(st.N, dtype=float)
        if omit_psu:
            partner = omit_psu + (1 if omit_psu % 10 == 1 else -1)
            w[st.psu == omit_psu] = 0.0
            w[st.psu == partner] = 2.0
        w_sub = w[ix_c]
        H_full = fit_nested_stage1("clinical_all", w, X_emb=st.emb_views["full_xray"])
        H_three = fit_nested_stage1("clinical_all", w)

        res = np.zeros((3, len(abl_models)), dtype=float)
        for e_i in range(3):
            y = ev_c[:, e_i]
            lps = np.zeros((len(ix_c), len(abl_models)), dtype=float)
            for fj in range(5):
                tr = (fsub_c != fj) & (w_sub > 0)
                te = np.flatnonzero(fsub_c == fj)
                wt = w_sub[tr]
                mats = [
                    B_c,
                    np.column_stack([B_c, kaup_c]),
                    np.column_stack([B_c, sup_c]),
                    np.column_stack([B_c, H_full[fj, :, :3]]),
                    np.column_stack([B_c, H_three[fj, :, :3]]),
                    np.column_stack([B_c, kaup_c, H_full[fj, :, :3]]),
                    np.column_stack([B_c, sup_c, H_full[fj, :, :3]]),
                    np.column_stack([B_c, kaup_c, H_three[fj, :, :3]]),
                    np.column_stack([B_c, sup_c, H_three[fj, :, :3]]),
                ]
                for m_i, mat in enumerate(mats):
                    X_std = _wstd(mat, tr, w_sub)
                    b, *_ = cox_fit(X_std[tr], days_c[tr], y[tr], weights=wt)
                    lps[te, m_i] = X_std[te] @ b
            for m_i in range(len(abl_models)):
                res[e_i, m_i] = c_index(lps[:, m_i], y, days_c, weights=w_sub)
        return res

    jk = [eval_abl_rep(0)]
    for idx_p, pid in enumerate(st.psus, 1):
        jk.append(eval_abl_rep(int(pid)))
        if idx_p % 16 == 0:
            print(f"Weak-supervision ablation jackknife: {idx_p}/64", flush=True)
    jk_arr = np.stack(jk)
    crit = float(student_t.ppf(0.975, 32))

    pairs = (
        ("kauppila_24", "baseline"),
        ("spatial_marks_28x10", "baseline"),
        ("full_xray", "baseline"),
        ("three_view", "baseline"),
        ("kauppila_plus_full_xray", "baseline"),
        ("spatial_plus_full_xray", "baseline"),
        ("kauppila_plus_three_view", "baseline"),
        ("spatial_plus_three_view", "baseline"),
        ("kauppila_plus_full_xray", "full_xray"),
        ("spatial_plus_full_xray", "full_xray"),
        ("kauppila_plus_three_view", "three_view"),
        ("spatial_plus_three_view", "three_view"),
        ("three_view", "kauppila_24"),
        ("three_view", "spatial_marks_28x10"),
    )
    rows = []
    for e_i, ep_name in enumerate(("all_cause", "circulatory", "vascular")):
        for cand, ref in pairs:
            ci, ri = abl_models.index(cand), abl_models.index(ref)
            dlt = jk_arr[:, e_i, ci] - jk_arr[:, e_i, ri]
            se = float(np.sqrt(((dlt[1:] - dlt[0]) ** 2).sum() / 2.0))
            rows.append(
                {
                    "endpoint": ep_name,
                    "model": cand,
                    "reference": ref,
                    "ref_c_index": float(jk_arr[0, e_i, ri]),
                    "model_c_index": float(jk_arr[0, e_i, ci]),
                    "delta": float(dlt[0]),
                    "lo": float(dlt[0] - crit * se),
                    "hi": float(dlt[0] + crit * se),
                }
            )
    pd.DataFrame(rows).to_csv(prog_dir / "ablation_weak_supervision.csv", index=False)

    # 2. 50-64 screening ablation @ 10%
    sc_abl = []
    for cname in ("age_sex_50_64", "clinical_50_64"):
        ix, folds = outer_psu_folds(cname)
        fsub = folds[ix]
        sub = st.df.iloc[ix]
        if cname == "age_sex_50_64":
            a, a2, fem = sub["a"].to_numpy(float), sub["a2"].to_numpy(float), sub["female"].to_numpy(float)
            h = np.maximum(a - 0.5, 0.0)
            Xb = np.column_stack([a, a2, h, fem, fem * a, fem * a2, fem * h])
        else:
            Xb = sub[CLINICAL_50_64_COLS].to_numpy(float)
        Hf = fit_nested_stage1(cname, w1, X_emb=st.emb_views["full_xray"])
        H3 = fit_nested_stage1(cname, w1)
        sup_sub = sub[["focal_score", "extent_score"]].to_numpy(float)
        kz_sub = kaup_log[ix, None]

        fc = np.bincount(fsub, minlength=5)
        raw_q = 0.10 * fc
        qf = np.floor(raw_q).astype(int)
        need = int(round(0.10 * len(ix)) - qf.sum())
        if need > 0:
            qf[np.lexsort((np.arange(5), -(raw_q - qf)))[:need]] += 1

        specs = [
            ("baseline", [None] * 5),
            ("kauppila_24", [kz_sub] * 5),
            ("spatial_marks_28x10", [sup_sub] * 5),
            ("full_xray", [Hf[j, :, :3] for j in range(5)]),
            ("three_view", [H3[j, :, :3] for j in range(5)]),
            ("kauppila_plus_full_xray", [np.column_stack([kz_sub, Hf[j, :, :3]]) for j in range(5)]),
            ("spatial_plus_full_xray", [np.column_stack([sup_sub, Hf[j, :, :3]]) for j in range(5)]),
            ("kauppila_plus_three_view", [np.column_stack([kz_sub, H3[j, :, :3]]) for j in range(5)]),
            ("spatial_plus_three_view", [np.column_stack([sup_sub, H3[j, :, :3]]) for j in range(5)]),
        ]
        for ep_name, ep_col in (("all_cause_10y", "dead10"), ("circulatory_10y", "cv10"), ("vascular_10y", "ascvd10")):
            y = sub[ep_col].to_numpy(float)
            for mn, ex_list in specs:
                sc_all = np.zeros(len(ix))
                for fj in range(5):
                    tr, te = fsub != fj, np.flatnonzero(fsub == fj)
                    xb = (Xb - Xb[tr].mean(0)) / np.maximum(Xb[tr].std(0), 1e-8) if cname == "clinical_50_64" else Xb
                    bm = np.column_stack([np.ones(len(ix)), xb])
                    if ex_list[fj] is None:
                        Xm = bm
                    else:
                        ex = ex_list[fj]
                        Xm = np.column_stack([bm, (ex - ex[tr].mean(0)) / np.maximum(ex[tr].std(0), 1e-8)])
                    sc_all[te] = Xm[te] @ logistic_l2_fit(Xm[tr], y[tr], lam=2.0)
                hits = sum(float(tie_averaged_hits(sc_all[fsub == fj], y[fsub == fj], float(qf[fj]))) for fj in range(5))
                sc_abl.append(
                    {
                        "cohort": cname,
                        "endpoint": ep_name,
                        "model": mn,
                        "n": len(ix),
                        "cases": int(y.sum()),
                        "alerts": int(qf.sum()),
                        "auc": float(roc_auc_score(y, sc_all)),
                        "hits": hits,
                        "hits_per_1000": hits * 1000.0 / len(ix),
                    }
                )
    pd.DataFrame(sc_abl).to_csv(prog_dir / "ablation_screening_10pct.csv", index=False)

    # 3. Side-by-side residual specificity: R_prevertebral_occlusion vs R_spatial_marks vs R_kauppila_24
    d = st.df.copy()
    foldset = list(GroupKFold(5).split(np.arange(st.N), groups=st.psu))
    X_occ, X_full = st.emb_views["aorta_blurred"], st.emb_views["full_xray"]
    a, a2, s = d["a"].to_numpy(float), d["a2"].to_numpy(float), d["female"].to_numpy(float)
    focal = d["focal_score"].to_numpy(float)

    G_occ, G_full, R_kaup, R_spat = np.zeros(st.N), np.zeros(st.N), np.zeros(st.N), np.zeros(st.N)
    for tr, te in foldset:
        ga_o, ga_f = np.zeros(st.N), np.zeros(st.N)
        sc_o, sc_f = StandardScaler().fit(X_occ[tr]), StandardScaler().fit(X_full[tr])
        ga_o[te] = Ridge(alpha=1200.0).fit(sc_o.transform(X_occ[tr]), st.age[tr]).predict(sc_o.transform(X_occ[te]))
        ga_f[te] = Ridge(alpha=1200.0).fit(sc_f.transform(X_full[tr]), st.age[tr]).predict(sc_f.transform(X_full[te]))
        for it, ie in GroupKFold(4).split(tr, groups=st.psu[tr]):
            u, v = tr[it], tr[ie]
            s1, s2 = StandardScaler().fit(X_occ[u]), StandardScaler().fit(X_full[u])
            ga_o[v] = Ridge(alpha=1200.0).fit(s1.transform(X_occ[u]), st.age[u]).predict(s1.transform(X_occ[v]))
            ga_f[v] = Ridge(alpha=1200.0).fit(s2.transform(X_full[u]), st.age[u]).predict(s2.transform(X_full[v]))
        gap_o, gap_f = (ga_o - st.age) / 10.0, (ga_f - st.age) / 10.0
        D = np.column_stack([a, a2, s, a * s])
        E = np.column_stack([D, gap_o, gap_o**2, a * gap_o, s * gap_o])
        G_occ[te] = (gap_o - LinearRegression().fit(D[tr], gap_o[tr]).predict(D))[te]
        G_full[te] = (gap_f - LinearRegression().fit(D[tr], gap_f[tr]).predict(D))[te]
        R_kaup[te] = (kaup_log - LinearRegression().fit(E[tr], kaup_log[tr]).predict(E))[te]
        R_spat[te] = (focal - LinearRegression().fit(E[tr], focal[tr]).predict(E))[te]

    E_g = np.column_stack([a, a2, s, a * s, G_occ, G_occ**2, a * G_occ, s * G_occ])
    R_age_ex = np.zeros(st.N)
    for tr, te in foldset:
        R_age_ex[te] = (G_full - LinearRegression().fit(E_g[tr], G_full[tr]).predict(E_g))[te]

    d["G_occ"] = G_occ
    d["R_prevertebral_occlusion"] = R_age_ex
    d["R_spatial_marks"] = R_spat
    d["R_kauppila_24"] = R_kaup

    root = data_root()
    ec = _read_tape(root / "aac-residual/cache/nh2ecg.dat", {"injury": (62, 62)}, d.index)
    d["ecg_injury"] = ec["injury"].where(ec["injury"].isin([0, 1]))
    xr = _read_tape(root / "aac-lab/local/k15/5252.txt", {"final": (635, 635)}, d.index)
    d["chest_emphysema"] = xr["final"].isin([2, 4]).where(xr["final"].isin([2, 4, 9])).astype(float)

    sub = d.dropna(subset=CLINICAL_ALL_COLS).copy()
    fc = sub.dropna(subset=["ecg_injury", "chest_emphysema"])
    sp_rows = []
    for sig in ("R_prevertebral_occlusion", "R_spatial_marks", "R_kauppila_24"):
        cols = CLINICAL_ALL_COLS + ["G_occ", sig]
        for ep_name, ep_col in [("vascular", "ascvd"), ("ihd", "ihd"), ("circulatory", "cv"), ("respiratory", "resp"), ("cancer", "cancer"), ("all_cause", "death")]:
            X = sub[cols].to_numpy(float)
            X = (X - X.mean(0)) / np.maximum(X.std(0), 1e-12)
            b, V, sc, _, _ = cox_fit(X, sub["days"].to_numpy(float), sub[ep_col].to_numpy(float))
            hr, lo, hi, p = ratio_ci_from_influence(float(b[-1]), (sc @ V)[:, -1], sub["psu"].to_numpy(), strata_ids=st.strata)
            sp_rows.append({"signal": sig, "endpoint": ep_name, "kind": "cox", "n": len(sub), "events": int(sub[ep_col].sum()), "ratio": hr, "lo": lo, "hi": hi, "p": p})
        for phen in ("ecg_injury", "chest_emphysema"):
            X = fc[cols].to_numpy(float)
            X = (X - X.mean(0)) / np.maximum(X.std(0), 1e-12)
            b, infl = logistic_influence(X, fc[phen].to_numpy(float))
            or_, lo, hi, p = ratio_ci_from_influence(float(b[-1]), infl[:, -1], fc["psu"].to_numpy(), strata_ids=st.strata)
            sp_rows.append({"signal": sig, "endpoint": phen, "kind": "logit", "n": len(fc), "events": int(fc[phen].sum()), "ratio": or_, "lo": lo, "hi": hi, "p": p})
    pd.DataFrame(sp_rows).to_csv(spec_dir / "residual_signal_comparison.csv", index=False)
