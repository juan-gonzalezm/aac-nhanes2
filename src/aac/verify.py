"""Public integrity verification for versioned aggregate results (no participant data required)."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FORBIDDEN_COLUMNS = {"id", "ids", "seqn", "SEQN", "psu", "days", "participant"}


def verify_results_tree(results_dir: Path, require_vision: bool = True) -> None:
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")

    prog = results_dir / "prognosis"
    spec = results_dir / "specificity"

    # 1. No forbidden participant-level columns in any CSV
    csv_files = sorted(results_dir.rglob("*.csv"))
    assert csv_files, f"No CSV files found under {results_dir}"
    for p in csv_files:
        tab = pd.read_csv(p)
        assert not tab.empty, f"Empty table: {p}"
        overlap = set(tab.columns) & FORBIDDEN_COLUMNS
        assert not overlap, f"Forbidden columns {overlap} in {p}"

    # 2. Vision metrics (when verifying the full published repo)
    if require_vision:
        loc = pd.read_csv(results_dir / "vision/localizer_metrics.csv")
        assert set(loc["split"]) == {"val", "test"} and (loc["pass_ge_05"] <= loc["total"]).all()
        abl = pd.read_csv(results_dir / "vision/spatial_head_ablation.csv")
        assert len(abl) == 2 and abl["AP280"].between(0, 1).all()
        kcv = pd.read_csv(results_dir / "vision/kauppila_dev_cv.csv")
        assert len(kcv) == 1 and int(kcv["n_dev"].iloc[0]) == 348 and kcv["r2_original_scale"].between(0, 1).all()

    # 3. Primary annotation-free prognosis tables
    sc = pd.read_csv(prog / "screening.csv")
    assert (sc["cases"] > 0).all()
    assert (sc["hits"] + 1e-8 >= 0).all() and (sc["hits"] - 1e-8 <= np.minimum(sc["cases"], sc["alerts"])).all()
    assert np.array_equal(sc["alerts"], np.round(sc["n"] * sc["budget"]))
    assert np.allclose(sc["hits"] * 1000.0 / sc["n"], sc["hits_per_1000"])
    assert sc.groupby(["cohort", "endpoint", "model"])["hits"].apply(lambda z: (z.diff().dropna() >= -1e-8).all()).all()

    af = pd.read_csv(prog / "audit_folds.csv")
    assert len(af) == 100 and (af["shared_psu"] == 0).all()

    brr = pd.read_csv(prog / "brr.csv")
    assert (brr["lo"] <= brr["hi"]).all()
    # Cross-check BRR point deltas against screening.csv for metrics present in screening.csv
    for row in brr.itertuples():
        if row.metric not in sc.columns:
            continue
        b_use = row.budget if row.budget > 0 else 0.10
        sl = sc[
            (sc["cohort"] == row.cohort)
            & (sc["endpoint"] == row.endpoint)
            & (sc["budget"] == b_use)
        ].set_index("model")
        expected = sl.loc[row.model, row.metric] - sl.loc[row.reference, row.metric]
        assert np.isclose(expected, row.delta, atol=1e-7), f"BRR mismatch on {row}"

    sv = pd.read_csv(prog / "survival_contrasts.csv")
    assert len(sv) == 27 and sv["ref_c"].between(0, 1).all() and sv["model_c"].between(0, 1).all()
    assert (sv["lo"] <= sv["hi"]).all() and np.allclose(sv["model_c"] - sv["ref_c"], sv["delta"], atol=1e-7)

    stab = pd.read_csv(prog / "stability.csv")
    assert len(stab) == 12 and stab["n_positive"].between(0, 30).all()

    # 4. Weak-supervision ablation & multimodal fusion tables
    abw = pd.read_csv(prog / "ablation_weak_supervision.csv")
    assert len(abw) == 42 and (abw["lo"] <= abw["hi"]).all()
    assert np.allclose(abw["model_c_index"] - abw["ref_c_index"], abw["delta"], atol=1e-7)

    abs10 = pd.read_csv(prog / "ablation_screening_10pct.csv")
    assert len(abs10) == 54 and abs10["auc"].between(0, 1).all()
    assert np.allclose(abs10["hits"] * 1000.0 / abs10["n"], abs10["hits_per_1000"])

    mf = pd.read_csv(prog / "multimodal_fusion.csv")
    assert len(mf) == 18 and (mf["lo"] <= mf["hi"]).all()
    assert np.allclose(mf["model_c_index"] - mf["ref_c_index"], mf["delta"], atol=1e-7)

    mfs = pd.read_csv(prog / "multimodal_fusion_screening.csv")
    assert len(mfs) == 12 and mfs["auc"].between(0, 1).all()
    assert np.allclose(mfs["hits"] * 1000.0 / mfs["n"], mfs["hits_per_1000"])

    # 5. Specificity tables
    ags = pd.read_csv(spec / "age_gap_specificity.csv")
    assert len(ags) == 50 and (ags["lo"] <= ags["hi"]).all()
    rsc = pd.read_csv(spec / "residual_signal_comparison.csv")
    assert len(rsc) == 24 and (rsc["lo"] <= rsc["hi"]).all()
    chk = pd.read_csv(spec / "checks.csv")
    assert (chk["status"] == "ok").all()
    jk = pd.read_csv(spec / "jackknife_refit.csv")
    assert (jk["lo"] <= jk["hi"]).all()
    mr = pd.read_csv(spec / "mask_recoverability.csv")
    assert len(mr) == 15

    print(f"Verified {len(csv_files)} aggregate CSV tables under {results_dir}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", nargs="?", type=Path, default=Path("results"))
    args = parser.parse_args()
    verify_results_tree(args.results_dir)


if __name__ == "__main__":
    main()
