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

    # 3. Prognosis tables
    sc = pd.read_csv(prog / "screening.csv")
    assert (sc["cases"] > 0).all()
    assert (sc["hits"] + 1e-8 >= 0).all() and (sc["hits"] - 1e-8 <= np.minimum(sc["cases"], sc["alerts"])).all()
    assert np.array_equal(sc["alerts"], np.round(sc["n"] * sc["budget"]))
    assert np.allclose(sc["hits"] * 1000.0 / sc["n"], sc["hits_per_1000"])
    assert sc.groupby(["cohort", "mode", "endpoint", "model"])["hits"].apply(lambda z: (z.diff().dropna() >= -1e-8).all()).all()

    af = pd.read_csv(prog / "audit_folds.csv")
    assert len(af) == 100 and (af["shared_psu"] == 0).all()

    brr = pd.read_csv(prog / "brr.csv")
    assert (brr["lo"] <= brr["hi"]).all()
    # Cross-check every BRR point delta against screening.csv
    sc_nested = sc[sc["mode"] == "nested"]
    for row in brr.itertuples():
        b_use = row.budget if row.budget > 0 else 0.10
        sl = sc_nested[
            (sc_nested["cohort"] == row.cohort)
            & (sc_nested["endpoint"] == row.endpoint)
            & (sc_nested["budget"] == b_use)
        ].set_index("model")
        expected = sl.loc[row.model, row.metric] - sl.loc[row.reference, row.metric]
        assert np.isclose(expected, row.delta, atol=1e-7), f"BRR mismatch on {row}"

    sv = pd.read_csv(prog / "survival.csv")
    assert sv["c_index"].between(0, 1).all() and sv["auc10"].between(0, 1).all()
    sr = pd.read_csv(prog / "survival_refit.csv")
    assert len(sr) == 12 and (sr["lo"] <= sr["hi"]).all()

    # 4. Specificity tables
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
