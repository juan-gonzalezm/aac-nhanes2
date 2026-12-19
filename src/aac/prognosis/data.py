"""Single-source cohort and frozen embedding loader for NHANES II analyses."""

import os
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

AGE_SEX_COLS = ["a", "a2", "female"]
CLINICAL_50_64_COLS = AGE_SEX_COLS + [
    "black",
    "smoke",
    "former_smoke",
    "dm",
    "sbp",
    "dbp",
    "htn_hx",
    "tc",
    "hdl",
]
CLINICAL_ALL_COLS = CLINICAL_50_64_COLS + ["mi", "stroke_hx"]

COHORT_SPECS = {
    "age_sex_50_64": {"cols": [], "restricted_50_64": True},
    "clinical_50_64": {"cols": CLINICAL_50_64_COLS, "restricted_50_64": True},
    "all_adults": {"cols": AGE_SEX_COLS, "restricted_50_64": False},
    "clinical_all": {"cols": CLINICAL_ALL_COLS, "restricted_50_64": False},
}


def data_root() -> Path:
    return Path(os.environ.get("AAC_DATA_ROOT", "..")).resolve(strict=True)


def visual_root() -> Path:
    default = data_root() / "aac-lab-v2"
    return Path(os.environ.get("AAC_VISUAL_ROOT", default)).resolve(strict=True)


@cache
def load_study() -> SimpleNamespace:
    """Load the linked NHANES II cohort and frozen EmbeddingGemma Biomed representations."""
    vroot = visual_root()
    d = pd.read_pickle(vroot / "cache/cohort_v2.pkl").copy()
    z = np.load(vroot / "cache/dualstream_biomed_5814.npz")
    if not np.array_equal(d.index.to_numpy(), z["ids"]):
        raise ValueError("Participant order mismatch between cohort and frozen representations")

    # Unified supervised spatial head (28x10 axial-attention head)
    d["focal_score"] = z["aac28"][:, 0].astype(float)
    d["extent_score"] = z["aac28"][:, 1].astype(float)
    d["loc_unc"] = z["loc_unc"].astype(float)
    d["std_aorta"] = z["std_aorta"].astype(float)

    N = len(d)
    psu = d["psu"].to_numpy()
    psus = np.unique(psu)
    assert len(psus) == 64 and d.index.is_unique
    strata = np.unique(psu // 10)
    assert len(strata) == 32

    eligible_50_64 = d["age"].between(50, 64) & d["mi"].eq(0) & d["stroke_hx"].eq(0)

    return SimpleNamespace(
        df=d,
        z=z,
        N=N,
        all_idx=np.arange(N),
        psu=psu,
        psus=psus,
        strata=strata,
        eligible_50_64=eligible_50_64,
        age=d["age"].to_numpy(float),
        C_basic=d[AGE_SEX_COLS].to_numpy(float),
        days=d["days"].to_numpy(float),
        Y_mort=d[["death", "cv"]].to_numpy(float, copy=True),
        emb_three_view=np.hstack([z["emb_full"], z["emb_aorta"], z["emb_spine"]]).astype(np.float32),
        emb_views={
            "full_xray": z["emb_full"].astype(np.float32),
            "anterior_band": z["emb_aorta"].astype(np.float32),
            "vertebral_band": z["emb_spine"].astype(np.float32),
            "aorta_blurred": z["emb_occ"].astype(np.float32),
        },
    )


def cohort_indices(name: str) -> np.ndarray:
    st = load_study()
    spec = COHORT_SPECS[name]
    mask = st.df[spec["cols"]].notna().all(axis=1) if spec["cols"] else pd.Series(True, index=st.df.index)
    if spec["restricted_50_64"]:
        mask = mask & st.eligible_50_64
    return np.flatnonzero(mask.to_numpy())


def export_cohort_summary(out_dir: Path) -> None:
    st = load_study()
    rows = []
    for name in ("all_adults", "clinical_all", "age_sex_50_64", "clinical_50_64"):
        ix = cohort_indices(name)
        sub = st.df.iloc[ix]
        rows.append(
            {
                "cohort": name,
                "n": len(sub),
                "psus": int(sub["psu"].nunique()),
                "mean_age": float(sub["age"].mean()),
                "pct_female": float(100.0 * sub["female"].mean()),
                "deaths_all": int(sub["death"].sum()),
                "deaths_circulatory": int(sub["cv"].sum()),
                "deaths_vascular": int(sub["ascvd"].sum()),
                "deaths_all_10y": int(sub["dead10"].sum()),
                "deaths_circulatory_10y": int(sub["cv10"].sum()),
                "deaths_vascular_10y": int(sub["ascvd10"].sum()),
            }
        )
    pd.DataFrame(rows).to_csv(out_dir / "cohort_summary.csv", index=False)
