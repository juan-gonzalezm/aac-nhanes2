"""Recompute paired out-of-fold selections privately. Only aggregate counts leave this script."""
import csv
import sys
import numpy as np
from aac.prognosis.screen import (
    BUDGETS, ENDPOINTS, ENDPOINT_COLS, _allocate_quotas, _design_baseline,
    _weighted_standardize, fit_nested_stage1, load_study, logistic_l2_fit, outer_psu_folds,
)


def main():
    study = load_study()
    cohort = "clinical_50_64"
    ix, groups = outer_psu_folds(cohort)
    folds = groups[ix]
    w = np.ones(study.N)
    visual = fit_nested_stage1(cohort, w, X_emb=study.emb_views["full_xray"])
    baseline = _design_baseline(cohort, ix)
    quotas = _allocate_quotas(folds, w[ix], BUDGETS).astype(int)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["endpoint", "percent", "alerts", "shared", "clinical_hits", "image_hits",
                  "hits_in_both", "hits_added", "hits_displaced"])
    for endpoint, col in zip(ENDPOINTS, ENDPOINT_COLS):
        if endpoint not in ("vascular_10y", "circulatory_10y"):
            continue
        y = study.df.iloc[ix][col].to_numpy(float)
        selected = np.zeros((2, len(BUDGETS), len(ix)), bool)
        for j in range(5):
            train = folds != j
            test = np.flatnonzero(~train)
            base = np.column_stack([np.ones(len(ix)), _weighted_standardize(baseline, train, w[ix])])
            extra = _weighted_standardize(visual[j, :, :3].astype(float), train, w[ix])
            for m, x in enumerate((base, np.column_stack([base, extra]))):
                beta = logistic_l2_fit(x[train], y[train], weights=w[ix][train], lam=2.0)
                score = x[test] @ beta
                order = np.argsort(-score)
                for b, q in enumerate(quotas[:, j]):
                    if score[order[q-1]] == score[order[q]]:
                        raise ValueError("Tied boundary: individual membership is ambiguous")
                    selected[m, b, test[order[:q]]] = True
        for frac, a, b in zip(BUDGETS, *selected):
            assert a.sum() == b.sum() == round(frac * len(ix))
            out.writerow([endpoint, round(100 * frac), a.sum(), (a & b).sum(),
                          *(int(y[mask].sum()) for mask in (a, b, a & b, b & ~a, a & ~b))])


if __name__ == "__main__":
    main()
