"""Survival regression, paired-PSU variance, competing risks, and tie-aware screening metrics."""

import numpy as np
from scipy.special import expit
from scipy.stats import t as student_t
from sklearn.model_selection import GroupKFold


def cox_fit(X: np.ndarray, time: np.ndarray, event: np.ndarray, weights: np.ndarray | None = None, l2: float = 1e-6):
    """Fit Breslow Cox proportional hazards with optional observation weights and small L2 ridge."""
    X = np.asarray(X, dtype=float)
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=float)
    w_obs = np.ones(len(time), dtype=float) if weights is None else np.asarray(weights, dtype=float)
    w_obs = w_obs / w_obs.mean()

    order = np.argsort(time)
    x = X[order]
    y = event[order]
    wo = w_obs[order]
    days, idx, inv = np.unique(time[order], return_index=True, return_inverse=True)
    count = np.bincount(inv, weights=wo * y)

    def rev_cumsum(v):
        return np.cumsum(v[::-1], axis=0)[::-1][idx]

    p = x.shape[1]
    b = np.zeros(p, dtype=float)
    pen = l2 * np.eye(p)
    for _ in range(150):
        r = wo * np.exp(np.clip(x @ b, -20.0, 20.0))
        W = rev_cumsum(r)
        mean = rev_cumsum(r[:, None] * x) / W[:, None]
        diff = x - mean[inv]
        jump = count / W
        cum_jump = np.cumsum(jump)[inv]
        risk = r * cum_jump
        info = (x.T * risk) @ x - (mean.T * count) @ mean + pen
        grad = diff.T @ (wo * y) - pen @ b
        step_dir = np.linalg.solve(info, grad)
        if abs(step_dir).max() < 1e-9:
            break
        step = min(1.0, 2.0 / max(1e-10, abs(x @ step_dir).max()))
        b += step * step_dir
    else:
        raise ValueError("Cox Newton-Raphson did not converge")

    r = wo * np.exp(np.clip(x @ b, -20.0, 20.0))
    W = rev_cumsum(r)
    mean = rev_cumsum(r[:, None] * x) / W[:, None]
    diff = x - mean[inv]
    jump = count / W
    cum_jump = np.cumsum(jump)[inv]
    cum_mean_jump = np.cumsum(mean * jump[:, None], axis=0)[inv]
    score_ord = diff * (wo * y)[:, None] - r[:, None] * (x * cum_jump[:, None] - cum_mean_jump)
    score = np.empty_like(score_ord)
    score[order] = score_ord
    V = np.linalg.inv(info)
    return b, V, score, days, jump


def logistic_l2_fit(X: np.ndarray, y: np.ndarray, weights: np.ndarray | None = None, lam: float = 2.0) -> np.ndarray:
    """Fit penalized L2 logistic regression via Newton-Raphson with unpenalized intercept (column 0)."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    w_obs = np.ones(len(y), dtype=float) if weights is None else np.asarray(weights, dtype=float)
    p = X.shape[1]
    b = np.zeros(p, dtype=float)
    pen = np.full(p, lam, dtype=float)
    pen[0] = 0.0
    for _ in range(40):
        prob = expit(np.clip(X @ b, -30.0, 30.0))
        w = w_obs * np.maximum(prob * (1.0 - prob), 1e-9)
        H = (X.T * w) @ X
        H[np.arange(p), np.arange(p)] += pen
        g = X.T @ (w_obs * (prob - y)) + pen * b
        step = np.linalg.solve(H, g)
        b -= step
        if abs(step).max() < 1e-8:
            break
    else:
        raise ValueError("Logistic Newton-Raphson did not converge")
    return b


def logistic_influence(X: np.ndarray, y: np.ndarray, weights: np.ndarray | None = None, l2: float = 1e-6):
    """Fit weighted logistic regression with tiny L2 stability and return (beta, per-row influence)."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    w_obs = np.ones(len(y), dtype=float) if weights is None else np.asarray(weights, dtype=float)
    w_obs = w_obs / w_obs.mean()
    X1 = np.c_[np.ones(len(y)), X]
    p = X1.shape[1]
    pen = np.diag([0.0] + [l2] * (p - 1))
    b = np.zeros(p, dtype=float)
    for _ in range(80):
        prob = expit(np.clip(X1 @ b, -25.0, 25.0))
        w = w_obs * np.maximum(prob * (1.0 - prob), 1e-10)
        info = (X1.T * w) @ X1 + pen
        grad = X1.T @ (w_obs * (y - prob)) - pen @ b
        change = np.linalg.solve(info, grad)
        b += change
        if abs(change).max() < 1e-9:
            break
    else:
        raise ValueError("Logistic influence fit did not converge")
    prob = expit(np.clip(X1 @ b, -25.0, 25.0))
    w = w_obs * np.maximum(prob * (1.0 - prob), 1e-10)
    info = (X1.T * w) @ X1 + pen
    score = X1 * (w_obs * (y - prob))[:, None]
    infl = score @ np.linalg.inv(info)
    return b[1:], infl[:, 1:]


def paired_psu_variance(influence: np.ndarray, psu: np.ndarray, strata_ids: np.ndarray | None = None):
    """Paired-PSU Taylor linearization variance across strata (NHANES II: 32 strata x 2 PSUs, df=32)."""
    psu = np.asarray(psu)
    U = np.asarray(influence, dtype=float)
    if U.ndim == 1:
        U = U[:, None]
    strata = np.unique(psu // 10) if strata_ids is None else np.asarray(strata_ids)
    diffs = np.empty((len(strata), U.shape[1]), dtype=float)
    for idx, s in enumerate(strata):
        u1 = U[psu == 10 * s + 1].sum(0)
        u2 = U[psu == 10 * s + 2].sum(0)
        diffs[idx] = u1 - u2
    se = np.sqrt((diffs**2).sum(0))
    return se, len(strata)


def ratio_ci_from_influence(beta: float, infl_col: np.ndarray, psu: np.ndarray, strata_ids: np.ndarray | None = None):
    """Return (exp(beta), lo95, hi95, p_value) from a single influence column under paired-PSU t-distribution."""
    se_arr, df_s = paired_psu_variance(infl_col[:, None], psu, strata_ids=strata_ids)
    se = float(se_arr[0])
    crit = float(student_t.ppf(0.975, df_s))
    p_val = float(2.0 * student_t.sf(abs(beta) / max(se, 1e-12), df_s))
    return float(np.exp(beta)), float(np.exp(beta - crit * se)), float(np.exp(beta + crit * se)), p_val


def hr_per_sd(df, cols: list[str], event_col: str, term_idx: int = -1, weighted: bool = False, strata_ids=None):
    """Hazard ratio per 1 SD of cols[term_idx] with paired-PSU Taylor variance."""
    X = df[cols].to_numpy(dtype=float)
    X = (X - X.mean(0)) / np.maximum(X.std(0), 1e-12)
    w = df["weight"].to_numpy(dtype=float) if weighted else None
    b, V, score, _, _ = cox_fit(X, df["days"].to_numpy(float), df[event_col].to_numpy(float), weights=w)
    infl = score @ V
    return ratio_ci_from_influence(float(b[term_idx]), infl[:, term_idx], df["psu"].to_numpy(), strata_ids=strata_ids)


def c_index(score: np.ndarray, event: np.ndarray, time: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Weighted Harrell's C-index with exact 0.5 credit for score ties."""
    score = np.asarray(score, dtype=float)
    event = np.asarray(event, dtype=float) > 0
    time = np.asarray(time, dtype=float)
    w = np.ones(len(score), dtype=float) if weights is None else np.asarray(weights, dtype=float)

    ev_idx = np.flatnonzero(event & (w > 0))
    if not len(ev_idx):
        return float("nan")
    num = 0.0
    den = 0.0
    for i in ev_idx:
        later = (time > time[i]) & (w > 0)
        if not np.any(later):
            continue
        wj = w[later]
        wi = w[i]
        den += wi * wj.sum()
        num += wi * float(wj @ ((score[i] > score[later]) + 0.5 * (score[i] == score[later])))
    return float(num / den)


def fold_quotas(folds: np.ndarray, rates: np.ndarray) -> np.ndarray:
    """Allocate integer alert quotas per fold via Hamilton largest-remainder rounding."""
    counts = np.bincount(folds, minlength=5)
    total = np.round(counts.sum() * rates).astype(int)
    raw = np.outer(rates, counts)
    q = np.floor(raw).astype(int)
    rem = raw - q
    for r in range(len(rates)):
        need = int(total[r] - q[r].sum())
        if need > 0:
            order = np.lexsort((np.arange(5), -rem[r]))
            q[r, order[:need]] += 1
    return q


def tie_averaged_hits(score: np.ndarray, outcome: np.ndarray, quotas: np.ndarray | float, weights: np.ndarray | None = None) -> np.ndarray:
    """Expected outcome sum within top `quotas` alerts under uniform random tie-breaking.

    Works for both integer and weighted/duplicated observations without arbitrary index order.
    """
    score = np.asarray(score, dtype=float)
    outcome = np.asarray(outcome, dtype=float)
    w = np.ones(len(score), dtype=float) if weights is None else np.asarray(weights, dtype=float)
    keep = w > 0
    score = score[keep]
    outcome = outcome[keep]
    w = w[keep]
    _, inv = np.unique(-score, return_inverse=True)
    cum_alerts = np.r_[0.0, np.bincount(inv, weights=w).cumsum()]
    cum_hits = np.r_[0.0, np.bincount(inv, weights=w * outcome).cumsum()]
    return np.interp(quotas, cum_alerts, cum_hits)


def crossfit_competing_risk(df, cols: list[str], event_col: str, n_splits: int = 5, fold_features=None) -> np.ndarray:
    """5-fold PSU-grouped Cox cross-fitting with cause-specific competing-risk 10-year incidence."""
    x_base = df[cols].to_numpy(dtype=float)
    psu = df["psu"].to_numpy()
    time = df["days"].to_numpy(dtype=float)
    death = df["death"].to_numpy(dtype=float)
    ev = df[event_col].to_numpy(dtype=float)
    is_total = np.array_equal(ev, death)

    pred = np.zeros((len(df), 3), dtype=float)  # [lp, risk5, risk10]
    for j, (tr, te) in enumerate(GroupKFold(n_splits).split(x_base, death, psu)):
        x = x_base if fold_features is None else fold_features[j]
        mu = x[tr].mean(0)
        sd = np.maximum(x[tr].std(0), 1e-8)
        Xtr = (x[tr] - mu) / sd
        Xte = (x[te] - mu) / sd
        if is_total:
            b, _, _, days, jump = cox_fit(Xtr, time[tr], death[tr])
            lp = Xte @ b
            pred[te, 0] = lp
            m10 = days <= 3652
            h = np.exp(np.clip(lp[:, None], -20.0, 20.0)) * jump[m10]
            d10 = days[m10]
            pred[te, 1] = -np.expm1(-h[:, d10 <= 1826].sum(1))
            pred[te, 2] = -np.expm1(-h.sum(1))
        else:
            comp = np.maximum(death - ev, 0.0)
            b1, _, _, d1, j1 = cox_fit(Xtr, time[tr], ev[tr])
            b2, _, _, d2, j2 = cox_fit(Xtr, time[tr], comp[tr])
            all_d = np.union1d(d1[d1 <= 3652], d2[d2 <= 3652])
            h1_base = np.zeros(len(all_d))
            h2_base = np.zeros(len(all_d))
            m1 = d1 <= 3652
            m2 = d2 <= 3652
            h1_base[np.searchsorted(all_d, d1[m1])] = j1[m1]
            h2_base[np.searchsorted(all_d, d2[m2])] = j2[m2]
            lp1 = Xte @ b1
            lp2 = Xte @ b2
            pred[te, 0] = lp1
            h1 = np.exp(np.clip(lp1[:, None], -20.0, 20.0)) * h1_base[None, :]
            h2 = np.exp(np.clip(lp2[:, None], -20.0, 20.0)) * h2_base[None, :]
            tot = h1 + h2
            surv_prev = np.exp(-np.cumsum(tot, axis=1) + tot)
            inc = surv_prev * (-np.expm1(-tot)) * h1 / np.maximum(tot, 1e-20)
            pred[te, 1] = inc[:, all_d <= 1826].sum(1)
            pred[te, 2] = inc.sum(1)
    return pred
