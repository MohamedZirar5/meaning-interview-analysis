"""Statistics for within-participant designs.

- `perm_within` / `perm_contingency_within`: permutation tests that shuffle labels *within* each
participant, so every
  person keeps their own answers and their own number of events per level.
- `lmm_random_intercept`: linear mixed model with a random intercept per participant (ML fit) and
cluster-robust
  standard errors (robust to participant-specific slopes). Validated on simulations (true effects
  recovered,
  95 % CI coverage ~93 % with 30 participants).
- Multiple comparisons (BH-FDR, Holm), effect sizes, JZS Bayes factor, TOST equivalence, minimal
detectable effect.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import integrate, optimize, stats


def bh_fdr(p) -> np.ndarray:
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    m = ok.sum()
    if m:
        pv = p[ok]
        order = np.argsort(pv)
        adj = np.minimum.accumulate((pv[order] * m / np.arange(1, m + 1))[::-1])[::-1]
        tmp = np.empty(m)
        tmp[order] = np.clip(adj, 0, 1)
        out[ok] = tmp
    return out


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    adj = np.empty_like(p)
    running = 0.0
    for k, i in enumerate(np.argsort(p)):
        running = max(running, (len(p) - k) * p[i])
        adj[i] = min(1.0, running)
    return adj


def hedges_g(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    sp = np.sqrt(
        ((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2)
    )
    return (
        0.0
        if sp == 0
        else float((a.mean() - b.mean()) / sp * (1 - 3 / (4 * (len(a) + len(b)) - 9)))
    )


def bootstrap_ci(
    x: np.ndarray, rng: np.random.Generator, n_boot: int = 5000
) -> tuple[float, float]:
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def jzs_bf10_paired(t: float, n: int, r: float = 0.707) -> float:
    """JZS Bayes factor for a paired / one-sample t-test (Rouder et al., 2009)."""
    nu = n - 1

    def integrand(g: float) -> float:
        return (
            (1 + n * g * r**2) ** -0.5
            * (1 + t**2 / ((1 + n * g * r**2) * nu)) ** (-(nu + 1) / 2)
            * (2 * np.pi) ** -0.5
            * g**-1.5
            * np.exp(-1 / (2 * g))
        )

    return float(integrate.quad(integrand, 0, np.inf)[0] / (1 + t**2 / nu) ** (-(nu + 1) / 2))


def tost_paired(d: np.ndarray, bound_dz: float = 0.4) -> float:
    """Two one-sided tests: p < .05 means the mean difference lies within ±bound_dz SDs."""
    n, sd = len(d), d.std(ddof=1)
    se, b = sd / np.sqrt(n), bound_dz * sd
    return float(
        max(stats.t.sf((d.mean() + b) / se, n - 1), stats.t.cdf((d.mean() - b) / se, n - 1))
    )


def mde_dz(n: int, power: float = 0.80) -> float:
    """Smallest dz detectable with the given power (two-sided paired t-test, alpha = .05)."""
    tc = stats.t.ppf(0.975, n - 1)

    def pw(dz: float) -> float:
        v = stats.nct.sf(tc, n - 1, dz * np.sqrt(n)) + stats.nct.cdf(-tc, n - 1, dz * np.sqrt(n))
        return v if np.isfinite(v) else stats.norm.sf(tc - dz * np.sqrt(n))

    try:
        return float(optimize.brentq(lambda dz: pw(dz) - power, 1e-3, 3))
    except ValueError:
        return float((stats.norm.ppf(0.975) + stats.norm.ppf(power)) / np.sqrt(n))


def perm_within(
    data: pd.DataFrame,
    value: str,
    factor: str,
    levels: list,
    rng: np.random.Generator,
    n_perm: int = 5000,
    group: str = "participant",
) -> dict[str, Any]:
    """Within-participant permutation test of `factor` on `value`.

    Values are centred on each participant's mean; labels are shuffled within participants.
    Returns the global p,
    the centred mean of each level and Holm-corrected pairwise contrasts (`diff` = mean(a) -
    mean(b)).
    """
    d = data[data[factor].isin(levels)].dropna(subset=[value]).copy()
    d = d[d.groupby(group)[factor].transform("nunique") >= 2]
    y = (d[value] - d.groupby(group)[value].transform("mean")).to_numpy(float)
    lab = d[factor].to_numpy()
    blocks = [np.where(d[group].to_numpy() == g)[0] for g in d[group].unique()]

    def between_ss(lb):
        return sum((lb == v).sum() * y[lb == v].mean() ** 2 for v in levels if (lb == v).any())

    def shuffle(lb):
        out = lb.copy()
        for ix in blocks:
            out[ix] = rng.permutation(out[ix])
        return out

    observed = between_ss(lab)
    null = np.array([between_ss(shuffle(lab)) for _ in range(n_perm)])
    res: dict[str, Any] = {
        "n_events": len(d),
        "n_participants": len(blocks),
        "p_global": (np.sum(null >= observed) + 1) / (n_perm + 1),
        "means": {v: float(y[lab == v].mean()) for v in levels if (lab == v).any()},
        "n": {v: int((lab == v).sum()) for v in levels},
        "pairs": [],
    }
    for i, a in enumerate(levels):
        for b in levels[i + 1 :]:
            dd = d[d[factor].isin([a, b])]
            dd = dd[dd.groupby(group)[factor].transform("nunique") == 2]
            if dd[group].nunique() < 5:
                continue
            yy = (dd[value] - dd.groupby(group)[value].transform("mean")).to_numpy(float)
            ll = dd[factor].to_numpy()
            bl = [np.where(dd[group].to_numpy() == g)[0] for g in dd[group].unique()]
            diff = yy[ll == a].mean() - yy[ll == b].mean()
            null_d = np.empty(n_perm // 2)
            for k in range(len(null_d)):
                lp = ll.copy()
                for ix in bl:
                    lp[ix] = rng.permutation(lp[ix])
                null_d[k] = yy[lp == a].mean() - yy[lp == b].mean()
            res["pairs"].append(
                {
                    "a": a,
                    "b": b,
                    "n_participants": len(bl),
                    "diff": float(diff),
                    "p": (np.sum(np.abs(null_d) >= abs(diff)) + 1) / (len(null_d) + 1),
                }
            )
    for pair, adj in zip(res["pairs"], holm([q["p"] for q in res["pairs"]]), strict=True):
        pair["p_holm"] = float(adj)
    return res


def perm_contingency_within(
    data: pd.DataFrame,
    row: str,
    col: str,
    row_levels: list,
    col_levels: list,
    rng: np.random.Generator,
    n_perm: int = 5000,
    group: str = "participant",
) -> dict[str, Any]:
    """Chi-square association of two labels; null from shuffling `row` within participants."""
    d = data[data[row].isin(row_levels) & data[col].isin(col_levels)]
    ri = pd.Categorical(d[row], categories=row_levels).codes
    ci = pd.Categorical(d[col], categories=col_levels).codes
    blocks = [np.where(d[group].to_numpy() == g)[0] for g in d[group].unique()]

    def table(r):
        t = np.zeros((len(row_levels), len(col_levels)))
        np.add.at(t, (r, ci), 1)
        return t

    def chi2(t):
        t = t[:, t.sum(axis=0) > 0]
        e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / t.sum()
        return float(((t - e) ** 2 / np.where(e == 0, 1, e)).sum())

    observed = chi2(table(ri))
    null = np.empty(n_perm)
    for k in range(n_perm):
        rp = ri.copy()
        for ix in blocks:
            rp[ix] = rng.permutation(rp[ix])
        null[k] = chi2(table(rp))
    counts = pd.DataFrame(table(ri), index=row_levels, columns=col_levels).astype(int)
    expected = np.outer(counts.sum(1), counts.sum(0)) / counts.to_numpy().sum()
    resid = (counts.to_numpy() - expected) / np.sqrt(np.where(expected == 0, 1, expected))
    return {
        "counts": counts,
        "proportions": counts.div(counts.sum(1), axis=0),
        "chi2": observed,
        "p": (np.sum(null >= observed) + 1) / (n_perm + 1),
        "std_residuals": pd.DataFrame(resid, index=row_levels, columns=col_levels),
    }


def lmm_random_intercept(
    data: pd.DataFrame, y: str, x_cols: list[str], group: str = "participant"
) -> dict[str, Any]:
    """y = X b + u_group + e, ML fit.

    Returns coefficients with cluster-robust SEs, the log-likelihood and the variance components.
    """
    d = data.dropna(subset=[y] + x_cols)
    X = np.c_[np.ones(len(d)), d[x_cols].to_numpy(float)]
    Y = d[y].to_numpy(float)
    blocks = [np.where(d[group].to_numpy() == g)[0] for g in d[group].unique()]
    n = len(Y)

    def fit(log_ratio: float):
        t = np.exp(log_ratio)  # tau2 / sigma2
        A = np.zeros((X.shape[1], X.shape[1]))
        b = np.zeros(X.shape[1])
        logdet = 0.0
        for ix in blocks:
            Xj, Yj, nj = X[ix], Y[ix], len(ix)
            w, sx = t / (1 + nj * t), Xj.sum(0)
            A += Xj.T @ Xj - w * np.outer(sx, sx)
            b += Xj.T @ Yj - w * sx * Yj.sum()
            logdet += np.log(1 + nj * t)
        beta = np.linalg.solve(A, b)
        rss = sum(
            (r := Y[ix] - X[ix] @ beta) @ r - t / (1 + len(ix) * t) * r.sum() ** 2 for ix in blocks
        )
        s2 = rss / n
        return beta, A, s2, -0.5 * (n * np.log(2 * np.pi * s2) + logdet + n), t

    opt = optimize.minimize_scalar(lambda lr: -fit(lr)[3], bounds=(-12, 6), method="bounded")
    beta, A, s2, loglik, t = fit(opt.x)
    A_inv = np.linalg.inv(A)
    meat = np.zeros_like(A)
    for ix in blocks:
        Xj, r = X[ix], Y[ix] - X[ix] @ beta
        s = Xj.T @ r - t / (1 + len(ix) * t) * Xj.sum(0) * r.sum()
        meat += np.outer(s, s)
    cov = A_inv @ meat @ A_inv * len(blocks) / (len(blocks) - 1)
    se = np.sqrt(np.diag(cov))
    table = pd.DataFrame(
        {
            "coef": beta,
            "se_robust": se,
            "lo": beta - 1.96 * se,
            "hi": beta + 1.96 * se,
            "p": 2 * stats.norm.sf(np.abs(beta / se)),
        },
        index=["Intercept"] + x_cols,
    )
    return {
        "table": table,
        "loglik": float(loglik),
        "sigma2": float(s2),
        "tau2": float(t * s2),
        "n": n,
        "groups": len(blocks),
    }


def likelihood_ratio_test(full: dict[str, Any], reduced: dict[str, Any], df: int) -> float:
    return float(stats.chi2.sf(2 * (full["loglik"] - reduced["loglik"]), df))
