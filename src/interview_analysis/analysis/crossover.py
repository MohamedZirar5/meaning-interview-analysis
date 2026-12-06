"""Condition comparisons for 2x2 crossover designs (two conditions, two sessions per participant).

For each participant, d = value(session 1) - value(session 2):
- condition effect (cond_a - cond_b, order-corrected) = (mean d[cond_a first] - mean d[cond_b
first]) / 2
- period effect (session 1 - session 2)               = (mean d[cond_a first] + mean d[cond_b
first]) / 2
- sequence effect: mean of both sessions compared between sequence groups (confounded with carry-
over)
- first session only: cond_a vs cond_b between participants, free of any order effect
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .stats import bh_fdr, bootstrap_ci, hedges_g


def paired_condition_tests(
    df: pd.DataFrame, metrics: list[str], cond_a: str, cond_b: str, rng: np.random.Generator
) -> pd.DataFrame:
    """Paired cond_a - cond_b tests per interview metric (Wilcoxon, dz, bootstrap CI, FDR)."""
    wide = df.pivot_table(index="participant", columns="condition", values=metrics)
    rows = []
    for m in metrics:
        sub = wide[m].dropna() if m in wide.columns.get_level_values(0) else pd.DataFrame()
        if len(sub) < 6:
            continue
        d = (sub[cond_a] - sub[cond_b]).to_numpy()
        lo, hi = bootstrap_ci(d, rng)
        rows.append(
            {
                "metric": m,
                "n_pairs": len(d),
                f"mean_{cond_a}": sub[cond_a].mean(),
                f"mean_{cond_b}": sub[cond_b].mean(),
                "mean_diff": d.mean(),
                "ci_lo": lo,
                "ci_hi": hi,
                "dz": d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else 0.0,
                "p_wilcoxon": stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0,
            }
        )
    out = pd.DataFrame(rows)
    out["p_fdr"] = bh_fdr(out["p_wilcoxon"])
    return out


def crossover_decomposition(df: pd.DataFrame, feature: str, cond_a: str) -> dict[str, Any] | None:
    """Decompose one interview-level feature.

    `df` needs the columns participant, order (session 1/2), condition and the feature.
    """
    first = df[df["order"] == 1].set_index("participant")["condition"].rename("first")
    w = df.pivot_table(index="participant", columns="order", values=feature).join(first).dropna()
    a_first, b_first = w[w["first"] == cond_a], w[w["first"] != cond_a]
    if len(a_first) < 4 or len(b_first) < 4:
        return None
    d_a, d_b = (a_first[1] - a_first[2]).to_numpy(), (b_first[1] - b_first[2]).to_numpy()
    n1, n2 = len(d_a), len(d_b)
    sp2 = ((n1 - 1) * d_a.var(ddof=1) + (n2 - 1) * d_b.var(ddof=1)) / (n1 + n2 - 2)
    se = 0.5 * np.sqrt(sp2 * (1 / n1 + 1 / n2))
    period = (d_a.mean() + d_b.mean()) / 2
    return {
        "feature": feature,
        "n_a_first": n1,
        "n_b_first": n2,
        "condition_effect": (d_a.mean() - d_b.mean()) / 2,
        "g_condition": hedges_g(d_a, d_b),
        "p_condition": stats.ttest_ind(d_a, d_b, equal_var=False).pvalue,
        "period_effect": period,
        "p_period": 2 * stats.t.sf(abs(period / se), n1 + n2 - 2) if se > 0 else 1.0,
        "g_sequence": hedges_g((a_first[1] + a_first[2]) / 2, (b_first[1] + b_first[2]) / 2),
        "p_sequence": stats.ttest_ind(
            a_first[1] + a_first[2], b_first[1] + b_first[2], equal_var=False
        ).pvalue,
        "g_first_session": hedges_g(a_first[1], b_first[1]),
        "p_first_session": stats.mannwhitneyu(a_first[1], b_first[1]).pvalue,
    }


def crossover_table(df: pd.DataFrame, features: list[str], cond_a: str) -> pd.DataFrame:
    """Crossover decomposition of many features with BH-FDR within each family of tests."""
    out = pd.DataFrame([r for f in features if (r := crossover_decomposition(df, f, cond_a))])
    for fam in ["condition", "period", "sequence", "first_session"]:
        out[f"fdr_{fam}"] = bh_fdr(out[f"p_{fam}"])
    return out
