import numpy as np
import pandas as pd

from interview_analysis.analysis.stats import bh_fdr, holm, lmm_random_intercept, perm_within


def _within_data(effect: float, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(20):
        base = rng.normal(0, 1)
        for _ in range(10):
            level = rng.choice(["a", "b"])
            rows.append(
                {
                    "participant": p,
                    "level": level,
                    "y": base + (effect if level == "a" else 0) + rng.normal(0, 0.5),
                }
            )
    return pd.DataFrame(rows)


def test_perm_within_detects_effect_and_not_noise():
    rng = np.random.default_rng(1)
    assert (
        perm_within(_within_data(1.0), "y", "level", ["a", "b"], rng, n_perm=500)["p_global"] < 0.01
    )
    assert (
        perm_within(_within_data(0.0, seed=3), "y", "level", ["a", "b"], rng, n_perm=500)[
            "p_global"
        ]
        > 0.05
    )


def test_lmm_recovers_slope():
    rng = np.random.default_rng(2)
    rows = [
        (g, x := rng.normal(), 1 + 0.5 * x + u + rng.normal(0, 0.3))
        for g in range(30)
        for u in [rng.normal(0, 1)]
        for _ in range(15)
    ]
    df = pd.DataFrame(rows, columns=["participant", "x", "y"])
    coef = lmm_random_intercept(df, "y", ["x"])["table"].loc["x", "coef"]
    assert abs(coef - 0.5) < 0.05


def test_multiple_comparison_corrections():
    p = np.array([0.01, 0.04, 0.03, 0.5])
    assert np.all(bh_fdr(p) >= p) and np.all(holm(p) >= bh_fdr(p) - 1e-12)
