"""Order-corrected paired decoding: can one tell which of a participant's two interviews is
condition A?

For each participant u = (x_session1 - x_session2) - period effect, the period effect being
estimated on the
training participants only. The model predicts whether session 1 was condition A. Training is
symmetrised (+u / -u)
without intercept, so a model can neither exploit an unbalanced sequence design nor "the second
interview is shorter".
Leave-one-participant-out. With several models, the p-value is corrected for picking the best one
(max-statistic
permutation null). `order_decoding` is the positive control: the same features must tell session 1
from session 2.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


def default_models(random_state: int = 42) -> dict[str, Callable[[], Any]]:
    return {
        "Logistic L2": lambda: Pipeline(
            [
                ("sc", StandardScaler(with_mean=False)),
                ("m", LogisticRegression(C=0.3, fit_intercept=False, max_iter=5000)),
            ]
        ),
        "Logistic L1": lambda: Pipeline(
            [
                ("sc", StandardScaler(with_mean=False)),
                (
                    "m",
                    LogisticRegression(
                        penalty="l1", solver="liblinear", C=0.3, fit_intercept=False, max_iter=5000
                    ),
                ),
            ]
        ),
        "Linear SVM": lambda: Pipeline(
            [
                ("sc", StandardScaler(with_mean=False)),
                (
                    "m",
                    LinearSVC(
                        C=0.05, fit_intercept=False, max_iter=20000, random_state=random_state
                    ),
                ),
            ]
        ),
        "Random forest": lambda: RandomForestClassifier(
            n_estimators=100, max_depth=3, min_samples_leaf=3, random_state=random_state, n_jobs=1
        ),
    }


def _score(model: Any, X: np.ndarray) -> np.ndarray:
    return (
        model.predict_proba(X)[:, 1]
        if hasattr(model, "predict_proba")
        else 1 / (1 + np.exp(-model.decision_function(X)))
    )


def lopo_order_corrected(D: np.ndarray, y: np.ndarray, make_model: Callable[[], Any]) -> np.ndarray:
    """Leave-one-participant-out probabilities that session 1 is condition A."""
    n = len(D)
    probs = np.zeros(n)
    for i in range(n):
        train = np.delete(np.arange(n), i)
        U = np.nan_to_num(D - np.nanmean(D[train], axis=0))
        model = make_model().fit(np.vstack([U[train], -U[train]]), np.r_[y[train], 1 - y[train]])
        probs[i] = 0.5 * (_score(model, U[i : i + 1])[0] + 1 - _score(model, -U[i : i + 1])[0])
    return probs


def _accuracies(
    D: np.ndarray, y: np.ndarray, models: dict[str, Callable[[], Any]]
) -> dict[str, float]:
    warnings.filterwarnings("ignore")
    return {
        name: float(((lopo_order_corrected(D, y, mk) > 0.5) == y).mean())
        for name, mk in models.items()
    }


def condition_decoding(
    D: np.ndarray,
    y: np.ndarray,
    models: dict[str, Callable[[], Any]],
    n_perm: int = 200,
    seed: int = 42,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Accuracy of each model with uncorrected and max-statistic-corrected permutation p-values."""
    observed = _accuracies(D, y, models)
    seeds = np.random.default_rng(seed).integers(0, 2**31 - 1, size=n_perm)
    null = pd.DataFrame(
        Parallel(n_jobs=n_jobs)(
            delayed(_accuracies)(D, np.random.default_rng(s).permutation(y), models) for s in seeds
        )
    )
    null_max = null.max(axis=1).to_numpy()
    return pd.DataFrame(
        [
            {
                "model": k,
                "accuracy": a,
                "p_uncorrected": (np.sum(null[k] >= a) + 1) / (n_perm + 1),
                "p_corrected": (np.sum(null_max >= a) + 1) / (n_perm + 1),
            }
            for k, a in observed.items()
        ]
    )


def order_decoding(D: np.ndarray, n_perm: int = 200, seed: int = 42) -> tuple[float, float]:
    """Positive control: LOPO accuracy for telling session 1 from session 2 (sign-flip p)."""
    rng = np.random.default_rng(seed)
    make = default_models()["Logistic L2"]

    def acc(M: np.ndarray) -> float:
        n, Mn, ok = len(M), np.nan_to_num(M), 0
        for i in range(n):
            tr = np.delete(np.arange(n), i)
            m = make().fit(np.vstack([Mn[tr], -Mn[tr]]), np.r_[np.ones(len(tr)), np.zeros(len(tr))])
            ok += _score(m, Mn[i : i + 1])[0] > 0.5
        return ok / n

    observed = acc(D)
    null = np.array([acc(D * rng.choice([-1, 1], size=(len(D), 1))) for _ in range(n_perm)])
    return observed, (np.sum(null >= observed) + 1) / (n_perm + 1)
