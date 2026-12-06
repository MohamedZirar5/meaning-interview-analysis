"""Experiential themes: cluster participant segments in embedding space and compare theme shares.

Ported from the Week-1 exploration, with one fix: segments come from the participant as
identified by `add_roles` (preprocessing/turns.py). The Week-1 version always took
SPEAKER_01 as the participant, which is the experimenter in about half of the Sync/Async
interviews.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from ..preprocessing.turns import PARTICIPANT, add_metadata
from .stats import bh_fdr


def participant_segments(
    segments: pd.DataFrame, turns: pd.DataFrame, study: dict[str, Any], min_words: int = 6
) -> pd.DataFrame:
    """Participant segments with at least `min_words` words, with interview metadata.

    segments: load_segments(); turns: the output of add_roles (only its recording / speaker / role
    columns are used). Segments are kept rather than whole turns so that long answers do not
    dominate a theme.
    """
    roles = turns[["recording", "speaker", "role"]].drop_duplicates(["recording", "speaker"])
    seg = segments.merge(roles, on=["recording", "speaker"], how="inner")
    seg = seg[seg["role"] == PARTICIPANT]
    seg = add_metadata(seg, study).rename(columns={"interview": "interview_id"})
    seg = seg.assign(n_words=seg["text"].str.split().str.len())
    return seg[seg["n_words"] >= min_words].reset_index(drop=True)


def embed_texts(texts: list[str], model_name: str = "all-MiniLM-L6-v2") -> np.ndarray:
    """Sentence embeddings (L2-normalised).

    Needs `sentence-transformers` and the model cached locally.
    """
    from sentence_transformers import SentenceTransformer  # heavy import, only when needed

    model = SentenceTransformer(model_name)
    return model.encode(texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)


def cluster_themes(
    embeddings: np.ndarray,
    texts: list[str],
    n_clusters: int = 6,
    extra_stop_words: list[str] | None = None,
    n_keywords: int = 3,
    random_state: int = 42,
) -> dict[str, Any]:
    """K-Means themes, labelled by their most discriminative TF-IDF terms (cluster vs rest)."""
    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
    labels = kmeans.fit_predict(embeddings)
    stop_words = list(ENGLISH_STOP_WORDS.union(extra_stop_words or []))
    vec = TfidfVectorizer(stop_words=stop_words, ngram_range=(1, 2), min_df=5, max_df=0.80)
    tfidf = vec.fit_transform(texts)
    terms = np.array(vec.get_feature_names_out())
    names, shares, keywords = {}, {}, {}
    for k in range(n_clusters):
        mask = labels == k
        diff = np.asarray(tfidf[mask].mean(axis=0) - tfidf[~mask].mean(axis=0)).ravel()
        keywords[k] = list(terms[np.argsort(diff)[-8:][::-1]])
        shares[k] = 100.0 * mask.mean()
        names[k] = f"T{k}: {', '.join(keywords[k][:n_keywords])} ({shares[k]:.1f}%)"
    return {
        "labels": labels,
        "names": names,
        "shares": shares,
        "keywords": keywords,
        "kmeans": kmeans,
    }


def theme_proportions(segments: pd.DataFrame, labels: np.ndarray, n_clusters: int) -> pd.DataFrame:
    """Share (%) of each theme in each interview, with interview metadata."""
    counts = pd.crosstab(segments["interview_id"], labels).reindex(
        columns=range(n_clusters), fill_value=0
    )
    props = 100.0 * counts.div(counts.sum(axis=1), axis=0)
    meta = segments.drop_duplicates("interview_id")[
        ["interview_id", "participant", "order", "condition"]
    ]
    return meta.merge(props, left_on="interview_id", right_index=True, how="left").fillna(0.0)


def paired_theme_tests(
    props: pd.DataFrame, factor: str, a: Any, b: Any, n_clusters: int
) -> pd.DataFrame:
    """Within-participant a - b difference in theme share (Wilcoxon, BH-FDR over themes).

    factor: "condition" or "order".
    """
    wide = props.pivot_table(index="participant", columns=factor, values=list(range(n_clusters)))
    rows = []
    for k in range(n_clusters):
        sub = wide[k].dropna(subset=[a, b])
        d = sub[a] - sub[b]
        rows.append(
            {
                "theme": k,
                "factor": factor,
                "n_pairs": len(d),
                "mean_a": sub[a].mean(),
                "mean_b": sub[b].mean(),
                "mean_diff": d.mean(),
                "sem_diff": d.std(ddof=1) / np.sqrt(len(d)),
                "p": stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0,
            }
        )
    out = pd.DataFrame(rows)
    out["p_fdr"] = bh_fdr(out["p"])
    return out
