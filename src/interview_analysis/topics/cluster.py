"""Stage 2a-2b: embed the units and group similar ones into clusters.

We embed "label: description" of each unit (not the quote: spoken language is full of
"uh, like, you know"), then use agglomerative clustering with a distance threshold, so
the number of clusters is not fixed in advance. A cluster is a topic candidate only if
enough different participants talk about it: one person's quirk is not a topic.
"""

from __future__ import annotations

import numpy as np

SWEEP = [0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9]


def ollama_embedder(model, prefix="", host=None):
    """Returns a function texts -> vectors, using a local Ollama model."""
    import ollama

    client = ollama.Client(host=host)

    def embed(texts):
        vectors = []
        for i in range(0, len(texts), 64):
            batch = [prefix + t for t in texts[i:i + 64]]
            vectors += client.embed(model=model, input=batch).embeddings
        return vectors

    return embed


def embed_units(units, embed, cache_path):
    """One vector per unit. Vectors are cached on disk, so a rerun only embeds new texts."""
    texts = [f"{u['label'].strip()}: {u['description'].strip()}" for u in units]
    cache = {}
    if cache_path.exists():
        saved = np.load(cache_path)
        cache = dict(zip(saved["texts"].tolist(), saved["vectors"]))
    new = sorted(set(texts) - set(cache))
    if new:
        print(f"embedding {len(new)} new texts ({len(texts) - len(new)} from cache)")
        for text, vector in zip(new, embed(new)):
            cache[text] = np.array(vector, dtype=np.float32)
        np.savez(cache_path, texts=np.array(list(cache)), vectors=np.stack(list(cache.values())))

    x = np.stack([cache[t] for t in texts])
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    # Centering: all units talk about the same experience, so they all look alike
    # (mean cosine similarity ~0.7 on the pilot) and everything ends up in one cluster.
    # Removing the average vector keeps only what makes each unit different.
    x = x - x.mean(axis=0)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def make_clusters(x, units, threshold, min_participants, min_units):
    """Cluster and describe each cluster. Candidates first, then by size."""
    from sklearn.cluster import AgglomerativeClustering

    labels = AgglomerativeClustering(n_clusters=None, distance_threshold=threshold,
                                     metric="cosine", linkage="average").fit_predict(x)
    clusters = []
    for label in set(labels):
        idx = np.where(labels == label)[0]
        centre = x[idx].mean(axis=0)
        closeness = x[idx] @ centre / np.linalg.norm(centre)
        idx = idx[np.argsort(-closeness)]  # closest to the centre first
        n_participants = len({units[i]["participant"] for i in idx})
        clusters.append({
            "unit_ids": [units[i]["unit_id"] for i in idx],
            "n_units": len(idx),
            "n_participants": n_participants,
            "n_interviews": len({units[i]["interview_id"] for i in idx}),
            "cohesion": round(float(closeness.mean()), 3),
            "candidate": n_participants >= min_participants and len(idx) >= min_units,
        })
    clusters.sort(key=lambda c: (not c["candidate"], -c["n_units"]))
    for i, c in enumerate(clusters):
        c["cluster_id"] = f"c{i:03d}"
    return clusters


def sweep(x, units, min_participants, min_units, thresholds=SWEEP):
    """Table of counts for several thresholds, to help choose one. No text."""
    lines = ["threshold  clusters  candidates  units_in_candidates  largest  singletons"]
    for t in thresholds:
        clusters = make_clusters(x, units, t, min_participants, min_units)
        cand = [c for c in clusters if c["candidate"]]
        covered = 100 * sum(c["n_units"] for c in cand) / len(units)
        largest = max(c["n_units"] for c in clusters)
        singletons = sum(c["n_units"] == 1 for c in clusters)
        lines.append(f"{t:>9}  {len(clusters):>8}  {len(cand):>10}  {covered:>18.0f}%"
                     f"  {largest:>7}  {singletons:>10}")
    return "\n".join(lines)
