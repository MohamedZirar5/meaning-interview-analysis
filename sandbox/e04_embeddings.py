"""Within participant embedding contrasts + leave-one-participant-out decoding.

For a pair of conditions a/b, each participant gives one difference vector
d = mean emb(a) - mean emb(b). A direction learned on the other participants is
tested on the held-out one: correct if w.d > 0. Chance = 50%, p from flipping the
sign of each d at random (= swapping the labels inside each participant).

Two learners: nearest centroid (w = mean of the training d) and L2 logistic
regression on +d / -d. Positive control for sync_async: session order (1st vs 2nd),
which is known to show up in the topics.

Also: how much more similar are two interviews of the same person than two
interviews of the same condition (people vs condition).
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from common import CACHE

RNG = np.random.default_rng(0)
N_PERM = 2000


def block_means(df, emb, key):
    """mean embedding per participant x key (renormalised)."""
    out = {}
    for (p, k), idx in df.groupby(['participant', key]).groups.items():
        v = emb[idx].mean(0)
        out[(p, k)] = v / np.linalg.norm(v)
    return out


def diffs(means, a, b):
    ps = sorted({p for p, _ in means})
    keep = [p for p in ps if (p, a) in means and (p, b) in means]
    return keep, np.stack([means[(p, a)] - means[(p, b)] for p in keep]) if keep else None


def lopo_centroid(D):
    total = D.sum(0)
    return np.array([(total - D[i]) @ D[i] > 0 for i in range(len(D))]).mean()


def lopo_logistic(D, C=1.0):
    hits = []
    for i in range(len(D)):
        tr = np.delete(D, i, 0)
        X = np.vstack([tr, -tr])
        y = np.r_[np.ones(len(tr)), np.zeros(len(tr))]
        m = LogisticRegression(C=C, fit_intercept=False, max_iter=2000).fit(X, y)
        hits.append(m.decision_function(D[i:i + 1])[0] > 0)
    return np.mean(hits)


def perm_p(D, fn, observed, n):
    null = []
    for _ in range(n):
        s = RNG.choice([-1, 1], size=len(D))[:, None]
        null.append(fn(D * s))
    null = np.array(null)
    return (1 + (null >= observed).sum()) / (n + 1)


def decode(name, D):
    acc_c = lopo_centroid(D)
    p_c = perm_p(D, lopo_centroid, acc_c, N_PERM)
    acc_l = lopo_logistic(D)
    p_l = perm_p(D, lopo_logistic, acc_l, 200)
    # mean difference direction strength: |mean d| vs what random signs give
    norm = np.linalg.norm(D.mean(0))
    null = np.array([np.linalg.norm((D * RNG.choice([-1, 1], size=len(D))[:, None]).mean(0)) for _ in range(N_PERM)])
    return {'contrast': name, 'n': len(D), 'acc_centroid': acc_c, 'p_centroid': p_c,
            'acc_logistic': acc_l, 'p_logistic': p_l, 'mean_diff_norm_p': (1 + (null >= norm).sum()) / (N_PERM + 1)}


def people_vs_condition(means, conds):
    """cosine similarity: same person / other condition vs other person / same condition."""
    keys = list(means)
    M = np.stack([means[k] for k in keys])
    S = M @ M.T
    same_p, same_c = [], []
    for i, (p1, c1) in enumerate(keys):
        for j, (p2, c2) in enumerate(keys):
            if j <= i or c1 not in conds or c2 not in conds:
                continue
            if p1 == p2 and c1 != c2:
                same_p.append(S[i, j])
            elif p1 != p2 and c1 == c2:
                same_c.append(S[i, j])
    return np.mean(same_p), np.mean(same_c)


def main():
    rows = []
    for study in ['sync_async', 'out_of_body']:
        for unit in ['segments', 'turns']:
            df = pd.read_pickle(CACHE / f'{study}_{unit}_scores.pkl')
            for model in ['minilm', 'mpnet']:
                emb = np.load(CACHE / f'{study}_{unit}_{model}.npy')
                keep = (df['n_words'] >= 4).to_numpy()
                d, e = df[keep].reset_index(drop=True), emb[keep]
                tag = f'{study} | {unit} | {model}'
                if study == 'sync_async':
                    m = block_means(d, e, 'condition')
                    contrasts = [('sync', 'async', m)]
                    mo = block_means(d, e, 'order')
                    contrasts.append((1, 2, mo))
                    sp, sc = people_vs_condition(m, ['sync', 'async'])
                else:
                    m = block_means(d, e, 'condition')
                    mt = block_means(d, e, 'third')
                    contrasts = [('transverse', 'vestibular', m), ('transverse', 'transverse_static', m),
                                 ('transverse', 'sagittal', m), (1, 3, mt)]
                    sp, sc = people_vs_condition(m, ['transverse', 'vestibular'])
                for a, b, mm in contrasts:
                    keep_p, D = diffs(mm, a, b)
                    if D is None or len(D) < 5:
                        continue
                    r = decode(f'{a} - {b}', D)
                    r.update({'setup': tag, 'sim_same_person': sp, 'sim_same_condition': sc})
                    rows.append(r)
                    print(tag, r['contrast'], f"n={r['n']} centroid {r['acc_centroid']:.2f} (p={r['p_centroid']:.3f}) "
                          f"logistic {r['acc_logistic']:.2f} (p={r['p_logistic']:.3f}) |mean d| p={r['mean_diff_norm_p']:.3f}", flush=True)
                print(f'   similarity same person other condition {sp:.3f} vs other person same condition {sc:.3f}')
    pd.DataFrame(rows).to_csv(CACHE / 'e04_embeddings.csv', index=False)


if __name__ == '__main__':
    main()
