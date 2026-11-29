"""Compare answers to the same question across conditions, inside each participant.

For each participant and pair of conditions (a, b): every interviewer turn with a
question in a is matched to its most similar question in b (MiniLM cosine, mutual best
match, cos >= THRESH). The answer = the participant turn right after the question.
Then for each feature: per participant mean of (answer_a - answer_b) over matched
pairs, t-test / Wilcoxon across participants.

Also a "grid" version for sync_async: cluster all questions into K grid questions,
compare per cluster (lots of tests -> FDR).
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans

from common import CACHE, dz
from e02_lexical import MARKERS

THRESH = 0.6
FEATURES = ['speech:score', 'tweet:valence', 'emo7:intensity', 'emo7:fear', 'emo7:joy', 'emo7:surprise',
            'log_words', 'lex:body', 'lex:visual', 'lex:hedge', 'lex:as_if']


def answers(study):
    all_turns = pd.read_pickle(CACHE / f'{study}_all_turns.pkl').sort_values(['recording', 'start']).reset_index(drop=True)
    iv = pd.read_pickle(CACHE / f'{study}_interviewer_turns.pkl')
    iv_emb = np.load(CACHE / f'{study}_interviewer_minilm.npy')
    iv['emb_idx'] = np.arange(len(iv))
    pt = pd.read_pickle(CACHE / f'{study}_turns_scores.pkl')
    pt['emo7:intensity'] = 1 - pt['emo7:neutral']
    pt['log_words'] = np.log1p(pt['n_words'])
    low = pt['text'].str.lower()
    for k in ['body', 'visual', 'hedge', 'as_if']:
        pt[f'lex:{k}'] = low.str.count(MARKERS[k]) / pt['n_words'].clip(lower=1) * 100

    # question turn -> next participant turn in the same recording
    nxt = all_turns.groupby('recording').shift(-1)
    pairs = all_turns[(all_turns['role'] == 'interviewer') & (nxt['role'] == 'participant') & all_turns['text'].str.contains(r'\?')]
    q = pairs[['recording', 'start']].assign(answer_start=nxt.loc[pairs.index, 'start'])
    q = q.merge(iv[['recording', 'start', 'emb_idx', 'participant', 'condition']], on=['recording', 'start'])
    q = q.merge(pt[['recording', 'start'] + FEATURES].rename(columns={'start': 'answer_start'}), on=['recording', 'answer_start'])
    return q, iv_emb


def matched_pairs(q, emb, a, b):
    rows = []
    for p, g in q.groupby('participant'):
        ga, gb = g[g['condition'] == a], g[g['condition'] == b]
        if len(ga) == 0 or len(gb) == 0:
            continue
        S = emb[ga['emb_idx']] @ emb[gb['emb_idx']].T
        best_b, best_a = S.argmax(1), S.argmax(0)
        for i, j in enumerate(best_b):
            if best_a[j] == i and S[i, j] >= THRESH:
                r = {'participant': p, 'sim': S[i, j]}
                for f in FEATURES:
                    r[f] = ga.iloc[i][f] - gb.iloc[j][f]
                rows.append(r)
    return pd.DataFrame(rows)


def main():
    out = []
    for study, contrasts in [('sync_async', [('sync', 'async')]),
                             ('out_of_body', [('transverse', 'vestibular'), ('transverse', 'transverse_static'), ('transverse', 'sagittal')])]:
        q, emb = answers(study)
        print(study, 'question -> answer pairs:', len(q))
        for a, b in contrasts:
            m = matched_pairs(q, emb, a, b)
            if m.empty:
                continue
            per_p = m.groupby('participant')[FEATURES].mean()
            print(f'  {a} - {b}: {len(m)} matched questions, {len(per_p)} participants, median {m.groupby("participant").size().median():.0f} per participant')
            for f in FEATURES:
                d = per_p[f].dropna()
                if len(d) < 5:
                    continue
                out.append({'study': study, 'family': 'per_question', 'feature': f, 'contrast': f'{a} - {b}', 'n': len(d),
                            'pairs': len(m), 'mean_diff': d.mean(), 'dz': dz(d), 'p_main': stats.ttest_1samp(d, 0).pvalue,
                            'p_w': stats.wilcoxon(d).pvalue})

    # grid questions for sync_async: cluster questions, compare inside each cluster
    q, emb = answers('sync_async')
    km = KMeans(n_clusters=12, n_init=10, random_state=0).fit(emb[q['emb_idx']])
    q['grid'] = km.labels_
    iv = pd.read_pickle(CACHE / 'sync_async_interviewer_turns.pkl')
    for k in range(12):
        g = q[q['grid'] == k]
        w = g.groupby(['participant', 'condition'])[['speech:score', 'emo7:intensity', 'log_words']].mean().unstack('condition').dropna()
        if len(w) < 8:
            continue
        # a short label = the most central question of the cluster (first words only)
        c = km.cluster_centers_[k]
        central = iv.iloc[g['emb_idx'].iloc[np.argmax(emb[g['emb_idx']] @ c)]]['text'][:60]
        for f in ['speech:score', 'emo7:intensity', 'log_words']:
            d = w[(f, 'sync')] - w[(f, 'async')]
            out.append({'study': 'sync_async', 'family': 'grid_question', 'feature': f'{f} | q{k}: {central}',
                        'contrast': 'sync - async', 'n': len(d), 'pairs': len(g), 'mean_diff': d.mean(), 'dz': dz(d),
                        'p_main': stats.ttest_1samp(d, 0).pvalue, 'p_w': stats.wilcoxon(d).pvalue})

    r = pd.DataFrame(out)
    for fam, idx in r.groupby(['study', 'family']).groups.items():
        p = r.loc[idx, 'p_main'].to_numpy()
        o = np.argsort(p)
        qv = np.minimum.accumulate((p[o] * len(p) / (np.arange(len(p)) + 1))[::-1])[::-1]
        qq = np.empty_like(qv)
        qq[o] = np.minimum(qv, 1)
        r.loc[idx, 'q_fdr_family'] = qq
    r.to_csv(CACHE / 'e05_per_question.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_rows', 300, 'display.max_colwidth', 70):
        print(r.sort_values(['study', 'family', 'p_main'])[['study', 'family', 'feature', 'contrast', 'n', 'pairs', 'mean_diff', 'dz', 'p_main', 'q_fdr_family']].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
