"""Sentiment variants, emotions, arousal (needs e01 caches)."""

import re

import numpy as np
import pandas as pd

from common import CACHE, RESULTS, run_feature, save_results, show

FILLER_ONLY = r"^(?:\W*(?:yeah|yes|yep|okay|ok|mm-hmm|mhm|mm|uh|um|right|no|sure|exactly|i see|cool|good|nice)\W*)+$"

VAD = pd.read_csv(CACHE / 'nrc' / 'NRC-VAD-Lexicon' / 'NRC-VAD-Lexicon.txt', sep='\t', header=None,
                  names=['word', 'valence', 'arousal', 'dominance'], keep_default_na=False).set_index('word')
# drop near neutral words, they only add noise (the, it, and...)
VAD = VAD[(VAD['valence'] - 0.5).abs().gt(0.15) | (VAD['arousal'] - 0.5).abs().gt(0.15)]


def vad_columns(df):
    toks = df['text'].str.lower().str.findall(r"[a-z']+")
    rows = []
    for t in toks:
        hit = VAD.reindex([w for w in t if w in VAD.index])
        rows.append((hit['valence'].mean(), hit['arousal'].mean(), hit['dominance'].mean(), len(hit)))
    v = pd.DataFrame(rows, columns=['vad:valence', 'vad:arousal', 'vad:dominance', 'vad:n'], index=df.index)
    return pd.concat([df, v], axis=1)


def main():
    for study in ['sync_async', 'out_of_body']:
        seg = pd.read_pickle(CACHE / f'{study}_segments_scores.pkl')
        turns = pd.read_pickle(CACHE / f'{study}_turns_scores.pkl')
        seg['filler_only'] = seg['text'].str.lower().str.strip().str.match(FILLER_ONLY)
        content = seg[(seg['n_words'] >= 4) & ~seg['filler_only']]

        emo7 = [c for c in seg if c.startswith('emo7:')]
        seg['emo7:intensity'] = 1 - seg['emo7:neutral']
        content = content.assign(**{'emo7:intensity': 1 - content['emo7:neutral']})
        turns['emo7:intensity'] = 1 - turns['emo7:neutral']

        for s in ['tweet:valence', 'speech:score']:
            run_feature(study, 'sentiment', f'{s} | segments', seg, s)
            run_feature(study, 'sentiment', f'{s} | segments, length weighted', seg, s, weights='n_words')
            run_feature(study, 'sentiment', f'{s} | content segments (>=4 words, no fillers)', content, s)
            run_feature(study, 'sentiment', f'{s} | turns', turns, s)
            run_feature(study, 'sentiment', f'{s} | turns, length weighted', turns, s, weights='n_words')
            # share of clearly negative / positive segments instead of the mean
            run_feature(study, 'sentiment', f'{s} | share negative (content)', content.assign(neg=content[s] < -0.3), 'neg')
            run_feature(study, 'sentiment', f'{s} | share positive (content)', content.assign(pos=content[s] > 0.3), 'pos')

        for c in emo7 + ['emo7:intensity']:
            run_feature(study, 'emotion7', c, content, c, weights='n_words')
        for c in [c for c in seg if c.startswith('go:')]:
            run_feature(study, 'goemotions', c, content, c, weights='n_words')

        v = vad_columns(content)
        for c in ['vad:valence', 'vad:arousal', 'vad:dominance']:
            run_feature(study, 'vad_lexicon', c, v[v['vad:n'] > 0], c, weights='vad:n')

    r = save_results('e03_model_scores')
    show(r[r['p_main'] < 0.05].sort_values(['study', 'p_main']))
    print('\nsentiment family, main contrasts:')
    s = r[(r['family'] == 'sentiment') & r['contrast'].isin(['sync - async', 'transverse - vestibular', 'third1 - third3'])]
    show(s.sort_values(['study', 'contrast', 'p_main']))


if __name__ == '__main__':
    main()
