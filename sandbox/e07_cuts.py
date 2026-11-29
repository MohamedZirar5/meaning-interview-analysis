"""Embedding based cuts for out_of_body, compared with the keyword draft.

Each interviewer turn gets a cosine similarity to a short description of each part
(MiniLM). Then a small dynamic programme picks at most one start turn per part, in
the fixed order of the protocol, maximising sum(similarity - threshold). Parts with
no good turn are skipped. The threshold is the 90th percentile of the similarity to
that description over all interviewer turns.

Then the main sentiment / lexical tests are rerun with these cuts, and with only the
cuts where both methods agree (within 45 s).
"""

import numpy as np
import pandas as pd
import torch
import yaml
from transformers import AutoModel, AutoTokenizer

import common
from common import CACHE, MAIN_REPO, run_feature, save_results, show
from e02_lexical import MARKERS

PROTOTYPES = {
    'transverse_static': 'Now compare with the trials where you see exactly the same thing but the chair never rotates, the chair does not move.',
    'sagittal': 'Now the other condition where you see something different, the view goes up and backward instead of spiraling around.',
    'sagittal_static': 'And for this one, when the chair is not rotating, do you feel any difference?',
    'vestibular': 'Now the trials where you only see a fixation cross, nothing else, the chair rotates and then stops.',
    'general': 'Now some general questions about the questionnaire and how you rated all these experiences in the first half.',
}
ORDER = list(PROTOTYPES)
MIN_GAP = 20


def embed(texts):
    name = 'sentence-transformers/all-MiniLM-L6-v2'
    tok, m = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).eval()
    with torch.no_grad():
        b = tok(texts, return_tensors='pt', padding=True, truncation=True, max_length=256)
        h = m(**b).last_hidden_state
        mask = b['attention_mask'].unsqueeze(-1).float()
        e = (h * mask).sum(1) / mask.sum(1)
    return torch.nn.functional.normalize(e, dim=-1).numpy()


def dp_cuts(times, S, tau):
    """Pick at most one start turn per part, parts in protocol order, increasing time
    with at least MIN_GAP between two picked turns. Maximise sum(similarity - tau)."""
    from functools import lru_cache
    gain = S - tau
    n, k = S.shape

    @lru_cache(maxsize=None)
    def best(j, last):
        if j == k:
            return 0.0, ()
        options = [best(j + 1, last)]  # skip part j
        for i in range(last + 1, n):
            if gain[i, j] <= 0 or (last >= 0 and times[i] - times[last] < MIN_GAP):
                continue
            v, picks = best(j + 1, i)
            options.append((v + gain[i, j], ((ORDER[j], i),) + picks))
        return max(options, key=lambda o: o[0])

    return dict(best(0, -1)[1])


def main():
    iv = pd.read_pickle(CACHE / 'out_of_body_interviewer_turns.pkl').sort_values(['recording', 'start']).reset_index(drop=True)
    E = embed(iv['text'].str.split().str[:150].str.join(' ').tolist())
    P = embed(list(PROTOTYPES.values()))
    S = E @ P.T
    tau = np.quantile(S, 0.90, axis=0)

    with open(MAIN_REPO / 'data2' / 'condition_cuts.yaml') as f:
        draft = yaml.safe_load(f)

    new, agree = {}, {}
    compare = []
    for rec, g in iv.groupby('recording'):
        g = g.reset_index()
        t0 = float(g['end'].iloc[0])
        rest = g[g['start'] > t0 + MIN_GAP]
        picks = dp_cuts(rest['start'].to_numpy(), S[rest['index'].to_numpy()], tau)
        parts = [{'part': 'intro', 'start': 0.0}, {'part': 'transverse', 'start': t0}]
        parts += sorted([{'part': p, 'start': float(rest['start'].iloc[i])} for p, i in picks.items()], key=lambda c: c['start'])
        new[rec] = {'parts': parts}
        d = {c['part']: c['start'] for c in draft[rec]['parts']}
        n = {c['part']: c['start'] for c in parts}
        ok = [{'part': 'intro', 'start': 0.0}, {'part': 'transverse', 'start': t0}]
        for p in ORDER:
            compare.append({'recording': rec, 'part': p, 'draft': d.get(p), 'embedding': n.get(p)})
            if p in d and p in n and abs(d[p] - n[p]) <= 45:
                ok.append({'part': p, 'start': min(d[p], n[p])})
        agree[rec] = {'parts': ok}
    c = pd.DataFrame(compare)
    both = c.dropna()
    print('found by the draft:', c['draft'].notna().groupby(c['part']).sum().to_dict())
    print('found by embeddings:', c['embedding'].notna().groupby(c['part']).sum().to_dict())
    print('both found, |difference| median (s):', (both['draft'] - both['embedding']).abs().groupby(both['part']).median().round(0).to_dict())
    print('both found and within 45 s:', ((both['draft'] - both['embedding']).abs() <= 45).groupby(both['part']).sum().to_dict())
    with open(CACHE / 'cuts_embedding.yaml', 'w') as f:
        yaml.safe_dump(new, f, sort_keys=False)

    # rerun main tests with the new cuts
    seg = pd.read_pickle(CACHE / 'out_of_body_segments_scores.pkl')
    seg = seg[seg['n_words'] >= 4].copy()
    seg['emo7:intensity'] = 1 - seg['emo7:neutral']
    low = seg['text'].str.lower()
    for k in ['body', 'visual']:
        seg[f'lex:{k}'] = low.str.count(MARKERS[k]) / seg['n_words'] * 100
    for name, cuts in [('embedding cuts', new), ('agreeing cuts only', agree)]:
        lab = []
        for rec, rows in seg.groupby('recording'):
            cc = sorted(cuts[rec]['parts'], key=lambda c: c['start'])
            idx = np.searchsorted([x['start'] for x in cc], rows['start'].to_numpy(), side='right') - 1
            lab.append(pd.Series([cc[i]['part'] for i in idx], index=rows.index))
        s = seg.assign(condition=pd.concat(lab)).drop(columns='third')
        for f in ['speech:score', 'tweet:valence', 'emo7:intensity', 'lex:body', 'lex:visual']:
            w = 'n_words' if f.startswith('lex') or f.startswith('emo7') else None
            run_feature('out_of_body', name, f, s, f, weights=w)
    r = save_results('e07_cuts')
    show(r.sort_values(['family', 'p_main']))


if __name__ == '__main__':
    main()
