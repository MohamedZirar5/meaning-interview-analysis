"""Mixed models at the segment level: y ~ condition (+ order or position) + (1 | participant).

sync_async: y ~ sync + order, random intercept per participant (and per interview as
variance component).
out_of_body: y ~ part (transverse as reference) + (1 | participant), then the same with
a linear `position` term, to see how much is just "later in the interview".
Only the condition parts (and the static ones) are used.
"""

import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from common import CACHE
from e02_lexical import MARKERS

warnings.filterwarnings('ignore')

FEATURES = {'speech': 'speech:score', 'tweet': 'tweet:valence', 'intensity': 'emo7:intensity', 'fear': 'emo7:fear',
            'joy': 'emo7:joy', 'body': 'lex:body', 'visual': 'lex:visual', 'hedge': 'lex:hedge', 'log_words': 'log_words'}


def prep(study):
    seg = pd.read_pickle(CACHE / f'{study}_segments_scores.pkl')
    seg = seg[seg['n_words'] >= 4].copy()
    seg['emo7:intensity'] = 1 - seg['emo7:neutral']
    low = seg['text'].str.lower()
    for k in ['body', 'visual', 'hedge']:
        seg[f'lex:{k}'] = low.str.count(MARKERS[k]) / seg['n_words'] * 100
    seg['log_words'] = np.log1p(seg['n_words'])
    return seg.rename(columns={v: k for k, v in FEATURES.items()})


def main():
    rows = []
    s = prep('sync_async')
    s['sync'] = (s['condition'] == 'sync').astype(int)
    s['second'] = (s['order'] == 2).astype(int)
    for f in FEATURES:
        d = s[['participant', 'interview', 'sync', 'second', f]].dropna()
        d[f] = (d[f] - d[f].mean()) / d[f].std()
        m = smf.mixedlm(f'{f} ~ sync + second', d, groups='participant', vc_formula={'interview': '0 + C(interview)'}).fit(reml=True)
        rows.append({'study': 'sync_async', 'feature': f, 'term': 'sync', 'coef_sd': m.params['sync'], 'p': m.pvalues['sync']})
        rows.append({'study': 'sync_async', 'feature': f, 'term': 'second session', 'coef_sd': m.params['second'], 'p': m.pvalues['second']})

    o = prep('out_of_body')
    o = o[o['condition'].isin(['transverse', 'transverse_static', 'sagittal', 'sagittal_static', 'vestibular'])]
    for f in FEATURES:
        d = o[['participant', 'condition', 'position', f]].dropna()
        d[f] = (d[f] - d[f].mean()) / d[f].std()
        for name, formula in [('part', f"{f} ~ C(condition, Treatment('transverse'))"),
                              ('part + position', f"{f} ~ C(condition, Treatment('transverse')) + position")]:
            m = smf.mixedlm(formula, d, groups='participant').fit(reml=True)
            for term in m.params.index:
                if term.startswith('C(') or term == 'position':
                    label = term.split('[T.')[-1].rstrip(']') if '[T.' in term else term
                    rows.append({'study': 'out_of_body', 'feature': f, 'model': name, 'term': label,
                                 'coef_sd': m.params[term], 'p': m.pvalues[term]})
        # position only (cut free)
        m = smf.mixedlm(f'{f} ~ position', d, groups='participant').fit(reml=True)
        rows.append({'study': 'out_of_body', 'feature': f, 'model': 'position only', 'term': 'position', 'coef_sd': m.params['position'], 'p': m.pvalues['position']})

    r = pd.DataFrame(rows)
    r['model'] = r['model'].fillna('sync + order')
    r.to_csv(CACHE / 'e06_mixed.csv', index=False)
    with pd.option_context('display.width', 200, 'display.max_rows', 300):
        print(r.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
