"""All the paired tests of e02, e03, e05, e07, e08 in one table, one BH FDR per study."""

import numpy as np
import pandas as pd

from common import CACHE

files = ['e02_lexical', 'e03_model_scores', 'e05_per_question', 'e07_cuts', 'e08_llm']
r = pd.concat([pd.read_csv(CACHE / f'{f}.csv').assign(source=f) for f in files if (CACHE / f'{f}.csv').exists()],
              ignore_index=True)
r['cut_free'] = r['contrast'].isin(['sync - async', 'third1 - third3'])
r['q_all'] = np.nan
for s, idx in r.groupby('study').groups.items():
    p = r.loc[idx, 'p_main'].to_numpy()
    o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * len(p) / (np.arange(len(p)) + 1))[::-1])[::-1]
    qq = np.empty_like(q)
    qq[o] = np.minimum(q, 1)
    r.loc[idx, 'q_all'] = qq
r.to_csv(CACHE / 'all_tests.csv', index=False)

print('tests per study:', r.groupby('study').size().to_dict())
print('p < 0.05 per study:', r[r['p_main'] < 0.05].groupby('study').size().to_dict(),
      '(expected by chance:', (r.groupby('study').size() * 0.05).round(0).to_dict(), ')')
print('q < 0.10 per study:', r[r['q_all'] < 0.10].groupby('study').size().to_dict())
cols = ['study', 'family', 'feature', 'contrast', 'n', 'mean_diff', 'dz', 'p_main', 'q_all']
with pd.option_context('display.width', 250, 'display.max_colwidth', 50):
    for s in ['sync_async', 'out_of_body']:
        print(f'\n{s}, 12 smallest p:')
        print(r[r['study'] == s].nsmallest(12, 'p_main')[cols].round(3).to_string(index=False))
