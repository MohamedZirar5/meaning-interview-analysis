"""Shared loading + testing code for the sandbox experiments.

Data is read from the main repo (data/, data2/ are gitignored there), caches go to
outputs/sandbox/ in the worktree (also gitignored).
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import yaml
from scipy import stats

from interview_analysis.preprocessing.turns import build_turns

MAIN_REPO = Path('/Users/mohamedzirar/Documents/year4/ML/interview-analysis-ml')
WORKTREE = Path(__file__).resolve().parents[1]
CACHE = WORKTREE / 'outputs' / 'sandbox'
CACHE.mkdir(parents=True, exist_ok=True)
MODEL_DIR = MAIN_REPO / 'outputs' / 'models' / 'roberta-mosei-asr'

STUDIES = {'sync_async': MAIN_REPO / 'data', 'out_of_body': MAIN_REPO / 'data2'}


def config(study):
    with open(WORKTREE / 'configs' / 'studies' / f'{study}.yaml') as f:
        return yaml.safe_load(f)


def _load(data_dir, pattern):
    rows = []
    for path in sorted(Path(data_dir).rglob(pattern)):
        if path.name.startswith('.'):
            continue
        d = json.loads(path.read_text(encoding='utf-8'))
        for seg in d['segments']:
            rows.append({'recording': d['filename'], 'speaker': d['speaker'], 'start': seg['start'],
                         'end': seg['end'], 'text': seg['text'].strip(), 'previous_other': seg.get('previous_other', '')})
    return pd.DataFrame(rows)


def load(study):
    """All segments (both speakers) with role, participant and condition info.

    sync_async: condition + order from the file name, one interview per condition.
    out_of_body: part from the draft cuts file, plus `position` (0-1 in the interview)
    and `third` (1-3, cut free proxy).
    Uses the short segments (transtemp for data2, the transcription files of data/
    are already short).
    """
    cfg = config(study)
    data_dir = STUDIES[study]
    seg = _load(data_dir, '*.transtemp.json' if study == 'out_of_body' else '*.transcription.json')
    unknown = cfg['speakers']['unknown_label']
    seg = seg[(seg['speaker'] != unknown) & (seg['text'] != '')].reset_index(drop=True)

    # interviewer = the one with the most question marks, like notebooks 03/04
    q = seg.assign(nq=seg['text'].str.count(r'\?')).groupby(['recording', 'speaker'])['nq'].sum().reset_index()
    interviewer = q.loc[q.groupby('recording')['nq'].idxmax()].set_index('recording')['speaker']
    seg['role'] = np.where(seg['speaker'] == seg['recording'].map(interviewer), 'interviewer', 'participant')
    n_spk = q.groupby('recording').size()
    seg = seg[seg['recording'].map(n_spk) >= 2]

    info = seg['recording'].str.extract(cfg['filename_pattern'])
    seg['participant'] = info['participant']
    if study == 'sync_async':
        seg['order'] = info['order'].astype(int)
        seg['condition'] = info['condition'].map(cfg['condition_labels'])
        # split recordings (VM19-2-Sync_2) -> one interview
        seg['interview'] = seg['participant'] + '-' + seg['condition']
    else:
        with open(data_dir / cfg['condition_cuts']) as f:
            cuts = yaml.safe_load(f)
        parts = []
        for rec, rows in seg.groupby('recording'):
            c = sorted(cuts[rec]['parts'], key=lambda c: c['start'])
            idx = np.searchsorted([x['start'] for x in c], rows['start'].to_numpy(), side='right') - 1
            parts.append(pd.Series([c[i]['part'] for i in np.maximum(idx, 0)], index=rows.index))
        seg['condition'] = pd.concat(parts)
        span = seg.groupby('recording')['start'].agg(['min', 'max'])
        seg['position'] = (seg['start'] - seg['recording'].map(span['min'])) / seg['recording'].map(span['max'] - span['min'])
        seg['third'] = np.minimum(3, 1 + (seg['position'] * 3).astype(int))
        seg['interview'] = seg['participant']
    seg = seg.sort_values(['recording', 'start']).reset_index(drop=True)
    seg['n_words'] = seg['text'].str.split().str.len()
    return seg


def turns_of(seg):
    """Merge segments into turns (keeps role / condition of the first segment)."""
    t = build_turns(seg[['recording', 'speaker', 'start', 'end', 'text', 'previous_other']].assign(previous_other=''))
    keys = seg.drop_duplicates(['recording', 'speaker'])[['recording', 'speaker', 'role', 'participant']]
    t = t.merge(keys, on=['recording', 'speaker'])
    # condition of the turn = condition of the segment it starts with
    first = seg[['recording', 'start'] + [c for c in ['condition', 'order', 'interview', 'position', 'third'] if c in seg]]
    t = t.merge(first.drop_duplicates(['recording', 'start']), on=['recording', 'start'], how='left')
    t['n_words'] = t['text'].str.split().str.len()
    return t


# ---------- tests ----------

RESULTS = []


def dz(d):
    d = np.asarray(d, float)
    return d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else np.nan


def paired_test(study, family, feature, wide, a, b, order_first=None):
    """wide: participant x condition table. a - b, paired t + Wilcoxon.

    order_first (sync_async): Series participant -> condition seen first, then the
    condition effect is also estimated adjusted for order (diff ~ 1 + s).
    """
    w = wide[[a, b]].dropna()
    if len(w) < 5:
        return None
    d = w[a] - w[b]
    row = {'study': study, 'family': family, 'feature': feature, 'contrast': f'{a} - {b}', 'n': len(d),
           'mean_diff': d.mean(), 'dz': dz(d), 'p_t': stats.ttest_rel(w[a], w[b]).pvalue,
           'p_w': stats.wilcoxon(w[a], w[b]).pvalue if (d != 0).sum() > 0 else 1.0}
    if order_first is not None:
        s = np.where(order_first.reindex(w.index) == a, 1.0, -1.0)
        fit = sm.OLS(d.to_numpy(), sm.add_constant(s)).fit()
        row['p_cond_adj_order'] = fit.pvalues[0]
        row['order_effect'] = fit.params[1]
        row['p_order'] = fit.pvalues[1]
    RESULTS.append(row)
    return row


def run_feature(study, family, feature, df, value, weights=None):
    """Aggregate `value` per participant x condition and run the main contrasts."""
    g = df.copy()
    if weights is not None:
        g['_w'] = g[weights]
        agg = g.groupby(['participant', 'condition']).apply(
            lambda x: np.average(x[value], weights=x['_w']) if x['_w'].sum() > 0 else np.nan, include_groups=False)
    else:
        agg = g.groupby(['participant', 'condition'])[value].mean()
    wide = agg.unstack('condition')
    out = []
    if study == 'sync_async':
        first = df[df['order'] == 1].drop_duplicates('participant').set_index('participant')['condition']
        out.append(paired_test(study, family, feature, wide, 'sync', 'async', first))
    else:
        for a, b in [('transverse', 'vestibular'), ('transverse', 'sagittal'), ('sagittal', 'vestibular'),
                     ('transverse', 'transverse_static')]:
            out.append(paired_test(study, family, feature, wide, a, b))
        # cut free proxy: 1st vs last third of the interview
        if 'third' in df:
            if weights is not None:
                tw = g.groupby(['participant', 'third']).apply(
                    lambda x: np.average(x[value], weights=x['_w']) if x['_w'].sum() > 0 else np.nan, include_groups=False)
            else:
                tw = df.groupby(['participant', 'third'])[value].mean()
            tw = tw.unstack('third')
            tw.columns = [f'third{c}' for c in tw.columns]
            out.append(paired_test(study, family, feature, tw, 'third1', 'third3'))
    return [o for o in out if o]


def results_table():
    r = pd.DataFrame(RESULTS)
    if r.empty:
        return r
    # BH FDR inside each study, on the t-test p (the adjusted one for sync_async)
    r['p_main'] = r['p_cond_adj_order'].fillna(r['p_t']) if 'p_cond_adj_order' in r else r['p_t']
    r['q_fdr'] = np.nan
    for s, idx in r.groupby('study').groups.items():
        p = r.loc[idx, 'p_main'].to_numpy()
        o = np.argsort(p)
        q = p[o] * len(p) / (np.arange(len(p)) + 1)
        q = np.minimum.accumulate(q[::-1])[::-1]
        qq = np.empty_like(q)
        qq[o] = np.minimum(q, 1)
        r.loc[idx, 'q_fdr'] = qq
    return r


def save_results(name):
    r = results_table()
    r.to_csv(CACHE / f'{name}.csv', index=False)
    return r


def show(r, cols=('study', 'family', 'feature', 'contrast', 'n', 'mean_diff', 'dz', 'p_main', 'q_fdr')):
    cols = [c for c in cols if c in r]
    with pd.option_context('display.width', 250, 'display.max_rows', 500, 'display.max_colwidth', 40):
        print(r[cols].round(3).to_string(index=False))
