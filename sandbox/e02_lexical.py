"""Lexical markers + timing, no model needed.

Rates are pooled: sum of matches / sum of words * 100 for each participant x condition
(= length weighted mean of the per segment rate), more stable than averaging rates.
"""

import re

import numpy as np
import pandas as pd

from common import load, run_feature, save_results, show, turns_of

MARKERS = {
    'hedge': r"\b(i think|maybe|kind of|sort of|i guess|probably|perhaps|not sure|i don't know|a bit|a little|somehow)\b",
    'negation': r"\b(no|not|never|nothing|none|nobody|don't|didn't|doesn't|wasn't|weren't|isn't|aren't|can't|couldn't|won't|wouldn't)\b",
    'past': r"\b(was|were|had|did|felt|saw|thought|seemed|went|got|came|became|looked)\b",
    'present': r"\b(is|am|are|feel|feels|see|sees|think|seem|seems|look|looks|have|has)\b",
    'conditional': r"\b(would|could|might|should|maybe)\b",
    'as_if': r"\b(as if|as though|like i (was|were|am)|like you (are|were)|kind of like|similar to|it's like|it was like)\b",
    'body': r"\b(body|bodies|hand|hands|leg|legs|feet|foot|head|stomach|arm|arms|chest|skin|heavy|heavier|light|lighter|float\w*|dizz\w*|physical\w*|muscle\w*|breath\w*|nause\w*|sick)\b",
    'visual': r"\b(see|saw|seen|seeing|look|looked|looking|view|image|visual\w*|screen|colou?r\w*|bright|dark|stars?|mirror|scene|environment|watch\w*|animation)\b",
    'cognitive': r"\b(think|thought|know|knew|realiz\w*|understand\w*|aware\w*|believe\w*|wonder\w*|remember\w*|expect\w*)\b",
    'first_person': r"\b(i|me|my|myself|i'm|i've|i'd)\b",
    'filler': r"\b(um|uh|hmm|mm|you know|i mean)\b",
    'intensifier': r"\b(very|really|so|super|extremely|totally|completely|quite|strong\w*)\b",
}


def add_rates(df):
    low = df['text'].str.lower()
    for k, p in MARKERS.items():
        df[f'lex:{k}'] = low.str.count(p) / df['n_words'].clip(lower=1) * 100
    df['time:words_per_sec'] = df['n_words'] / (df['end'] - df['start']).clip(lower=0.3)
    return df


def latency(turns):
    """start of a participant turn - end of the interviewer turn just before."""
    t = turns.sort_values(['recording', 'start']).copy()
    prev_role = t.groupby('recording')['role'].shift()
    prev_end = t.groupby('recording')['end'].shift()
    t['time:latency'] = np.where(prev_role == 'interviewer', t['start'] - prev_end, np.nan)
    t['time:latency'] = t['time:latency'].clip(-2, 10)
    return t


def main():
    for study in ['sync_async', 'out_of_body']:
        seg = load(study)
        p = add_rates(seg[seg['role'] == 'participant'].copy())
        for k in MARKERS:
            run_feature(study, 'lexical', k, p, f'lex:{k}', weights='n_words')
        # speech rate: only segments with enough words, weighted by duration
        q = p[p['n_words'] >= 4].assign(dur=lambda d: d['end'] - d['start'])
        run_feature(study, 'timing', 'words_per_sec', q, 'time:words_per_sec', weights='dur')

        turns = latency(turns_of(seg))
        pt = turns[turns['role'] == 'participant']
        run_feature(study, 'timing', 'latency', pt.dropna(subset=['time:latency']), 'time:latency')
        run_feature(study, 'length', 'turn_words', pt, 'n_words')
        run_feature(study, 'length', 'log_turn_words', pt.assign(lw=np.log1p(pt['n_words'])), 'lw')
        # share of the words said by the participant in each condition
        share = turns.assign(pw=np.where(turns['role'] == 'participant', turns['n_words'], 0))
        share = share.assign(part_share=share['pw'] / share['n_words'].clip(lower=1))
        run_feature(study, 'length', 'participant_word_share', share, 'part_share', weights='n_words')
        # how many turns the participant takes per minute (back and forth)
    r = save_results('e02_lexical')
    show(r.sort_values(['study', 'p_main']))


if __name__ == '__main__':
    main()
