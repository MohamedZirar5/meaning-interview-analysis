"""Score every participant segment and turn with all the text models, cache to outputs/sandbox.

- tweet RoBERTa (pos - neg), MOSEI speech model (regression)
- 7 emotions (j-hartmann distilroberta), 28 GoEmotions (SamLowe roberta)
- sentence embeddings (MiniLM and mpnet, mean pooling)

Turns are long, so they're scored in ~100-word chunks and averaged by chunk length.
"""

import sys

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from common import CACHE, MODEL_DIR, STUDIES, load, turns_of

DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'
TWEET = 'cardiffnlp/twitter-roberta-base-sentiment-latest'


def batched(texts, fn, bs=64):
    out = []
    for i in range(0, len(texts), bs):
        out.append(fn(texts[i:i + bs]))
    return np.concatenate(out)


def classifier(name, path=None):
    tok = AutoTokenizer.from_pretrained(path or name)
    model = AutoModelForSequenceClassification.from_pretrained(path or name).to(DEVICE).eval()
    return tok, model



def probs_fn(tok, model, activation='softmax'):
    @torch.no_grad()
    def f(texts):
        b = tok(texts, return_tensors='pt', padding=True, truncation=True, max_length=128).to(DEVICE)
        logits = model(**b).logits.float()
        if activation == 'softmax':
            return torch.softmax(logits, -1).cpu().numpy()
        if activation == 'sigmoid':
            return torch.sigmoid(logits).cpu().numpy()
        return logits.cpu().numpy()
    return f



def embed_fn(tok, model):
    @torch.no_grad()
    def f(texts):
        b = tok(texts, return_tensors='pt', padding=True, truncation=True, max_length=256).to(DEVICE)
        h = model(**b).last_hidden_state
        m = b['attention_mask'].unsqueeze(-1).float()
        e = (h * m).sum(1) / m.sum(1)
        return torch.nn.functional.normalize(e, dim=-1).cpu().numpy()
    return f


def chunks(text, size=100):
    w = text.split()
    return [' '.join(w[i:i + size]) for i in range(0, max(len(w), 1), size)]


def score_units(texts, scorers):
    """texts can be long: chunk, score each chunk, length weighted mean back to one row per text."""
    pieces, owner, weight = [], [], []
    for i, t in enumerate(texts):
        for c in chunks(t):
            pieces.append(c)
            owner.append(i)
            weight.append(len(c.split()))
    owner, weight = np.array(owner), np.array(weight, float)
    cols = {}
    for name, (fn, labels) in scorers.items():
        p = batched(pieces, fn)
        for j, lab in enumerate(labels):
            v = p[:, j] if p.ndim == 2 else p
            num = np.bincount(owner, weights=v * weight, minlength=len(texts))
            cols[f'{name}:{lab}'] = num / np.bincount(owner, weights=weight, minlength=len(texts))
    return pd.DataFrame(cols)


def main():
    scorers = {}
    tok, m = classifier(TWEET)
    labels = [m.config.id2label[i].lower() for i in range(m.config.num_labels)]
    scorers['tweet'] = (probs_fn(tok, m), labels)
    tok2, m2 = classifier(None, MODEL_DIR)
    scorers['speech'] = (probs_fn(tok2, m2, 'none'), ['score'])
    tok3, m3 = classifier('j-hartmann/emotion-english-distilroberta-base')
    scorers['emo7'] = (probs_fn(tok3, m3), [m3.config.id2label[i] for i in range(m3.config.num_labels)])
    tok4, m4 = classifier('SamLowe/roberta-base-go_emotions')
    scorers['go'] = (probs_fn(tok4, m4, 'sigmoid'), [m4.config.id2label[i] for i in range(m4.config.num_labels)])

    embedders = {}
    for short, name in [('minilm', 'sentence-transformers/all-MiniLM-L6-v2'), ('mpnet', 'sentence-transformers/all-mpnet-base-v2')]:
        t = AutoTokenizer.from_pretrained(name)
        e = AutoModel.from_pretrained(name).to(DEVICE).eval()
        embedders[short] = embed_fn(t, e)

    for study in STUDIES:
        seg = load(study)
        turns = turns_of(seg)
        for unit, df in [('segments', seg), ('turns', turns)]:
            p = df[df['role'] == 'participant'].reset_index(drop=True)
            print(study, unit, len(p), flush=True)
            scores = score_units(p['text'].tolist(), scorers)
            out = pd.concat([p, scores], axis=1)
            out['tweet:valence'] = out['tweet:positive'] - out['tweet:negative']
            out.to_pickle(CACHE / f'{study}_{unit}_scores.pkl')
            for short, fn in embedders.items():
                # embeddings on the (truncated) text, for turns that's the start of the answer
                np.save(CACHE / f'{study}_{unit}_{short}.npy', batched(p['text'].tolist(), fn, 32))
        # interviewer turns too, for question matching / cuts
        it = turns[turns['role'] == 'interviewer'].reset_index(drop=True)
        it.to_pickle(CACHE / f'{study}_interviewer_turns.pkl')
        np.save(CACHE / f'{study}_interviewer_minilm.npy', batched(it['text'].tolist(), embedders['minilm'], 32))
        turns.to_pickle(CACHE / f'{study}_all_turns.pkl')
        seg.to_pickle(CACHE / f'{study}_all_segments.pkl')


if __name__ == '__main__':
    sys.exit(main())
