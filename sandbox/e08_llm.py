"""Context aware scoring with a small local LLM (Qwen2.5-1.5B-Instruct, transformers, MPS).

No Ollama on this machine, so the model runs through transformers. Nothing leaves the
machine. For each participant turn (>= 5 words) the model gets the interviewer turn
before it + the answer, and rates on 1-5:
- pleasantness of the experience described (not of the wording)
- intensity of the experience
The score is the expected value over the probabilities of the tokens '1'..'5' for
the first answer token, so no generation and no parsing.
"""

import sys

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import CACHE, run_feature, save_results, show

MODEL = 'Qwen/Qwen2.5-1.5B-Instruct'
DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'

SYSTEM = ('You rate excerpts of research interviews. Participants describe what they experienced during a '
          'virtual reality or meditation session. Judge the lived experience the participant describes, not '
          'how positive the words sound: for example losing the feeling of the body or floating can be a '
          'pleasant experience. Answer with a single digit.')
QUESTIONS = {
    'pleasant': 'How pleasant was the experience the participant describes? 1 = very unpleasant, 2 = rather unpleasant, '
                '3 = neutral, mixed or no experience described, 4 = rather pleasant, 5 = very pleasant.',
    'intense': 'How intense or strong was the experience the participant describes? 1 = nothing special, 2 = weak, '
               '3 = moderate, 4 = strong, 5 = extremely strong.',
}


def clip(text, n=150):
    w = str(text).split()
    return ' '.join(w[-n:]) if len(w) > n else ' '.join(w)


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = 'left'
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).to(DEVICE).eval()
    digit_ids = [tok.encode(str(d), add_special_tokens=False)[0] for d in range(1, 6)]

    for study in ['out_of_body', 'sync_async']:
        if (CACHE / f'{study}_turns_llm.pkl').exists():
            turns = pd.read_pickle(CACHE / f'{study}_turns_llm.pkl')
            for key in QUESTIONS:
                run_feature(study, 'llm', f'llm:{key}', turns, f'llm:{key}')
                run_feature(study, 'llm', f'llm:{key} | length weighted', turns, f'llm:{key}', weights='n_words')
            continue
        turns = pd.read_pickle(CACHE / f'{study}_turns_scores.pkl')
        all_turns = pd.read_pickle(CACHE / f'{study}_all_turns.pkl').sort_values(['recording', 'start'])
        prev = all_turns.assign(prev_text=all_turns.groupby('recording')['text'].shift().fillna(''),
                                prev_role=all_turns.groupby('recording')['role'].shift())
        turns = turns.merge(prev[['recording', 'start', 'prev_text', 'prev_role']], on=['recording', 'start'], how='left')
        turns = turns[turns['n_words'] >= 5].reset_index(drop=True)
        print(study, len(turns), 'turns', flush=True)
        for key, question in QUESTIONS.items():
            # each rating is saved as soon as it's done, so a killed run can resume
            part_file = CACHE / f'{study}_llm_{key}.npy'
            if part_file.exists():
                turns[f'llm:{key}'] = np.load(part_file)
                print(f'  {key}: loaded from {part_file.name}', flush=True)
                continue
            prompts = []
            for _, r in turns.iterrows():
                context = f'Interviewer: {clip(r["prev_text"], 60)}\n' if r['prev_role'] == 'interviewer' else ''
                user = f'{context}Participant: {clip(r["text"], 120)}\n\n{question}'
                msgs = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user}]
                prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            # sorted by length so a batch has little padding
            order = np.argsort([len(p) for p in prompts])
            scores = np.empty(len(prompts))
            with torch.no_grad():
                for i in range(0, len(prompts), 32):
                    idx = order[i:i + 32]
                    b = tok([prompts[j] for j in idx], return_tensors='pt', padding=True).to(DEVICE)
                    logits = model(**b).logits[:, -1, :].float()
                    p = torch.softmax(logits[:, digit_ids], -1).cpu().numpy()
                    scores[idx] = p @ np.arange(1, 6)
                    if i % 160 == 0:
                        print(f'  {key} {i}/{len(prompts)}', flush=True)
            np.save(part_file, scores)
            turns[f'llm:{key}'] = scores
        turns.to_pickle(CACHE / f'{study}_turns_llm.pkl')
        print(turns[['llm:pleasant', 'llm:intense', 'speech:score', 'tweet:valence']].corr().round(2), flush=True)
        for key in QUESTIONS:
            run_feature(study, 'llm', f'llm:{key}', turns, f'llm:{key}')
            run_feature(study, 'llm', f'llm:{key} | length weighted', turns, f'llm:{key}', weights='n_words')
    r = save_results('e08_llm')
    show(r.sort_values(['study', 'p_main']))


if __name__ == '__main__':
    sys.exit(main())
