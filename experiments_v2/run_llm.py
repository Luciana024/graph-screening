"""Small language model, zero-shot: Qwen2.5-0.5B-Instruct (same prompt and scoring as the first revision).

Score = softmax over the next-token logits of "0" and "1" after the chat prompt; the score is
not a calibrated probability, so only ranking metrics are reported. Prompt truncated to 700
tokens before the chat template (input <= 768 tokens). Greedy, single forward pass, no sampling.
Case Study 1 criteria: unchanged from the first revision. Case Study 2 criteria: condensed from
the eligibility criteria of van Ballegooijen et al. (2024) without adding criteria.
Scores are computed once per record (no training), then evaluated on the 25 test folds.
Usage: python run_llm.py case1|case2|case3
"""
import json, sys, time
import numpy as np
import torch
from common import best_device, ROOT, RESULTS, local_snapshot, candidate_title_abstract, load_case, evaluate, save_fold, fold_done, summarise

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
PROMPT = ('Classify the article using the criteria below. Answer exactly 1 (include) or 0 (exclude). '
          'Use only the supplied title and abstract.\nCriteria: {criteria}\nTitle: {title}\nAbstract: {abstract}')
CRITERIA = {
    'case1': 'Include only primary empirical studies using smartphone application-derived location/GPS data for at least one of: '
             'estimating place visitation, extracting human mobility/travel/activity patterns, or assessing representativeness/bias '
             'of such location data in urban research. Exclude cellular call-detail/tower signalling alone, ordinary app use without '
             'location analysis, reviews, editorials, and unrelated street lighting studies.',
    'case2': 'Include randomised trials that compare a psychotherapy (psychological methods to change behaviour or overcome problems, '
             'targeting any mental health problem, in any setting, including guided digital treatment) with a control group such as '
             'care as usual, enhanced care as usual or waiting list, and that report suicidal ideation, suicide attempts, or self-harm '
             'leading to hospitalisation that includes suicide attempts. Exclude interventions without any psychotherapeutic technique '
             'or support (e.g. unguided self-help, community interventions) and studies that measure suicidal ideation only on a '
             'categorical scale such as a single questionnaire item.',
    'case3': 'Include studies of how climate change affects energy demand, consumption or use by people (for example energy for '
             'cooling, heating, water supply or other uses under climate change scenarios). Exclude studies of temperature and '
             'energy use that do not consider climate change, studies of the effect of energy use on climate change, and studies '
             'of energy supply or production (for example renewable generation potential or impacts on energy infrastructure).'}
CRITERIA.update({f'{c}orig': CRITERIA[c] for c in ('case2', 'case3')})   # original-text versions: same criteria


def records(case):
    return candidate_title_abstract(case)


def score_all(case):
    dest = RESULTS / case / 'llm_qwen05b_scores.json'
    if dest.exists():
        return np.array(json.loads(dest.read_text())['scores'])
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = local_snapshot(MODEL)
    dev = best_device()
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).to(dev).eval()
    ids01 = [tok.encode(str(k), add_special_tokens=False)[0] for k in (0, 1)]
    out, t0 = [], time.time()
    for i, (ti, ab) in enumerate(records(case)):
        prompt = PROMPT.format(criteria=CRITERIA[case], title=ti, abstract=ab)
        prompt = tok.decode(tok.encode(prompt, add_special_tokens=False)[:700], skip_special_tokens=True)
        text = tok.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False, add_generation_prompt=True)
        b = tok(text, return_tensors='pt').to(dev); assert b['input_ids'].shape[1] <= 768
        with torch.no_grad():
            z = model(**b).logits[0, -1]
        out.append(float(torch.softmax(z[ids01].float(), 0)[1]))
        if i % 500 == 0:
            print(case, i, f'{time.time() - t0:.0f}s', flush=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    rev = path.rstrip('/').split('/')[-1]
    dest.write_text(json.dumps({'model': MODEL, 'revision': rev, 'prompt': PROMPT, 'criteria': CRITERIA[case],
                                'max_prompt_tokens': 700, 'max_input_tokens': 768, 'decoding': 'single forward pass; softmax over logits of tokens "0" and "1"',
                                'dtype': 'float32', 'device': dev, 'scores': out}, indent=1))
    return np.array(out)


def run(case):
    D = load_case(case); y = D['y']; p = score_all(case)
    assert len(p) == len(y)
    model = 'llm_qwen05b_zeroshot'
    for s in D['splits']:
        te = np.array(s['test']); va = np.array(s['val'])
        if not fold_done(case, model, s['fold']):
            save_fold(case, model, s['fold'], {'fold': s['fold'], 'model': model, 'probabilistic': False,
                                               'val_index': va.tolist(), 'y_val': y[va].tolist(), 'score_val': p[va].tolist(),
                                               'test_index': te.tolist(), 'y': y[te].tolist(), 'score': p[te].tolist(),
                                               'metrics': evaluate(y[te], p[te], probabilistic=False)})
    out = summarise(case, model)['metrics']
    print(f'== {case} {model}: ' + '  '.join(f'{k}={out[k][0]:.3f}±{out[k][1]:.3f}'
                                          for k in ['roc_auc', 'average_precision', 'wss_at_0.95', 'tnr_at_recall_0.95']))


if __name__ == '__main__':
    run(sys.argv[1])
