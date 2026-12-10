"""Main performance table (Table 2) for one case study.

Precision, Recall, F1: threshold chosen in each fold on the validation set to maximise F1,
applied once to the test fold (scores before calibration; Platt scaling is monotone, so the
classification is the same). AUC, AP, WSS@0.95: threshold-free. Brier and log loss: uncalibrated
predicted probabilities, probabilistic models only. Values: mean ± SD over 25 folds.
Also imports the seed-based semantic ranking scores into the common result format.
Usage: python make_main_table.py case1|case2|case3
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import precision_recall_curve, precision_recall_fscore_support
from common import ROOT, RESULTS, load_case, evaluate, save_fold, fold_done, summarise

MAIN = [('sbert_seed_ranking', 'SBERT (semantic ranking)$^{*}$'),
        ('sbert_lr', 'SBERT + LR'),
        ('gnn_sage_combined_k10', 'SBERT + GraphSAGE'),
        ('gnn_sage_none', 'SBERT + MLP (GraphSAGE without edges)'),
        ('tfidf_lr', 'TF--IDF + LR'),
        ('tfidf_svm', 'TF--IDF + SVM$^{*}$'),
        ('specter2_lr', 'SPECTER2 + LR'),
        ('finetuned_sbert', 'Fine-tuned SBERT'),
        ('llm_qwen05b_zeroshot', 'Qwen2.5-0.5B (zero-shot)$^{*}$'),
        ('label_propagation_combined_k10', 'Label propagation (graph only)$^{*}$')]
SEED_SCORES = {'case1': ROOT / 'seed_tiab_ranking/results/case1/candidate_scores.npy',
               'case2': ROOT / 'case_study_synergy/case2_split_5x5/case2_seed_ranking_scores.npy',
               'case3': ROOT / 'case_study_viguie/case3_split_5x5/case3_seed_ranking_scores.npy',
               'case2orig': ROOT / 'case_study_original_text/case2orig/split/case2orig_seed_ranking_scores.npy',
               'case3orig': ROOT / 'case_study_original_text/case3orig/split/case3orig_seed_ranking_scores.npy'}


def import_seed_ranking(case, D):
    s_all = np.load(SEED_SCORES[case]); y = D['y']; assert len(s_all) == len(y)
    for s in D['splits']:
        if fold_done(case, 'sbert_seed_ranking', s['fold']):
            continue
        va, te = np.array(s['val']), np.array(s['test'])
        save_fold(case, 'sbert_seed_ranking', s['fold'], {
            'fold': s['fold'], 'model': 'sbert_seed_ranking', 'probabilistic': False,
            'val_index': va.tolist(), 'y_val': y[va].tolist(), 'score_val': s_all[va].tolist(),
            'test_index': te.tolist(), 'y': y[te].tolist(), 'score': s_all[te].tolist(),
            'metrics': evaluate(y[te], s_all[te], probabilistic=False)})
    summarise(case, 'sbert_seed_ranking')


def f1_threshold(yv, sv):
    pr, rc, th = precision_recall_curve(yv, sv)
    f = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-15)
    return th[int(np.argmax(f))]


def model_rows(case, model):
    folds = [json.loads(f.read_text()) for f in sorted((RESULTS / case / model).glob('fold_*.json'))]
    assert len(folds) == 25, (model, len(folds))
    out = {k: [] for k in ['precision', 'recall', 'f1', 'roc_auc', 'average_precision', 'wss_at_0.95', 'brier', 'log_loss', 'threshold']}
    prob = folds[0]['probabilistic']
    for r in folds:
        sv = np.array(r.get('p_val_raw', r.get('score_val'))); yv = np.array(r['y_val'])
        st = np.array(r.get('p_raw', r.get('score'))); yt = np.array(r['y'])
        t = f1_threshold(yv, sv)
        p, rc, f, _ = precision_recall_fscore_support(yt, st >= t, average='binary', zero_division=0)
        m = r['metrics_raw'] if prob else r['metrics']
        out['precision'].append(p); out['recall'].append(rc); out['f1'].append(f); out['threshold'].append(t)
        for k in ['roc_auc', 'average_precision', 'wss_at_0.95']:
            out[k].append(m[k])
        if prob:
            out['brier'].append(r['metrics_raw']['brier']); out['log_loss'].append(r['metrics_raw']['log_loss'])
    return {k: (np.mean(v), np.std(v, ddof=1)) if v else None for k, v in out.items()}


def main(case):
    D = load_case(case); import_seed_ranking(case, D)
    pi = D['prevalence']; rows = []
    for model, label in MAIN:
        if not (RESULTS / case / model).exists() or len(list((RESULTS / case / model).glob('fold_*.json'))) < 25:
            print('missing', model); continue
        rows.append((label, model_rows(case, model)))
    cols = ['precision', 'recall', 'f1', 'roc_auc', 'average_precision', 'wss_at_0.95', 'brier', 'log_loss']
    dec = {'brier': 3, 'log_loss': 3}
    fmt = lambda v, k: '--' if v is None else f'${v[0]:.{dec.get(k, 2)}f} \\pm {v[1]:.{dec.get(k, 2)}f}$'
    n = {'case1': 'Case Study 1', 'case2': 'Case Study 2', 'case3': 'Case Study 3',
         'case2orig': 'Case Study 2 (original abstracts only)', 'case3orig': 'Case Study 3 (original abstracts only)'}[case]
    lines = [r'\begin{table}[H]', r'\centering',
             rf'\caption{{Performance of all models in {n} under five-fold stratified cross-validation repeated five times.}}',
             rf'\label{{tab:main_{case}}}', r'\resizebox{\textwidth}{!}{%', r'\begin{threeparttable}',
             r'\begin{tabular}{lcccccccc}', r'\hline',
             r'\textbf{Model} & \textbf{Precision} & \textbf{Recall} & \textbf{F1} & \textbf{AUC} & \textbf{AP} & \textbf{WSS@0.95} & \textbf{Brier} & \textbf{Log loss} \\',
             r'\hline']
    for label, v in rows:
        lines.append(label + ' & ' + ' & '.join(fmt(v[k], k) for k in cols) + r' \\')
    lines += [r'\hline', r'\end{tabular}', r'\begin{tablenotes}[flushleft]', r'\footnotesize',
              rf'\item \textit{{Note:}} Values are means $\pm$ standard deviations across 25 test folds. Precision, Recall and F1 use the threshold that maximised F1 on the validation fold. Brier score and log loss are computed from the uncalibrated predicted probabilities (lower is better); post hoc calibration is reported in the supplement. The proportion of relevant articles is $\pi = {pi:.3f}$; the maximum WSS@0.95 is $0.95(1-\pi) = {0.95 * (1 - pi):.3f}$ and the Brier score of a constant prediction $\pi$ is ${pi * (1 - pi):.3f}$. $^{{*}}$Score-based output: probability measures are not reported.',
              r'\end{tablenotes}', r'\end{threeparttable}', r'}', r'\end{table}']
    out = RESULTS / f'table2_main_{case}.tex'; out.write_text('\n'.join(lines) + '\n'); (Path(__file__).parent / 'outputs' / case).mkdir(parents=True, exist_ok=True); (Path(__file__).parent / 'outputs' / case / 'table_main.tex').write_text('\n'.join(lines) + '\n')
    print(f'{n}: pi={pi:.3f}, WSS max={0.95 * (1 - pi):.3f}, Brier(const)={pi * (1 - pi):.3f}')
    print(f'{"Model":42s} {"P":>11s} {"R":>11s} {"F1":>11s} {"AUC":>11s} {"AP":>11s} {"WSS95":>11s} {"Brier":>13s} {"LogLoss":>13s}  thr')
    for label, v in rows:
        cells = [('--' if v[k] is None else f'{v[k][0]:.{dec.get(k, 2)}f}±{v[k][1]:.{dec.get(k, 2)}f}') for k in cols]
        print(f'{label:42s} ' + ' '.join(f'{c:>11s}' for c in cells[:6]) + ' ' + ' '.join(f'{c:>13s}' for c in cells[6:]) + f'  {v["threshold"][0]:.2f}')
    print('saved', out)


if __name__ == '__main__':
    main(sys.argv[1])
