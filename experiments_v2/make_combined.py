"""Paper tables (three-case panels) and the k-sensitivity figure, one Overleaf project per version.

Table 1 (data and graph characteristics, one column per case) and seven tables, each with panels (a) Case Study 1, (b) Case Study 2, (c) Case Study 3:
  T1 main              all models, absolute performance (means +- SD over 25 folds)
  T2 paired_models     SBERT + GraphSAGE minus every other model, and SBERT + MLP minus SBERT + LR
  T3 graphs            information of each graph: label propagation alone, and GraphSAGE on the graph minus no edges
  T4 architectures     GraphSAGE / GCN / GAT without and with edges, combined minus none, failed folds
  T5 workload          workload at fixed recall: WSS@0.99, TNR@95% recall, validation-chosen 95%-recall threshold on test
  T6 calibration       none / temperature / Platt: Brier, log loss, calibration intercept and slope; MAE; paired rows
  T7 protocol_b        protocol B minus protocol A (seeds added to training), paired
Figures (make_figures.py): k sensitivity, ROC/PR, calibration, learning curves, seed sensitivity and threshold curves, each with
all three case studies; no titles inside figures, panel letters only; captions here state what each panel shows.
Paired intervals: corrected resampled t-test (Nadeau and Bengio), bold if excluding zero.
version 'full': Case Studies 1-3 (main analysis).  version 'orig': Case Study 1 + Case Studies 2 and 3 with original
abstracts only (case2orig, case3orig); Case Study 1 is identical in both versions. The versions are never mixed.
Output: outputs/overleaf_<version>/ (main.tex, tables/*.tex, figures/*) and outputs/overleaf_<version>.zip
Usage: python make_combined.py full|orig
"""
import json, math, re, shutil, sys, zipfile
from pathlib import Path
import numpy as np
from scipy import stats
from sklearn.metrics import brier_score_loss, log_loss
from common import RESULTS, load_case, calibration_intercept_slope
from make_figures import all_figures
import make_figures as MF
from make_outputs import (folds, metric_arrays, paired, failed_folds, ms, fmt, ci, scores, calibrated_folds,
                          MAIN_ALL, MAIN_PROB, MODEL_GROUP, GRAPHS, EXTRA_GRAPHS, EPS, style, INK, MUTED, PAL)

OUT = Path(__file__).parent / 'outputs'
VERSIONS = {'full': (['case1', 'case2', 'case3'], ''),
            'orig': (['case1', 'case2orig', 'case3orig'], 'Case Studies 2 and 3: original abstracts only')}
GS = 'gnn_sage_combined_k10'
SUF = ''
ORIG_MAIN = False   # release 'v2': the original-abstract data are the main analysis (no 'original abstracts only' labels)
EXTRA = True        # exploratory graphs (TF-IDF kNN, bibliographic coupling) in the graph-ablation table; off in release 'v2'
STD = ['precision', 'recall', 'f1', 'roc_auc', 'average_precision', 'wss_at_0.95', 'brier', 'log_loss']
STD_H = ['Precision', 'Recall', 'F1', 'AUC', 'AP', 'WSS@0.95', 'Brier', 'Log loss']
DK = [('recall', 'Recall'), ('f1', 'F1'), ('roc_auc', 'AUC'), ('average_precision', 'AP'), ('wss_at_0.95', 'WSS@0.95'),
      ('brier', 'Brier'), ('log_loss', 'Log loss')]
PAIRED_NOTE = ('Values are mean paired differences across the 25 test folds (first model minus second) with 95\\% confidence intervals '
               'from the corrected resampled $t$-test (Nadeau and Bengio, 2003), which multiplies the variance of the fold-wise differences '
               'by $(1/J + n_{\\mathrm{test}}/n_{\\mathrm{train}})$ with $J = 25$ to account for overlapping training sets and uses a $t$ '
               'distribution with 24 degrees of freedom. Intervals excluding zero are in bold; no adjustment was made for multiple comparisons.')
D4 = ('roc_auc', 'average_precision', 'wss_at_0.95', 'brier')


def dec(k):
    return 3 if k in ('brier', 'log_loss', 'mae') else 2


def cik(k, t):
    """Paired interval; Brier differences need four decimals at low prevalence."""
    return ci(t, 4 if k == 'brier' else 3)


def two_ms(arr, d=3):
    """Two-line cell: mean on the first line, (SD) in a smaller font on the second."""
    if arr is None or np.all(np.isnan(arr)):
        return '--', ''
    return f'${np.nanmean(arr):.{d}f}$', f'{{\\scriptsize $\\pm {np.nanstd(arr, ddof=1):.{d}f}$}}'


def two_ci(k, t):
    """Two-line cell: paired mean difference (bold if the 95% CI excludes zero), then [CI] in a smaller font."""
    if t is None:
        return '--', ''
    d = 4 if k == 'brier' else 3; m, lo, hi = t; s = f'{m:+.{d}f}'
    return (f'$\\mathbf{{{s}}}$' if lo > 0 or hi < 0 else f'${s}$'), f'{{\\scriptsize $[{lo:+.{d}f}, {hi:+.{d}f}]$}}'


def two_rows(label, cells):
    return [[label] + [a for a, _ in cells], [''] + [b for _, b in cells]]


def lab(s):
    return s.replace('*', '$^{*}$')


# ------------------------------------------------------------------ per-case rows
LOWER_BETTER = ('brier', 'log_loss')
RANK_FMT = {1: '\\mathbf', 2: '\\underline', 3: '\\mathit'}     # best, second best, third best


def dec_main(k):
    """Main table: three decimals (four for the Brier score, small at low prevalence), so that ranks are rarely tied."""
    return 4 if k == 'brier' else 3


def t1_main(case, D):
    """Means +- SD; within each case study and metric, the best, second-best and third-best mean (as displayed, i.e. after
    rounding; tied values share a rank, dense ranking) are set in bold, underlined and in italics."""
    A = {m: metric_arrays(case, m, STD) for m, _ in MAIN_ALL}
    A = {m: a for m, a in A.items() if a is not None}
    rank = {}
    for k in STD:
        shown = {m: round(float(np.nanmean(a[k])), dec_main(k)) for m, a in A.items() if not np.all(np.isnan(a[k]))}
        levels = sorted(set(shown.values()), reverse=k not in LOWER_BETTER)
        rank[k] = {m: levels.index(v) + 1 for m, v in shown.items()}
    rows, g0 = [], None
    for m, l in MAIN_ALL:
        if m not in A:
            continue
        if MODEL_GROUP[m] != g0:
            g0 = MODEL_GROUP[m]; rows.append('/' + g0)
        mean, sd = [], []                                   # two lines per model: mean, then (SD) in a smaller font
        for k in STD:
            a, d = A[m][k], dec_main(k)
            if np.all(np.isnan(a)):
                mean.append('--'); sd.append(''); continue
            s, r = f'{np.nanmean(a):.{d}f}', rank[k].get(m)
            mean.append('$' + (RANK_FMT[r] + '{' + s + '}' if r in RANK_FMT else s) + '$')
            sd.append(f'{{\\scriptsize $\\pm {np.nanstd(a, ddof=1):.{d}f}$}}')
        rows.append([lab(l)] + mean)
        rows.append([''] + sd)
    return rows


def t2_paired_models(case, D):
    rows = ['/SBERT + GraphSAGE $-$ each model']
    for m, l in MAIN_ALL:
        if m == GS or folds(case, m) is None:
            continue
        rows.append([lab(l)] + [cik(k, paired(case, GS, m, k, D)) for k, _ in DK])
    rows += ['/Decomposition of SBERT + GraphSAGE $-$ SBERT + LR',
             ['SBERT + MLP $-$ SBERT + LR (model without edges)'] + [cik(k, paired(case, 'gnn_sage_none', 'sbert_lr', k, D)) for k, _ in DK],
             ['SBERT + GraphSAGE $-$ SBERT + MLP (edges)'] + [cik(k, paired(case, GS, 'gnn_sage_none', k, D)) for k, _ in DK]]
    return rows


def t3_graphs(case, D):
    rows = []
    for g, l in GRAPHS[1:] + (EXTRA_GRAPHS if EXTRA else []):
        if g == EXTRA_GRAPHS[0][0]:
            rows.append('/Exploratory graphs')
        lp = metric_arrays(case, f'label_propagation_{g}', ['roc_auc', 'average_precision'])
        rows += two_rows(l, [two_ms(lp['roc_auc'] if lp else None), two_ms(lp['average_precision'] if lp else None)] +
                         [two_ci(k, paired(case, f'gnn_sage_{g}', 'gnn_sage_none', k, D)) for k in ('f1',) + D4])
    return rows


def t4_architectures(case, D):
    keys = ['roc_auc', 'average_precision', 'wss_at_0.95', 'brier', 'log_loss']
    rows = []
    for arch, name in [('sage', 'GraphSAGE'), ('gcn', 'GCN'), ('gat', 'GAT')]:
        a, b = f'gnn_{arch}_combined_k10', f'gnn_{arch}_none'
        A, B = metric_arrays(case, a, keys), metric_arrays(case, b, keys)
        if A is None or B is None:
            continue
        rows.append([f'{name}, no edges'] + [ms(B[k], dec(k)) for k in keys] + [str(failed_folds(case, b))])
        rows.append([f'{name}, combined graph'] + [ms(A[k], dec(k)) for k in keys] + [str(failed_folds(case, a))])
        rows.append([f'\\quad Combined $-$ no edges'] + [cik(k, paired(case, a, b, k, D)) for k in keys] + [''])
    return rows


def t_k(case, D):
    keys = ['roc_auc', 'average_precision', 'wss_at_0.95', 'brier']
    rows = []
    B = metric_arrays(case, 'gnn_sage_none', keys)
    rows.append(['No edges (SBERT + MLP)'] + [ms(B[k], dec(k)) for k in keys] + ['--', '--', '--'])
    for kk in (5, 10, 20):
        m = f'gnn_sage_combined_k{kk}'; A = metric_arrays(case, m, keys)
        if A is None:
            continue
        rows.append([f'Combined graph, $k = {kk}$' + (' (main)' if kk == 10 else '')] + [ms(A[k], dec(k)) for k in keys]
                    + [cik(k, paired(case, m, 'gnn_sage_none', k, D)) for k in ('roc_auc', 'average_precision', 'wss_at_0.95')])
    return rows


def t5_workload(case, D):
    rows, g0 = [], None
    for m, l in MAIN_ALL:
        F = folds(case, m)
        if F is None:
            continue
        if MODEL_GROUP[m] != g0:
            g0 = MODEL_GROUP[m]; rows.append('/' + g0)
        A = metric_arrays(case, m, ['wss_at_0.99', 'tnr_at_recall_0.95'])
        rec, exc = [], []
        for r in F:
            sv = np.array(r.get('p_val_raw', r.get('score_val'))); yv = np.array(r['y_val']); st, yt = scores(r)
            pos = np.sort(sv[yv == 1])[::-1]; t = pos[math.ceil(0.95 * len(pos)) - 1]
            rec.append(np.mean(st[yt == 1] >= t)); exc.append(np.mean(st < t))
        rec = np.array(rec)
        rows.append([lab(l), ms(A['wss_at_0.99']), ms(A['tnr_at_recall_0.95']), ms(rec), fmt(rec.min()),
                     f'{int((rec < 0.95).sum())}/25', ms(np.array(exc))])
    return rows


def t6_calibration(case, D):
    methods = ['none', 'temperature', 'platt']; rows, per = [], {}
    g0 = None
    for m, l in MAIN_PROB:
        if folds(case, m) is None:
            continue
        if MODEL_GROUP[m] != g0:
            g0 = MODEL_GROUP[m]; rows.append('/' + g0)
        C = calibrated_folds(case, m); per[m] = {}
        row = [lab(l), f'{metric_arrays(case, m, ["mae"])["mae"].mean():.3f}']
        for k in methods:
            b = np.array([brier_score_loss(y, np.clip(p, EPS, 1 - EPS)) for y, p in C[k]])
            ll = np.array([log_loss(y, np.clip(p, EPS, 1 - EPS), labels=[0, 1]) for y, p in C[k]])
            cal = np.array([calibration_intercept_slope(np.concatenate([y for y, _ in C[k][r * 5:(r + 1) * 5]]),
                                                        np.clip(np.concatenate([p for _, p in C[k][r * 5:(r + 1) * 5]]), EPS, 1 - EPS))
                            for r in range(5)])
            per[m][k] = {'brier': b, 'log_loss': ll}
            row += [f'{b.mean():.3f}', f'{ll.mean():.3f}', f'{cal[:, 0].mean():+.2f}', f'{cal[:, 1].mean():.2f}']
        rows.append(row)
    ntr = len(D['splits'][0]['train']); nte = len(D['splits'][0]['test']); q = stats.t.ppf(.975, 24)

    def pd(a, b, k, key):
        d = per[a][k][key] - per[b][k][key]; se = math.sqrt((1 / 25 + nte / ntr) * np.var(d, ddof=1))
        return float(d.mean()), float(d.mean() - q * se), float(d.mean() + q * se)
    rows.append('/Paired differences after each calibration (negative favours SBERT + GraphSAGE)')
    for b, l in [('sbert_lr', 'SBERT + GraphSAGE $-$ SBERT + LR'), ('gnn_sage_none', 'SBERT + GraphSAGE $-$ SBERT + MLP')]:
        if GS in per and b in per:
            rows.append([l, ''] + sum([[ci(pd(GS, b, k, 'brier'), 4), ci(pd(GS, b, k, 'log_loss')), '', ''] for k in methods], []))
    return rows


PB_MODELS = [('sbert_lr', 'SBERT + LR'), ('tfidf_lr', 'TF--IDF + LR'), ('tfidf_svm', 'TF--IDF + SVM*'), ('specter2_lr', 'SPECTER2 + LR'),
             ('gnn_sage_none', 'SBERT + MLP'), ('gnn_sage_citation', 'GraphSAGE, citation only'),
             ('gnn_sage_semantic_k10', 'GraphSAGE, semantic only'), (GS, 'SBERT + GraphSAGE (combined)')]


def t7_protocol_b(case, D):
    rows = []
    for m, l in PB_MODELS:
        if folds(case, m) is None or folds(case, 'protocolB_' + m) is None:
            continue
        rows.append([lab(l)] + [cik(k, paired(case, 'protocolB_' + m, m, k, D)) for k in D4])
    rows.append('/Under protocol B: SBERT + GraphSAGE $-$ SBERT + MLP')
    rows.append(['Edges, protocol B'] + [cik(k, paired(case, 'protocolB_' + GS, 'protocolB_gnn_sage_none', k, D)) for k in D4])
    return rows


# ------------------------------------------------------------------ table assembly
def build_table(key, cases, Ds, tag, S):
    pis = [Ds[c]['prevalence'] for c in cases]
    pi_list = 'Proportion of relevant articles $\\pi$ and maximum attainable WSS@0.95, $0.95(1-\\pi)$: ' + '; '.join(f'Case Study {i + 1}: $\\pi = {p:.3f}$, {0.95 * (1 - p):.3f}' for i, p in enumerate(pis))
    seeds = [json.loads((RESULTS / c / 'protocolB_info.json').read_text())['seeds'] for c in cases]
    CV = ('five-fold stratified cross-validation repeated five times (in each of the 25 splits, 64\\% of the candidate articles were '
          'used for training, 16\\% for validation and 20\\% for testing)')
    spec = {
        'main': (t1_main, 'Screening performance of the ten models in the three case studies',
                 ['Model'] + STD_H,
                 'Means over the 25 test folds, with $\\pm$ standard deviations below. Precision, recall and F1 score at the threshold '
                 'selected on the validation fold; Brier score and log loss from uncalibrated probabilities (lower is better; results after '
                 f'temperature and Platt scaling in Table~\\ref{{tab:calibration{S}}}). $\\pi$ and maximum attainable WSS@0.95 '
                 '[$0.95(1-\\pi)$]: ' + '; '.join(f'Case Study {i + 1}, {p:.3f} and {0.95 * (1 - p):.3f}' for i, p in enumerate(pis))
                 + '. Within each case study and column, the best mean is in bold, the second best underlined and the third best in italics '
                 '(ties share a rank); the ranking is descriptive, and differences are tested in '
                 f'Table~\\ref{{tab:paired_models{S}}}. $^{{*}}$Score output: Brier score and log loss are not defined.'),
        'paired_models': (t2_paired_models, 'Paired comparison of SBERT + GraphSAGE with each other model: mean differences and 95\\% confidence intervals from the corrected resampled $t$-test',
                          ['Comparison'] + [f'$\\Delta${h}' for _, h in DK],
                          PAIRED_NOTE + ' Positive differences favour SBERT + GraphSAGE for recall, F1 score, AUC, AP and WSS@0.95; negative '
                          'differences favour it for Brier score and log loss. Recall and F1 score at the threshold selected on each validation fold; '
                          'Brier score and log loss from uncalibrated probabilities and not defined for score-based outputs (--). The last two rows '
                          'decompose SBERT + GraphSAGE $-$ SBERT + LR into the difference due to the neural network without edges (SBERT + MLP '
                          '$-$ SBERT + LR) and the difference due to the edges (SBERT + GraphSAGE $-$ SBERT + MLP); the two rows sum to the '
                          'SBERT + LR row. $^{*}$Score-based output.'),
        'graphs': (t3_graphs, 'Graph ablation: information carried by each graph alone and added to the text features',
                   ['Graph', 'LP AUC', 'LP AP', '$\\Delta$F1', '$\\Delta$AUC', '$\\Delta$AP', '$\\Delta$WSS@0.95', '$\\Delta$Brier'],
                   'LP AUC and LP AP: label propagation on each graph using the training labels only, without text (means over the 25 '
                   'test folds, $\\pm$ standard deviations below). $\\Delta$: SBERT + GraphSAGE on each graph minus SBERT + MLP (no '
                   'edges); mean paired differences over the 25 test folds, with 95\\% confidence intervals from the corrected resampled '
                   '$t$-test in brackets below. Differences whose interval excludes zero are in bold; no adjustment for multiple comparisons. '
                   f'Sensitivity to $k$ in Fig.~\\ref{{fig:k_sensitivity{S}}}.'),
        'k_sensitivity': (t_k, 'Sensitivity of SBERT + GraphSAGE on the combined graph to the number of semantic neighbours $k$ (5, 10, 20), with the effect of the edges relative to SBERT + MLP',
                          ['Graph', 'AUC', 'AP', 'WSS@0.95', 'Brier', '$\\Delta$AUC', '$\\Delta$AP', '$\\Delta$WSS@0.95'],
                          'AUC, AP, WSS@0.95 and Brier score (uncalibrated): means $\\pm$ standard deviations across the 25 test folds. Each '
                          'article is linked to its $k$ most similar candidates (cosine similarity of the SBERT embeddings) and vice versa; the '
                          'citation edges are the same for every $k$. $\\Delta$: combined graph with the given $k$ minus no edges (SBERT + MLP), '
                          'same features, folds and hyperparameter grid. ' + PAIRED_NOTE + ' $k = 10$ was fixed before the experiments and is used '
                          f'in all other analyses; the same differences are plotted in Fig.~\\ref{{fig:k_sensitivity{S}}}.'),
        'architectures': (t4_architectures, 'Effect of the edges in three graph neural network architectures (GraphSAGE, GCN and GAT): each architecture without edges and on the combined graph',
                          ['Architecture and graph', 'AUC', 'AP', 'WSS@0.95', 'Brier', 'Log loss', 'Failed folds'],
                          'All architectures have two layers, use the same SBERT features and the same grid of eight hyperparameter settings '
                          '(selected in each fold by validation log loss). GraphSAGE combines each article with the mean of its neighbours; GCN '
                          'uses a symmetric-normalised sum over the neighbourhood with self-loops; GAT weights the neighbours by learned attention. '
                          'No edges: the same architecture applied to the article\'s own features only. Combined graph: citation and semantic '
                          '($k = 10$) edges. Rows without $\\Delta$: means $\\pm$ standard deviations across the 25 test folds (Brier score and log '
                          'loss uncalibrated). Rows \\textit{Combined $-$ no edges}: ' + PAIRED_NOTE[0].lower() + PAIRED_NOTE[1:] + ' Failed folds: '
                          'number of folds in which the validation log loss of the selected model was not lower than that of a constant prediction '
                          'equal to the training prevalence, i.e. the model did not learn beyond the majority class.'),
        'workload': (t5_workload, 'Screening workload at high recall: work saved at 99\\% recall, true negative rate at 95\\% recall, and recall achieved on the test fold with a stopping threshold fixed on the validation fold',
                     ['Model', 'WSS@0.99', 'TNR@95\\% recall', 'Test recall', 'Lowest fold', 'Folds $<$ 0.95', 'Excluded'],
                     'Means $\\pm$ standard deviations across the 25 test folds. WSS@0.99: work saved over sampling at 99\\% recall (WSS@0.95 is '
                     f'reported in Table~\\ref{{tab:main{S}}}). TNR@95\\% recall: proportion of irrelevant articles ranked below the point at which '
                     '95\\% of the relevant articles have been found (normalised WSS; Kusa et al., 2023). The last four columns evaluate a stopping '
                     'threshold fixed in advance: in each fold, the highest threshold at which recall on the validation fold reaches 0.95 is applied '
                     'once to the test fold. Test recall: recall achieved on the test fold (mean $\\pm$ standard deviation); lowest fold: minimum test recall over the 25 folds; folds $<$ 0.95: number '
                     'of the 25 folds in which the 95\\% target was missed; excluded: proportion of test articles scoring below the threshold, i.e. not screened. '
                     '$^{*}$Score-based output.'),
        'calibration': (t6_calibration, 'Accuracy and calibration of the predicted probabilities without recalibration and after temperature or Platt scaling fitted on the validation fold',
                        ['Model', 'MAE'] + sum([[f'Brier ({h})', f'Log loss ({h})', f'Intercept ({h})', f'Slope ({h})']
                                                for h in ('none', 'temperature', 'Platt')], []),
                        'Temperature scaling (one parameter: $p\' = \\sigma(\\mathrm{logit}(p)/T)$) and Platt scaling (two parameters: '
                        '$p\' = \\sigma(a\\,\\mathrm{logit}(p) + b)$) were fitted by maximum likelihood on the validation fold and applied once to '
                        'the test fold of the same split. Brier score, log loss and mean absolute error (MAE, uncalibrated; not a proper scoring '
                        'rule, reported for comparison with the first version of the manuscript) are means across the 25 test folds. Calibration '
                        'intercept (calibration-in-the-large: logistic regression of the observed label with logit($p$) as an offset, ideal 0) and slope '
                        '(logistic regression of the observed label on logit($p$), ideal 1) are estimated from the test predictions pooled within each repetition, and averaged over the five repetitions. Both '
                        'calibrations are monotone transformations, so AUC, AP, WSS and the classification at the validation-selected threshold are '
                        'unchanged. Score-based models do not output probabilities and are not shown. Paired rows: ' + PAIRED_NOTE[0].lower()
                        + PAIRED_NOTE[1:]),
        'protocol_b': (t7_protocol_b, 'Sensitivity of the results to using the seed papers as labelled training examples (protocol B minus protocol A)',
                       ['Model', '$\\Delta$AUC', '$\\Delta$AP', '$\\Delta$WSS@0.95', '$\\Delta$Brier'],
                       'Protocol A (main analysis): the seed papers only define the reference for the semantic ranking and are not used to train '
                       f'any model. Protocol B: the seed papers ({seeds[0]}, {seeds[1]} and {seeds[2]} in Case Studies 1, 2 and 3) are added to '
                       'every training fold as relevant examples, and the graphs are rebuilt over the candidates and the seeds; validation and test '
                       'folds are unchanged and seeds are never evaluated. Rows above the last are protocol B minus protocol A for the same model. '
                       'The last row is the effect of the edges (SBERT + GraphSAGE $-$ SBERT + MLP) under protocol B, to be compared with the '
                       f'corresponding row of Table~\\ref{{tab:paired_models{S}}}. ' + PAIRED_NOTE + ' $^{*}$Score-based output.')}
    fn, cap, header, note = spec[key]
    cap = cap + (f' ({tag})' if tag else '') + '.'
    ncol = len(header)
    L = [r'\begin{table}[H]', r'\centering', rf'\caption{{{cap}}}', rf'\label{{tab:{key}{S}}}', r'\resizebox{\textwidth}{!}{%',
         r'\begin{threeparttable}', rf'\begin{{tabular}}{{l{"c" * (ncol - 1)}}}', r'\hline',
         ' & '.join(rf'\textbf{{{h}}}' for h in header) + r' \\', r'\hline']
    for i, c in enumerate(cases):
        if i:
            L.append(r'\hline')
        name = f'({"abc"[i]}) Case Study {i + 1}' + (' (original abstracts only)' if c.endswith('orig') and not ORIG_MAIN else '')
        L.append(rf'\multicolumn{{{ncol}}}{{l}}{{\textbf{{{name}}}}} \\')
        for r in fn(c, Ds[c]):
            assert isinstance(r, str) or len(r) == ncol, (key, c, len(r), ncol)
            L.append(rf'\multicolumn{{{ncol}}}{{l}}{{\quad\textit{{{r[1:]}}}}} \\' if isinstance(r, str) else ' & '.join(r) + r' \\')
        print(f'  {key} {c}', flush=True)
    L += [r'\hline', r'\end{tabular}', r'\begin{tablenotes}[flushleft]', r'\footnotesize', rf'\item \textit{{Note:}} {note}',
          r'\end{tablenotes}', r'\end{threeparttable}', r'}', r'\end{table}']
    return '\n'.join(L) + '\n'


# ------------------------------------------------------------------ Table 1: data and graph characteristics
GRAPH_DIR = Path(__file__).resolve().parents[1] / 'graph_knn/results'


def table1(cases, Ds, tag, S):
    """Table 1: candidate pools, metadata availability and the three graphs (k = 10), one column per case study."""
    import csv as _csv
    from common import SYNERGY
    col = {}
    N = lambda v: f'{int(v):,}'
    P = lambda v, d: f'{int(v):,} ({100 * v / d:.1f}\\%)'
    F = lambda v, d=2: f'{float(v):.{d}f}'
    for c in cases:
        D = Ds[c]; y = D['y']; n = len(y); pos = int(y.sum()); pi = pos / n
        G = {r['graph']: r for r in _csv.DictReader(open(GRAPH_DIR / c / 'graph_statistics.csv', encoding='utf-8-sig'))}
        meta = json.loads((GRAPH_DIR / c / 'metadata.json').read_text())
        if c == 'case1':
            rows = json.loads((Path(__file__).resolve().parents[1] / 'data_v2/case1/evaluation_datasets.json').read_text())['case1']
            title_only = np.array([not r['AB'].strip() for r in rows])
            noref = meta['missing_reflist'] + meta.get('reflist_without_doi', 0)
        else:
            cand = list(_csv.DictReader(open(SYNERGY[c]['split'] / 'candidates.csv', encoding='utf-8')))
            title_only = np.array([r['has_abstract'] == '0' for r in cand]); noref = meta['missing_reflist']
        assert len(title_only) == n
        seeds = json.loads((RESULTS / c / 'protocolB_info.json').read_text())['seeds']
        chance = pi ** 2 + (1 - pi) ** 2
        col[c] = {'nodes': N(n), 'rel': P(pos, n), 'seeds': str(seeds),
                  'title_only': P(title_only.sum(), n), 'title_only_rel': P((title_only & (y == 1)).sum(), pos),
                  'no_doi': P(meta['missing_doi'], n), 'no_ref': P(noref, n)}
        for g in ('citation', 'semantic_k10', 'combined_k10'):
            r = G[g]; e = int(r['edges'])
            assert abs(float(r['mean_degree']) - 2 * e / n) < 1e-6
            col[c].update({f'{g}_edges': N(e), f'{g}_ratio': f'1 : {e / n:.2f}', f'{g}_deg': F(r['mean_degree']),
                           f'{g}_iso': P(int(r['isolated']), n), f'{g}_iso_rel': P(int(r['isolated_rel']), pos),
                           f'{g}_iso_irr': P(int(r['isolated_irr']), n - pos),
                           f'{g}_h': F(r['h'], 3), f'{g}_hc': F(chance, 3),
                           f'{g}_rr': F(r['relnb_rel'], 3), f'{g}_ri': F(r['relnb_irr'], 3), f'{g}_pi': F(pi, 3),
                           f'{g}_lift': F(float(r['relnb_rel']) / pi, 1)})
        ce = int(G['combined_k10']['edges'])
        col[c].update({'shared': N(G['combined_k10']['shared']),
                       'cit_new': P(int(G['combined_k10']['citation_only_new']), ce)})
    names = {'case1': 'Author-built corpus', 'case2orig': r'SYNERGY+: \texttt{van\_Ballegooijen\_2024}',
             'case3orig': r'SYNERGY+: \texttt{Viguie\_2020}', 'case2': r'SYNERGY+: \texttt{van\_Ballegooijen\_2024}',
             'case3': r'SYNERGY+: \texttt{Viguie\_2020}'}
    nc = len(cases) + 1
    L = [r'\begin{table}[H]', r'\centering',
         r'\caption{Candidate pools and the graphs built over them: pool size and metadata availability, and for the citation graph, the '
         r'semantic graph ($k = 10$) and their combination, the number of edges, connectivity and label homophily'
         + (f' ({tag})' if tag else '') + '.}', rf'\label{{tab:graph_characteristics{S}}}', r'\resizebox{\textwidth}{!}{%',
         r'\begin{threeparttable}', r'\begin{tabular}{l' + 'r' * len(cases) + '}', r'\hline',
         r'\textbf{Characteristic} & ' + ' & '.join(rf'\textbf{{Case Study {i + 1}}}' for i in range(len(cases))) + r' \\',
         ' & ' + ' & '.join(names[c] for c in cases) + r' \\', r'\hline']
    row = lambda name, key: L.append(name + ' & ' + ' & '.join(col[c][key] for c in cases) + r' \\')
    head = lambda t: L.extend([r'\hline', rf'\multicolumn{{{nc}}}{{l}}{{\textbf{{{t}}}}} \\'])
    L.append(rf'\multicolumn{{{nc}}}{{l}}{{\textbf{{(a) Candidate pool}}}} \\')
    row(r'\quad Candidate articles (nodes)', 'nodes')
    row(r'\quad Relevant articles, $n$ (\%) [$=\pi$]', 'rel')
    row(r'\quad Seed papers (not in the pool or the graphs)', 'seeds')
    row(r'\quad Title only, no abstract, $n$ (\%)', 'title_only')
    row(r'\quad\quad of which relevant, $n$ (\% of relevant)', 'title_only_rel')
    row(r'\quad No DOI, $n$ (\%)', 'no_doi')
    row(r'\quad No usable reference list, $n$ (\%)', 'no_ref')
    for t, g in [('(b) Citation graph', 'citation'), ('(c) Semantic graph ($k = 10$ nearest neighbours)', 'semantic_k10'),
                 ('(d) Combined graph (citation + semantic)', 'combined_k10')]:
        head(t)
        L.append(rf'\multicolumn{{{nc}}}{{l}}{{\quad\textit{{Size and connectivity}}}} \\')
        row(r'\quad Edges', f'{g}_edges')
        if g == 'combined_k10':
            row(r'\quad\quad in both graphs', 'shared')
            row(r'\quad\quad citation edges not in the semantic graph, $n$ (\% of edges)', 'cit_new')
        row(r'\quad Articles : edges', f'{g}_ratio')
        row(r'\quad Mean degree (neighbours per article)', f'{g}_deg')
        if g == 'citation':
            row(r'\quad Articles without any edge, $n$ (\%)', f'{g}_iso')
            row(r'\quad\quad relevant, $n$ (\% of relevant)', f'{g}_iso_rel')
            row(r'\quad\quad irrelevant, $n$ (\% of irrelevant)', f'{g}_iso_irr')
        L.append(rf'\multicolumn{{{nc}}}{{l}}{{\quad\textit{{Label homophily}}}} \\')
        row(r'\quad Same-label edge share, observed', f'{g}_h')
        row(r'\quad Same-label edge share, expected by chance', f'{g}_hc')
        row(r'\quad Relevant share among neighbours of relevant articles', f'{g}_rr')
        row(r'\quad Relevant share among neighbours of irrelevant articles', f'{g}_ri')
        row(r'\quad Expected relevant share under random linking ($\pi$)', f'{g}_pi')
        row(r'\quad Enrichment of relevant neighbours (relevant share $\div\ \pi$)', f'{g}_lift')
    note = (r'\item \textit{Note:} Descriptive statistics over the full candidate pool; not used to select $k$ or any other setting. '
            r'Seed papers are excluded. Abstracts in Case Studies 2 and 3 are as distributed in SYNERGY+; none were retrieved from other sources. '
            r'Reference lists are unusable if missing or, in Case Study 1, without DOIs. Semantic links are undirected, so the mean '
            r'degree exceeds $k$. In the combined graph, pairs linked by both edge types are counted once here but twice in '
            r'aggregation and label propagation. Articles : edges: edges per article; mean degree: neighbours per article '
            r'($= 2 \times$ edges per article). Same-label edge share expected under random linking: $\pi^2+(1-\pi)^2$. Relevant '
            r'share among neighbours: mean proportion of relevant neighbours, computed separately for relevant and irrelevant '
            r'articles with at least one edge. Enrichment: relevant share among neighbours of relevant articles divided by $\pi$; '
            r'values above 1 indicate more relevant--relevant links than expected by chance.')
    L += [r'\hline', r'\end{tabular}', r'\begin{tablenotes}[flushleft]', r'\footnotesize', note,
          r'\end{tablenotes}', r'\end{threeparttable}', r'}', r'\end{table}']
    return '\n'.join(L) + '\n'


# ------------------------------------------------------------------ figure captions
def figure_captions(cases, Ds, sfx):
    """Captions of the combined figures. Panels: one row per case study; letters run row by row."""
    if MF.LOGIT_X:
        AXIS = ('The threshold axis is on the logit scale in all panels. Dotted vertical line: threshold 0.5; dashed vertical line: '
                'proportion of relevant articles $\\pi$.')
    else:
        AXIS = ('Dotted vertical line: threshold 0.5. In Case Studies 2 and 3 the threshold axis is logarithmic and the dashed vertical '
                'line marks the proportion of relevant articles $\\pi$.')
    seeds = [json.loads((RESULTS / c / 'protocolB_info.json').read_text())['seeds'] for c in cases]
    pooled = ('For each of the five repetitions of cross-validation, the test predictions of its five folds (each article once) are '
              'pooled into one curve, and the five curves are averaged')
    rows3 = 'Case Study 1 (a--c), Case Study 2 (d--f) and Case Study 3 (g--i)'
    models = ', '.join(clean_label(l) for _, l in MAIN_PROB)
    return {
        'k_sensitivity': (
            'Sensitivity of the effect of the edges to the number of semantic neighbours $k$. Paired differences between SBERT + GraphSAGE '
            'on the combined citation and semantic graph built with $k = 5$, 10 or 20 and the same model without edges (SBERT + MLP), in '
            '(a) AUC, (b) AP and (c) WSS@0.95. Points are mean differences across the 25 test folds; error bars are 95\\% confidence intervals '
            'from the corrected resampled $t$-test (Nadeau and Bengio, 2003). The three case studies are offset horizontally for legibility. '
            '$k = 10$ was fixed before the experiments and is used in all other analyses' + sfx + '.'),
        'roc_pr': (
            'Receiver operating characteristic (ROC) curves (a, c, e) and interpolated precision--recall curves (b, d, f) of all models in '
            'Case Study 1 (a, b), Case Study 2 (c, d) and Case Study 3 (e, f). ' + pooled + ' on a common grid of false positive rates or '
            'recall values. Interpolated precision at recall $r$ is the highest precision at any recall $\\geq r$. Dashed lines: random ranking '
            '(ROC) and the proportion of relevant articles $\\pi$ (precision--recall). Score-based models are included because both curves '
            'depend only on the ranking' + sfx + '.'),
        'calibration': (
            'Calibration of the predicted probabilities (without recalibration) of the six models that output probabilities. Columns, from left to right: ' + models
            + '; rows: Case Study 1 (a--f), Case Study 2 (g--l) and Case Study 3 (m--r). Upper part of each panel: observed proportion of '
            'relevant articles against the predicted probability, both on a logit scale. The line is a smooth calibration curve (logistic '
            'regression of the observed label on a restricted cubic spline of logit($p$) with four knots at the 5th, 35th, 65th and 95th '
            'percentiles), shown between the 0.5th and 99.5th percentiles of the predicted probabilities; the shaded band is a pointwise 95\\% '
            'percentile interval from 200 bootstrap resamples of articles, in which all predictions of an article are resampled together. '
            'Points: mean predicted probability against observed proportion in ten groups of predictions, formed in order of predicted probability '
            'so that each group contains the same number of relevant articles. Dashed line: perfect calibration. Lower part of each panel: number '
            'of test predictions by predicted probability (logarithmic count axis). The test predictions of all 25 folds are pooled, so each article '
            'contributes five predictions (one per repetition). Calibration intercepts and slopes are given in Table~\\ref{tab:calibration'
            + SUF + '}' + sfx + '.'),
        'learning_curve': (
            'Learning curves: AP (a, d, g), WSS@0.95 (b, e, h) and Brier score of the uncalibrated probabilities (c, f, i) against the share '
            'of the candidate pool used as labelled training data, for ' + rows3.replace(' (a--c)', ' (a--c)') + '. Within each of the 25 '
            'folds, the training set was subsampled, stratified by label, to 5, 10, 20 or 40\\% of the candidate pool; the validation and '
            'test folds were unchanged, and hyperparameters (and, for fine-tuned SBERT, the number of epochs) were selected on the validation fold '
            'exactly as with the full training set. The rightmost point (64\\%) is the full '
            'training set. In the graph models the removed training articles remain in the graph as unlabelled nodes; the TF--IDF vocabulary '
            'is fitted on the subsampled training texts. The SBERT semantic ranking and Qwen2.5-0.5B (zero-shot) use no training labels and are '
            'shown as horizontal lines without markers. Lines are means across the 25 test folds; shaded bands show $\\pm 1$ standard '
            'deviation across folds for SBERT + LR, SBERT + GraphSAGE and SBERT + MLP (no edges). The SBERT semantic ranking, TF--IDF + SVM, '
            'Qwen2.5-0.5B and label propagation return scores rather than probabilities, so no Brier score is shown for them'
            + sfx + '.'),
        'seed_sensitivity': (
            'Sensitivity of the SBERT semantic ranking to the choice and number of seed papers: AUC (a, d, g), AP (b, e, h) and WSS@0.95 '
            '(c, f, i) for ' + rows3 + '. For one seed every seed paper is used in turn; for 3, 5 and 10 seeds, 20 distinct random subsets '
            'are drawn. Each subset defines one centroid per seed group present (Case Study 1: application domains; Case Study 2: direct and '
            'indirect psychotherapy; Case Study 3: a single group), and candidates are ranked by their maximum cosine similarity to the '
            'centroids. Each subset is evaluated on the 25 test folds; points are means across subsets of the fold-averaged metric and error '
            'bars $\\pm 1$ standard deviation across subsets. Dashed horizontal line: SBERT semantic ranking with all seed papers (' + f'{seeds[0]}, {seeds[1]} and {seeds[2]}'
            + ' in Case Studies 1, 2 and 3). Dotted horizontal lines: supervised SBERT + LR and SBERT + GraphSAGE (means across the 25 test folds), for reference' + sfx + '.'),
        'threshold_uncalibrated': (
            'Precision (a, d, g), recall (b, e, h) and F1 score (c, f, i) of the six models that output probabilities as functions of the classification '
            'threshold applied to the uncalibrated predicted probabilities, for ' + rows3 + '. Lines are means across the 25 test folds; '
            'precision is shown only at thresholds at which at least 13 of the 25 folds classify at least one article as relevant. ' + AXIS + ' The figure is descriptive: all threshold-dependent results in the tables use a threshold '
            'selected on the validation fold' + sfx + '.'),
        'threshold_ablation': (
            'Precision (a, d, g), recall (b, e, h) and F1 score (c, f, i) as functions of the classification threshold for the graph-ablation variants of SBERT + GraphSAGE and for SBERT + LR, '
            'for ' + rows3 + '. SBERT + MLP (no edges) is SBERT + GraphSAGE trained on a graph without '
            'edges, which reduces to a two-layer multilayer perceptron; it and the three SBERT + GraphSAGE variants share the SBERT features, '
            'folds, architecture and hyperparameter grid and differ only in the edges (none, citation only, semantic only with $k = 10$, '
            'or both). Thresholds '
            'are applied to the uncalibrated predicted probabilities. Lines are means across the 25 test folds; shaded bands show $\\pm 1$ '
            'standard deviation across folds for SBERT + GraphSAGE on the combined graph, SBERT + MLP (no edges) and SBERT + LR. Precision is averaged over '
            'the folds in which it is defined and shown only where at least 13 of the 25 folds classify at least one article as relevant. '
            + AXIS + ' Descriptive only: all threshold-dependent results in the tables use a threshold '
            'selected on the validation fold' + sfx + '.'),
        'threshold_calibrated': (
            'As Fig.~\\ref{fig:threshold_uncalibrated' + SUF + '}, for probabilities after Platt scaling fitted on the validation fold of each '
            'split: precision (a, d, g), recall (b, e, h) and F1 score (c, f, i) for ' + rows3 + sfx + '.')}


def clean_label(s):
    return s.replace('*', '')


# ------------------------------------------------------------------ project
TABLES = ['main', 'paired_models', 'graphs', 'k_sensitivity', 'architectures', 'workload', 'calibration', 'protocol_b']
def main(version, release=''):
    """release '' : all tables, outputs/overleaf_<version>/.
    release 'v2': without the exploratory graphs and without protocol B, written to outputs/overleaf_<version>_v2/ (the earlier
    release is not overwritten)."""
    global EXTRA, TABLES, ORIG_MAIN
    cases, tag = VERSIONS[version]; S = '_' + version
    if release:
        EXTRA = False; TABLES = [t for t in TABLES if t != 'protocol_b']; ORIG_MAIN = True; tag = ''
    D = OUT / (f'overleaf_{version}' + (f'_{release}' if release else ''))
    for f in (D.rglob('*') if D.exists() else []):          # empty the folder but keep it (deleting folders under OneDrive can race)
        if f.is_file():
            f.unlink()
    (D / 'tables').mkdir(parents=True, exist_ok=True); (D / 'figures').mkdir(exist_ok=True)
    Ds = {c: load_case(c) for c in cases}
    (D / 'tables' / 'graph_characteristics.tex').write_text(table1(cases, Ds, tag, S))
    for t in TABLES:
        (D / 'tables' / f'{t}.tex').write_text(build_table(t, cases, Ds, tag, S))
    global SUF
    SUF = S
    MF.LOGIT_X = (version == 'orig')   # original-abstract version: one logit threshold axis for all three case studies
    all_figures(cases, Ds, D / 'figures')
    if ORIG_MAIN:
        import make_flow; make_flow.main(D / 'figures' / 'record_flow.pdf')
    sfx = f' ({tag})' if tag else ''
    title = 'Results for Case Studies 1--3' + (r'\\[2pt]\large Case Studies 2 and 3 with original abstracts only (exploratory)' if tag else '')
    if ORIG_MAIN:
        title = 'Results for Case Studies 1--3'
    L = [r'\documentclass[11pt]{article}', r'\usepackage[a4paper,margin=2cm]{geometry}', r'\usepackage{graphicx}', r'\usepackage{float}',
         r'\usepackage{threeparttable}', r'\usepackage{amsmath,amssymb}', r'\usepackage[T1]{fontenc}', r'\usepackage{caption}',
         r'\usepackage{subcaption}', r'\captionsetup{font=small}', r'\usepackage{hyperref}', rf'\title{{{title}}}', r'\date{}',
         r'\begin{document}', r'\maketitle']
    if ORIG_MAIN:
        L.append(r'\noindent Case Study 1 is an author-built corpus of 315 candidate articles. Case Studies 2 and 3 are the '
                 r'\texttt{van\_Ballegooijen\_2024} (8,390 candidates) and \texttt{Viguie\_2020} (5,926 candidates) datasets of SYNERGY+ (version 3.0), '
                 r'used with the titles, abstracts and final inclusion labels as distributed, after removal of non-English records and records without a title or abstract. No missing abstracts were retrieved from '
                 r'other sources, so records without an abstract are represented by their title only (Case Study 2: 5,185 candidates, '
                 r'including 82 of the 164 relevant articles; Case Study 3: 3,964 candidates, including 194 of the 297 relevant articles; '
                 r'Table~\ref{tab:graph_characteristics' + S + r'}). All models are evaluated on the same 25 splits of five-fold stratified '
                 r'cross-validation repeated five times.')
    if tag:
        L.append(r'\noindent Case Study 1 is the author-built corpus and is identical to the main analysis. In Case Studies 2 and 3 everything '
                 r'(candidates, labels, 25 folds, seeds, reference lists and citation edges) is identical to the main analysis except the '
                 r'abstracts: only the abstracts distributed with the SYNERGY dataset are kept, and records whose abstract was retrieved later '
                 r'are represented by their title only (Case Study 2: 5,185 of 8,390 candidates and 82 of 164 relevant articles; Case Study 3: '
                 r'3,964 of 5,926 candidates and 194 of 297 relevant articles). This analysis was designed after the main analysis and is exploratory.')
    caps = figure_captions(cases, Ds, sfx)

    caps['record_flow'] = ('Construction of the candidate pools. Case Study 1: records retrieved and labelled by the authors at the '
                           'full-text stage; Case Studies 2 and 3: records released in SYNERGY+ (version 3.0) with the final inclusion '
                           'decisions of the original reviews. Each box gives the numbers of records excluded and included at the title/abstract '
                           'and full-text stages; full-text inclusion defines the relevant articles. Seed papers are removed from the pools. '
                           'Dashed boxes show the searches that produced the records, with counts for Case Studies 2 and 3 as reported by '
                           'the original reviews.')
    def fig(name, width='\\textwidth'):
        return [r'\begin{figure}[H]', r'\centering', rf'\includegraphics[width={width}]{{figures/{name}.pdf}}',
                rf'\caption{{{caps[name]}}}', rf'\label{{fig:{name}{S}}}', r'\end{figure}']
    L += [r'\tableofcontents', r'\clearpage', r'\section{Tables}'] + (fig('record_flow') if ORIG_MAIN else []) + [r'\input{tables/graph_characteristics}']
    for t in TABLES:
        L.append(rf'\input{{tables/{t}}}')
        if t == 'k_sensitivity':
            L += fig('k_sensitivity')                      # k sensitivity belongs to the graph ablation
    L += [r'\clearpage', r'\section{Figures}'] + fig('roc_pr', '0.95\\textwidth') + [r'\clearpage'] + fig('calibration') + [r'\clearpage']
    L += fig('learning_curve') + [r'\clearpage'] + fig('seed_sensitivity') + [r'\clearpage']
    L += fig('threshold_uncalibrated') + [r'\clearpage'] + fig('threshold_calibrated') + [r'\clearpage'] + fig('threshold_ablation')
    L.append(r'\end{document}')
    tex = '\n'.join(L) + '\n'; (D / 'main.tex').write_text(tex)
    alltex = tex + ''.join((D / 'tables' / f'{t}.tex').read_text() for t in ['graph_characteristics'] + TABLES)
    b, e = re.findall(r'\\begin\{(\w+)\}', alltex), re.findall(r'\\end\{(\w+)\}', alltex)
    assert sorted(b) == sorted(e) and alltex.count('{') - alltex.count(r'\{') == alltex.count('}') - alltex.count(r'\}')
    refs = set(re.findall(r'\\ref\{([^}]+)\}', alltex)); labels = set(re.findall(r'\\label\{([^}]+)\}', alltex))
    assert refs <= labels, refs - labels
    z = D.with_suffix('.zip')
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(D.rglob('*')):
            if p.is_file() and p.suffix != '.png':                # PNG previews are not needed in Overleaf
                zf.write(p, p.relative_to(D))
    print(f'{len(TABLES) + 1} tables, {8 if ORIG_MAIN else 7} figures ->', z, f'{z.stat().st_size // 1024} KB')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else '')
