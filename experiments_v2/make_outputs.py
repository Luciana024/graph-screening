"""All tables and figures for one case study, from stored predictions (no training).

Writes LaTeX tables and PNG/PDF figures to experiments_v2/outputs/<case>/:
  table_ablation            GraphSAGE on each graph (absolute values)
  table_paired              paired differences with 95% intervals (corrected resampled t-test)
  table_architectures       GraphSAGE / GCN / GAT with and without edges, incl. failed folds
  table_edges_within_arch   combined graph minus no edges, per architecture
  table_k_sensitivity       GraphSAGE on combined graphs with k = 5, 10, 20
  table_graph_information   label propagation AUC (predictive) and Delta vs no edges (complementary)
  table_workload            WSS@0.95, WSS@0.99, TNR at 95% recall, MAE, calibration intercept/slope
  table_recall_target       validation-chosen 95%-recall thresholds applied to the test folds
  table_calibration         uncalibrated vs temperature vs Platt (Brier, log loss, slope)
  table_bootstrap_ci        conditional 95% intervals (article-level bootstrap, 2,000 resamples)
  table_learning_curve      learning curves with Delta1 = GraphSAGE - MLP, Delta2 = GraphSAGE - SBERT+LR
  table_protocol_b          protocol A vs B (seeds as training positives)
  fig_reliability, fig_roc_pr, fig_learning_curve, fig_seed_sensitivity
Probability metrics use uncalibrated predictions unless stated. Missing models are skipped.
Usage: python make_outputs.py case1|case2|case3
"""
import json, math, sys
from pathlib import Path
import numpy as np
from scipy import stats
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss, precision_recall_curve,
                             precision_recall_fscore_support, roc_auc_score, roc_curve)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import RESULTS, load_case, platt_fit, platt_apply, calibration_intercept_slope, wss_at, tnr_at_recall
from make_main_table import f1_threshold

EPS = 1e-6
INK, MUTED, GRID_C = '#1f1f1e', '#6b6a63', '#e4e3de'
PAL = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
LS = ['-', '-', '--', '-.', ':', (0, (5, 1, 1, 1)), (0, (3, 1)), (0, (1, 1))]
# Order used in every table and figure: the proposed model first, then the same model without edges, then the text
# baselines with probability output, then the models with score output (no Brier score or log loss).
MAIN_PROB = [('gnn_sage_combined_k10', 'SBERT + GraphSAGE'), ('gnn_sage_none', 'SBERT + MLP (no edges)'), ('sbert_lr', 'SBERT + LR'),
             ('tfidf_lr', 'TF--IDF + LR'), ('specter2_lr', 'SPECTER2 + LR'), ('finetuned_sbert', 'Fine-tuned SBERT')]
MAIN_SCORE = [('sbert_seed_ranking', 'SBERT (semantic ranking)*'), ('tfidf_svm', 'TF--IDF + SVM*'),
              ('llm_qwen05b_zeroshot', 'Qwen2.5-0.5B (zero-shot)*'), ('label_propagation_combined_k10', 'Label propagation*')]
MAIN_ALL = MAIN_PROB + MAIN_SCORE
MODEL_GROUP = {'gnn_sage_combined_k10': 'Proposed model', 'gnn_sage_none': 'Same model without edges',
               'sbert_lr': 'Text baselines with probability output', 'tfidf_lr': 'Text baselines with probability output',
               'specter2_lr': 'Text baselines with probability output', 'finetuned_sbert': 'Text baselines with probability output',
               **{m: 'Baselines with score output' for m, _ in MAIN_SCORE}}
GRAPHS = [('none', 'No edges (MLP)'), ('citation', 'Citation only'), ('semantic_k10', 'Semantic only (SBERT kNN)'),
          ('combined_k10', 'Citation + semantic (proposed)')]
EXTRA_GRAPHS = [('tfidf_k10', 'TF--IDF semantic kNN'), ('bc3', 'Bibliographic coupling')]


# ------------------------------------------------------------------ loading
def folds(case, model):
    fs = sorted((RESULTS / case / model).glob('fold_*.json'))
    return [json.loads(f.read_text()) for f in fs] if len(fs) == 25 else None


def scores(r):
    return np.array(r.get('p_raw', r.get('score'))), np.array(r['y'])


def fold_metrics(r):
    """Per-fold metrics incl. validation-threshold P/R/F1 and uncalibrated probability metrics."""
    m = dict(r.get('metrics_raw', r.get('metrics')))
    sv = np.array(r.get('p_val_raw', r.get('score_val'))); yv = np.array(r['y_val']); st, yt = scores(r)
    t = f1_threshold(yv, sv)
    p, rc, f, _ = precision_recall_fscore_support(yt, st >= t, average='binary', zero_division=0)
    m.update(precision=p, recall=rc, f1=f)
    return m


def metric_arrays(case, model, keys):
    F = folds(case, model)
    if F is None:
        return None
    ms = [fold_metrics(r) for r in F]
    return {k: np.array([m.get(k, np.nan) for m in ms], float) for k in keys}


def paired(case, a, b, key, D):
    A, B = metric_arrays(case, a, [key]), metric_arrays(case, b, [key])
    if A is None or B is None:
        return None
    d = A[key] - B[key]
    if np.all(np.isnan(d)):
        return None
    J = len(d); ntr = len(D['splits'][0]['train']); nte = len(D['splits'][0]['test'])
    se = math.sqrt((1 / J + nte / ntr) * np.nanvar(d, ddof=1)); q = stats.t.ppf(.975, J - 1)
    return float(np.nanmean(d)), float(np.nanmean(d) - q * se), float(np.nanmean(d) + q * se)


def failed_folds(case, model):
    F = folds(case, model)
    if F is None or 'p_val_raw' not in F[0]:
        return None
    bad = 0
    for r in F:
        yv = np.array(r['y_val']); pv = np.clip(np.array(r['p_val_raw']), EPS, 1 - EPS)
        prior = np.clip(yv.mean(), EPS, 1 - EPS)
        base = -np.mean(yv * np.log(prior) + (1 - yv) * np.log(1 - prior))
        bad += -np.mean(yv * np.log(pv) + (1 - yv) * np.log(1 - pv)) >= base
    return int(bad)


# ------------------------------------------------------------------ LaTeX helpers
def fmt(v, d=2):
    return '--' if v is None or (isinstance(v, float) and np.isnan(v)) else f'{v:.{d}f}'


def ms(arr, d=2):
    return '--' if arr is None or np.all(np.isnan(arr)) else f'${np.nanmean(arr):.{d}f} \\pm {np.nanstd(arr, ddof=1):.{d}f}$'


def ci(t, d=3):
    if t is None:
        return '--'
    m, lo, hi = t; s = f'{m:+.{d}f}\\ [{lo:+.{d}f}, {hi:+.{d}f}]'
    return f'$\\mathbf{{{s}}}$' if lo > 0 or hi < 0 else f'${s}$'


def write_table(path, caption, label, header, rows, note, colspec=None):
    colspec = colspec or 'l' + 'c' * (len(header) - 1)
    note_ = note.replace(' *Score', ' $^{*}$Score')
    L = [r'\begin{table}[H]', r'\centering', rf'\caption{{{caption}}}', rf'\label{{{label}}}', r'\resizebox{\textwidth}{!}{%',
         r'\begin{threeparttable}', rf'\begin{{tabular}}{{{colspec}}}', r'\hline', ' & '.join(rf'\textbf{{{h}}}' for h in header) + r' \\', r'\hline']
    for r in rows:
        L.append(r'\hline' if r == 'HLINE' else (rf'\multicolumn{{{len(header)}}}{{l}}{{\textit{{{r[1:]}}}}} \\' if isinstance(r, str) else ' & '.join([r[0].replace('*', '$^{*}$')] + list(r[1:])) + r' \\'))
    L += [r'\hline', r'\end{tabular}', r'\begin{tablenotes}[flushleft]', r'\footnotesize', rf'\item \textit{{Note:}} {note_}',
          r'\end{tablenotes}', r'\end{threeparttable}', r'}', r'\end{table}']
    path.write_text('\n'.join(L) + '\n')


CASE_NAME = {'case1': 'Case Study 1', 'case2': 'Case Study 2', 'case3': 'Case Study 3',
             'case2orig': 'Case Study 2, original abstracts only', 'case3orig': 'Case Study 3, original abstracts only'}
STD = ['precision', 'recall', 'f1', 'roc_auc', 'average_precision', 'wss_at_0.95', 'brier', 'log_loss']
STD_H = ['Precision', 'Recall', 'F1', 'AUC', 'AP', 'WSS@0.95', 'Brier', 'Log loss']
STD_NOTE = ('Values are means $\\pm$ SD across 25 test folds. Precision, Recall and F1 use the threshold maximising F1 on the '
            'validation fold; Brier score and log loss use uncalibrated probabilities.')


def std_row(label, A):
    return [label] + [ms(A[k], 3 if k in ('brier', 'log_loss') else 2) for k in STD]


# ------------------------------------------------------------------ tables
def t_ablation(case, out, D):
    rows = []
    for g, lab in GRAPHS + EXTRA_GRAPHS:
        if g == EXTRA_GRAPHS[0][0]:
            rows.append('/Exploratory graphs')
        A = metric_arrays(case, f'gnn_sage_{g}', STD)
        if A is not None:
            rows.append(std_row(lab, A))
    write_table(out / 'table_ablation.tex', f'Graph ablation, GraphSAGE with SBERT features ({CASE_NAME[case]}).', f'tab:ablation_{case}',
                ['Graph'] + STD_H, rows, STD_NOTE + ' All variants share features, folds and the hyperparameter grid and differ only in edges. '
                'The TF--IDF semantic and bibliographic-coupling graphs are exploratory analyses added after the main results.')


def t_paired(case, out, D):
    keys = [('recall', 'Recall'), ('f1', 'F1'), ('roc_auc', 'AUC'), ('average_precision', 'AP'), ('wss_at_0.95', 'WSS@0.95'), ('brier', 'Brier'), ('log_loss', 'Log loss')]
    comps = [('/Training procedure and model (same SBERT features)', None, None),
             ('SBERT + GraphSAGE $-$ SBERT + LR', 'gnn_sage_combined_k10', 'sbert_lr'),
             ('SBERT + MLP $-$ SBERT + LR', 'gnn_sage_none', 'sbert_lr'),
             ('/Edges (same GraphSAGE model): graph $-$ no edges', None, None)] + \
            [(lab, f'gnn_sage_{g}', 'gnn_sage_none') for g, lab in GRAPHS[1:] + EXTRA_GRAPHS]
    rows = []
    for lab, a, b in comps:
        if a is None:
            rows.append(lab); continue
        rows.append([lab] + [ci(paired(case, a, b, k, D)) for k, _ in keys])
    write_table(out / 'table_paired.tex', f'Paired differences across the 25 folds ({CASE_NAME[case]}).', f'tab:paired_{case}',
                ['Comparison'] + [f'$\\Delta${h}' for _, h in keys], rows,
                'Mean paired differences with 95\\% intervals from the corrected resampled $t$-test (Nadeau and Bengio); no adjustment for '
                'multiple comparisons; bold intervals exclude zero. Recall and F1 at the validation-selected threshold; Brier and log loss '
                'from uncalibrated probabilities. Positive differences favour the first model, except for Brier score and log loss, '
                'where negative differences favour the first model.')


def t_architectures(case, out, D):
    keys = ['roc_auc', 'average_precision', 'wss_at_0.95', 'brier', 'log_loss']
    rows, drows = [], []
    for arch, name in [('sage', 'GraphSAGE'), ('gcn', 'GCN'), ('gat', 'GAT')]:
        for g, gl in [('combined_k10', 'Combined'), ('none', 'No edges')]:
            A = metric_arrays(case, f'gnn_{arch}_{g}', keys)
            if A is not None:
                rows.append([name, gl] + [ms(A[k], 3 if k in ('brier', 'log_loss') else 2) for k in keys] + [str(failed_folds(case, f'gnn_{arch}_{g}'))])
        drows.append([name] + [ci(paired(case, f'gnn_{arch}_combined_k10', f'gnn_{arch}_none', k, D)) for k in keys])
    h = ['AUC', 'AP', 'WSS@0.95', 'Brier', 'Log loss']
    write_table(out / 'table_architectures.tex', f'Graph neural network architectures with and without edges ({CASE_NAME[case]}).',
                f'tab:arch_{case}', ['Architecture', 'Graph'] + h + ['Failed folds'], rows,
                'Means $\\pm$ SD across 25 folds; every architecture uses the same 8-setting hyperparameter grid chosen by validation log loss. '
                'A fold counts as failed when the validation log loss of the selected model is not lower than that of a constant prediction '
                'of the training prevalence (the model did not learn beyond the majority class).', colspec='llcccccc')
    write_table(out / 'table_edges_within_arch.tex', f'Effect of edges within each architecture: combined graph minus no edges ({CASE_NAME[case]}).',
                f'tab:edges_arch_{case}', ['Architecture'] + [f'$\\Delta${x}' for x in h], drows,
                'Mean paired differences with 95\\% intervals (corrected resampled $t$-test); bold intervals exclude zero.')


def t_k(case, out, D):
    keys = ['roc_auc', 'average_precision', 'wss_at_0.95', 'brier', 'log_loss']
    rows = []
    for k in (5, 10, 20):
        A = metric_arrays(case, f'gnn_sage_combined_k{k}', keys)
        if A is not None:
            rows.append([f'$k = {k}$' + (' (main)' if k == 10 else '')] + [ms(A[x], 3 if x in ('brier', 'log_loss') else 2) for x in keys])
    write_table(out / 'table_k_sensitivity.tex', f'Sensitivity of SBERT + GraphSAGE to $k$ in the semantic kNN graph ({CASE_NAME[case]}).',
                f'tab:k_{case}', ['Semantic graph', 'AUC', 'AP', 'WSS@0.95', 'Brier', 'Log loss'], rows,
                'Combined citation and semantic graphs; $k = 10$ was fixed before the experiments. Means $\\pm$ SD across 25 folds.')


def t_graph_information(case, out, D):
    rows = []
    for g, lab in GRAPHS[1:] + EXTRA_GRAPHS:
        lp = metric_arrays(case, f'label_propagation_{g}', ['roc_auc', 'average_precision'])
        rows.append([lab, ms(lp['roc_auc']) if lp else '--', ms(lp['average_precision']) if lp else '--'] +
                    [ci(paired(case, f'gnn_sage_{g}', 'gnn_sage_none', k, D)) for k in ('roc_auc', 'average_precision', 'wss_at_0.95')])
    write_table(out / 'table_graph_information.tex', f'Predictive and complementary information of each graph ({CASE_NAME[case]}).',
                f'tab:graphinfo_{case}', ['Graph', 'LP AUC', 'LP AP', '$\\Delta$AUC', '$\\Delta$AP', '$\\Delta$WSS@0.95'], rows,
                'LP: label propagation from training labels only (no text), the information the edges carry on their own. '
                '$\\Delta$: GraphSAGE on the graph minus GraphSAGE without edges (same SBERT features), the information the edges add '
                'to the text; 95\\% intervals from the corrected resampled $t$-test, bold if excluding zero.')


def pooled_calibration(case, model):
    """Calibration intercept/slope on predictions pooled within each repetition, averaged over the 5 repetitions."""
    F = folds(case, model)
    out = []
    for rep in range(5):
        p = np.concatenate([scores(r)[0] for r in F[rep * 5:(rep + 1) * 5]]); y = np.concatenate([scores(r)[1] for r in F[rep * 5:(rep + 1) * 5]])
        out.append(calibration_intercept_slope(y, np.clip(p, EPS, 1 - EPS)))
    return np.array(out)


def t_workload(case, out, D):
    rows = []
    for m, lab in MAIN_ALL:
        F = folds(case, m)
        if F is None:
            continue
        A = metric_arrays(case, m, ['wss_at_0.95', 'wss_at_0.99', 'tnr_at_recall_0.95', 'mae'])
        prob = F[0]['probabilistic']
        cal = pooled_calibration(case, m) if prob else None
        rows.append([lab, ms(A['wss_at_0.95']), ms(A['wss_at_0.99']), ms(A['tnr_at_recall_0.95']),
                     ms(A['mae'], 3) if prob else '--', fmt(cal[:, 0].mean()) if prob else '--', fmt(cal[:, 1].mean()) if prob else '--'])
    pi = D['prevalence']
    write_table(out / 'table_workload.tex', f'Screening workload, MAE and calibration ({CASE_NAME[case]}).', f'tab:workload_{case}',
                ['Model', 'WSS@0.95', 'WSS@0.99', 'TNR@95\\% recall', 'MAE', 'Cal. intercept', 'Cal. slope'], rows,
                f'Means $\\pm$ SD across 25 folds. TNR@95\\% recall is the normalised WSS of Kusa et al. (2023). The maximum WSS@0.95 is '
                f'$0.95(1-\\pi) = {0.95 * (1 - pi):.3f}$ ($\\pi = {pi:.3f}$). MAE is not a proper scoring rule and is reported for '
                'comparison with the first version only. Calibration intercept (ideal 0) and slope (ideal 1) are estimated on '
                'uncalibrated predictions pooled within each repetition and averaged over the five repetitions. *Score-based output.')


def t_recall_target(case, out, D):
    rows = []
    for m, lab in MAIN_ALL:
        F = folds(case, m)
        if F is None:
            continue
        rec, exc = [], []
        for r in F:
            sv = np.array(r.get('p_val_raw', r.get('score_val'))); yv = np.array(r['y_val']); st, yt = scores(r)
            pos = np.sort(sv[yv == 1])[::-1]; t = pos[math.ceil(0.95 * len(pos)) - 1]
            rec.append(np.mean(st[yt == 1] >= t)); exc.append(np.mean(st < t))
        rec = np.array(rec)
        rows.append([lab, ms(rec), fmt(rec.min()), f'{int((rec < 0.95).sum())}/25', ms(np.array(exc))])
    write_table(out / 'table_recall_target.tex', f'Thresholds selected on the validation fold to reach 95\\% recall, applied to the test fold ({CASE_NAME[case]}).',
                f'tab:recall_target_{case}', ['Model', 'Test recall', 'Lowest fold', 'Folds $<$ 0.95', 'Excluded'], rows,
                'In each fold, the highest threshold at which validation recall reaches 0.95 is applied once to the test fold. Excluded: '
                'share of test articles below the threshold, i.e. that would be excluded automatically. *Score-based output.')


def temperature(pv, yv):
    z = logit(np.clip(pv, EPS, 1 - EPS))
    return minimize_scalar(lambda T: log_loss(yv, np.clip(expit(z / T), EPS, 1 - EPS), labels=[0, 1]), bounds=(0.05, 20), method='bounded').x


def t_calibration(case, out, D):
    rows = []
    for m, lab in MAIN_PROB:
        F = folds(case, m)
        if F is None:
            continue
        res = {k: [] for k in ('raw', 'temp', 'platt')}
        for r in F:
            pv = np.array(r['p_val_raw']); yv = np.array(r['y_val']); pt, yt = scores(r)
            T = temperature(pv, yv)
            for k, p in (('raw', pt), ('temp', expit(logit(np.clip(pt, EPS, 1 - EPS)) / T)), ('platt', platt_apply(pt, platt_fit(pv, yv)))):
                p = np.clip(p, EPS, 1 - EPS); res[k].append((brier_score_loss(yt, p), log_loss(yt, p, labels=[0, 1])))
        row = [lab]
        for k in ('raw', 'temp', 'platt'):
            a = np.array(res[k]); row += [f'{a[:, 0].mean():.3f}', f'{a[:, 1].mean():.3f}']
        rows.append(row)
    write_table(out / 'table_calibration.tex', f'Post hoc calibration on the validation fold ({CASE_NAME[case]}).', f'tab:calibration_{case}',
                ['Model', 'Brier (none)', 'Log loss (none)', 'Brier (temperature)', 'Log loss (temperature)', 'Brier (Platt)', 'Log loss (Platt)'], rows,
                'Means across 25 test folds. Temperature scaling (one parameter) and Platt scaling (two parameters) are fitted on the '
                'validation fold of each test fold. All models were trained without class weights and tuned by validation log loss.')


class FoldCache:
    def __init__(self, y, s):
        o = np.argsort(-s, kind='stable'); self.o = o; self.y = y[o].astype(float); self.s = s[o]
        # tie groups (descending score)
        self.gend = np.r_[np.nonzero(np.diff(self.s))[0], len(s) - 1]
        self.gid = np.repeat(np.arange(len(self.gend)), np.diff(np.r_[-1, self.gend]))

    def metrics(self, w_orig, prob, p_orig=None, yo=None):
        w = w_orig[self.o].astype(float); y = self.y
        wp, wn = w * y, w * (1 - y); P, N = wp.sum(), wn.sum()
        if P == 0 or N == 0:
            return None
        G = len(self.gend)
        gp = np.bincount(self.gid, wp, G); gn = np.bincount(self.gid, wn, G)
        # AUC: positives beat negatives in lower-score groups, half credit for ties
        neg_below = N - np.cumsum(gn)
        auc = (gp * (neg_below + 0.5 * gn)).sum() / (P * N)
        tps = np.cumsum(gp); fps = np.cumsum(gn); prec = tps / np.maximum(tps + fps, 1e-300); rec = tps / P
        ap = np.sum(np.diff(np.r_[0, rec]) * prec)
        need = np.ceil(0.95 * P); cp = np.cumsum(wp); cw = np.cumsum(w)
        i = int(np.searchsorted(cp, need - 1e-9)); k = (cw[i] - w[i]) + (need - (cp[i] - wp[i]))
        Wt = w.sum(); out = {'roc_auc': auc, 'average_precision': ap, 'wss_at_0.95': (Wt - k) / Wt - 0.05}
        if prob:
            q = np.clip(p_orig, EPS, 1 - EPS)
            out['brier'] = np.sum(w_orig * (yo - q) ** 2) / Wt
            out['log_loss'] = -np.sum(w_orig * (yo * np.log(q) + (1 - yo) * np.log(1 - q))) / Wt
        return out


def t_bootstrap(case, out, D, B=2000):
    """Conditional intervals: articles resampled (all their test predictions together), models and folds fixed.
    Metrics on each resample use bootstrap counts as weights, identical to recomputing on the expanded sample."""
    rng = np.random.default_rng(20261112); n = len(D['y'])
    counts = rng.multinomial(n, np.ones(n) / n, size=B)
    keys = ['roc_auc', 'average_precision', 'wss_at_0.95', 'brier', 'log_loss']
    rows = []
    for m, lab in MAIN_ALL:
        F = folds(case, m)
        if F is None:
            continue
        prob = F[0]['probabilistic']
        per = [(np.array(r['test_index']), *scores(r)) for r in F]; caches = [FoldCache(y, p) for _, p, y in per]
        vals = {k: [] for k in keys}
        for cnt in counts:
            acc = {k: [] for k in keys}
            for (ti, p, y), fc in zip(per, caches):
                res = fc.metrics(cnt[ti], prob, p, y)
                if res is not None:
                    for k, v in res.items():
                        acc[k].append(v)
            for k in keys:
                if acc[k]:
                    vals[k].append(np.mean(acc[k]))
        A = metric_arrays(case, m, keys)
        row = [lab]
        for k in keys:
            if not vals[k]:
                row.append('--'); continue
            lo, hi = np.percentile(vals[k], [2.5, 97.5]); d = 3 if k in ('brier', 'log_loss') else 2
            row.append(f'{np.nanmean(A[k]):.{d}f} [{lo:.{d}f}, {hi:.{d}f}]')
        rows.append(row); print('  bootstrap', m, flush=True)
    write_table(out / 'table_bootstrap_ci.tex', f'Model performance with conditional 95\\% intervals ({CASE_NAME[case]}).', f'tab:ci_{case}',
                ['Model', 'AUC', 'AP', 'WSS@0.95', 'Brier', 'Log loss'], rows,
                f'Means across 25 test folds with percentile intervals from {B:,} article-level bootstrap resamples, in which all test '
                'predictions of an article are resampled together and fold-level metrics are recomputed and averaged. Models and folds '
                'are held fixed, so the intervals exclude training uncertainty; model comparisons use the paired intervals. *Score-based output.')


def t_learning_curve(case, out, D):
    n = len(D['y']); nte = len(D['splits'][0]['test'])
    name = lambda m, tag: m if tag == 'full' else f'lc_{m}_{tag}'
    pts = [(0.05, 'p05'), (0.10, 'p10'), (0.20, 'p20'), (0.40, 'p40'), (len(D['splits'][0]['train']) / n, 'full')]
    rows, curve = [], {}
    for fr, tag in pts:
        A = {m: metric_arrays(case, name(m, tag), ['average_precision', 'wss_at_0.95', 'brier'])
             for m in ('sbert_lr', 'gnn_sage_none', 'gnn_sage_combined_k10', 'label_propagation_combined_k10')}
        if any(A[m] is None for m in A):
            continue
        curve[fr] = A; ntr = int(round(fr * n)) if tag != 'full' else len(D['splits'][0]['train'])

        def pd(a, b, k):
            d = A[a][k] - A[b][k]; se = math.sqrt((1 / 25 + nte / ntr) * np.var(d, ddof=1)); q = stats.t.ppf(.975, 24)
            return float(d.mean()), float(d.mean() - q * se), float(d.mean() + q * se)
        rows.append([f'{fr * 100:.0f}\\%', fmt(A['sbert_lr']['average_precision'].mean()), fmt(A['gnn_sage_none']['average_precision'].mean()),
                     fmt(A['gnn_sage_combined_k10']['average_precision'].mean()), fmt(A['label_propagation_combined_k10']['average_precision'].mean()),
                     ci(pd('gnn_sage_combined_k10', 'gnn_sage_none', 'average_precision')), ci(pd('gnn_sage_combined_k10', 'gnn_sage_none', 'wss_at_0.95')),
                     ci(pd('gnn_sage_combined_k10', 'sbert_lr', 'average_precision')), ci(pd('gnn_sage_combined_k10', 'sbert_lr', 'wss_at_0.95'))])
    if rows:
        write_table(out / 'table_learning_curve.tex', f'Learning curves: performance with fewer labelled articles ({CASE_NAME[case]}).', f'tab:lc_{case}',
                    ['Labelled', 'AP LR', 'AP MLP', 'AP GraphSAGE', 'AP LP', '$\\Delta_1$AP', '$\\Delta_1$WSS', '$\\Delta_2$AP', '$\\Delta_2$WSS'], rows,
                    'Training sets subsampled (stratified) to the given share of the candidate pool within each of the 25 folds; validation '
                    'and test sets unchanged; the last row is the full training set. $\\Delta_1$ = GraphSAGE $-$ MLP (edges only); '
                    '$\\Delta_2$ = GraphSAGE $-$ SBERT + LR. 95\\% intervals from the corrected resampled $t$-test with the reduced training size.')
    return curve


def t_protocol_b(case, out, D):
    models = [('sbert_lr', 'SBERT + LR'), ('tfidf_lr', 'TF--IDF + LR'), ('tfidf_svm', 'TF--IDF + SVM*'), ('specter2_lr', 'SPECTER2 + LR'),
              ('gnn_sage_none', 'SBERT + MLP'), ('gnn_sage_citation', 'GraphSAGE, citation'), ('gnn_sage_semantic_k10', 'GraphSAGE, semantic'),
              ('gnn_sage_combined_k10', 'GraphSAGE, combined')]
    keys = ['roc_auc', 'average_precision', 'wss_at_0.95', 'brier']
    rows = []
    for m, lab in models:
        A = metric_arrays(case, m, keys); B = metric_arrays(case, 'protocolB_' + m, keys)
        if A is None or B is None:
            continue
        rows.append([lab] + [fmt(np.nanmean(A[k]), 3) for k in keys] + [fmt(np.nanmean(B[k]), 3) for k in keys])
    info = json.loads((RESULTS / case / 'protocolB_info.json').read_text()) if (RESULTS / case / 'protocolB_info.json').exists() else {}
    if rows:
        d = paired(case, 'protocolB_gnn_sage_combined_k10', 'protocolB_gnn_sage_none', 'roc_auc', D)
        write_table(out / 'table_protocol_b.tex', f'Seeds as labelled training examples: protocol A vs protocol B ({CASE_NAME[case]}).', f'tab:protB_{case}',
                    ['Model', 'AUC (A)', 'AP (A)', 'WSS (A)', 'Brier (A)', 'AUC (B)', 'AP (B)', 'WSS (B)', 'Brier (B)'], rows,
                    f'Protocol A (main): seeds only define the semantic reference. Protocol B: the {info.get("seeds", "")} seeds are added to every '
                    'training fold as positive examples and the graphs are rebuilt over candidates and seeds; validation and test sets are '
                    f'unchanged and seeds are never evaluated. Means across 25 folds. Under protocol B, GraphSAGE (combined) minus MLP: '
                    f'$\\Delta$AUC {ci(d)}. *Score-based output.')


# ------------------------------------------------------------------ figures
def style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(MUTED); ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelsize=8); ax.grid(True, color=GRID_C, linewidth=0.6); ax.set_axisbelow(True)


def save(fig, out, name):
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'{name}.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)


def rcs_basis(z, knots):
    """Restricted (natural) cubic spline basis of Harrell with the given knots: [z, s_1, ..., s_{K-2}]."""
    k = knots; K = len(k); d = (k[-1] - k[0]) ** 2
    cols = [z]
    for j in range(K - 2):
        cols.append((np.maximum(z - k[j], 0) ** 3 - np.maximum(z - k[-2], 0) ** 3 * (k[-1] - k[j]) / (k[-1] - k[-2])
                     + np.maximum(z - k[-1], 0) ** 3 * (k[-2] - k[j]) / (k[-1] - k[-2])) / d)
    return np.column_stack(cols)


def logistic_fit(X, y, w=None, iters=100):
    """Unpenalised logistic regression (intercept added) by Newton-Raphson with step halving; starts from the identity
    calibration (intercept 0, coefficient 1 on logit(p), the first column of X). w = case weights."""
    X1 = np.column_stack([np.ones(len(X)), X]); w = np.ones(len(y)) if w is None else w
    b = np.zeros(X1.shape[1]); b[1] = 1.0

    def nll(b):
        eta = X1 @ b
        return np.sum(w * (np.logaddexp(0, eta) - y * eta))
    f = nll(b)
    for _ in range(iters):
        q = expit(X1 @ b); W = w * q * (1 - q)
        step = np.linalg.solve(X1.T @ (X1 * W[:, None]) + 1e-9 * np.eye(len(b)), X1.T @ (w * (y - q)))
        t = 1.0
        while nll(b + t * step) > f + 1e-12 and t > 1e-8:
            t /= 2
        b = b + t * step; f_new = nll(b)
        if abs(f - f_new) < 1e-10 * max(1.0, abs(f)):
            break
        f = f_new
    return b


def smooth_calibration(p, y, art, grid, n_boot=200, seed=0):
    """Flexible calibration curve: logistic regression of y on a restricted cubic spline (4 knots at the 5th, 35th, 65th
    and 95th percentiles) of logit(p). 95% band: bootstrap over articles (all predictions of an article resampled together)."""
    z = logit(np.clip(p, EPS, 1 - EPS)); knots = np.quantile(z, [.05, .35, .65, .95]); G = rcs_basis(logit(grid), knots)
    G1 = np.column_stack([np.ones(len(grid)), G]); X = rcs_basis(z, knots)
    est = expit(G1 @ logistic_fit(X, y))
    ids, inv = np.unique(art, return_inverse=True); rng = np.random.default_rng(seed); B = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))[inv].astype(float)
        B.append(expit(G1 @ logistic_fit(X, y, w)))
    lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
    return est, lo, hi


def f_reliability(case, out, D):
    """Smooth calibration curves on logit axes (out-of-fold predictions, 5 repetitions pooled), with 10 bins holding
    equal numbers of relevant articles as points, and the distribution of predictions below."""
    avail = [(m, l) for m, l in MAIN_PROB if folds(case, m) is not None]
    fig, axes = plt.subplots(2, len(avail), figsize=(2.45 * len(avail), 5.0), gridspec_kw={'height_ratios': [3, 1]}, squeeze=False)
    ticks = [t for t in [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.5, 0.7, 0.9, 0.97, 0.99, 0.997]]
    for j, (m, lab) in enumerate(avail):
        F = folds(case, m)
        p = np.clip(np.concatenate([scores(r)[0] for r in F]), EPS, 1 - EPS); y = np.concatenate([scores(r)[1] for r in F])
        art = np.concatenate([r['test_index'] for r in F])
        lo_p, hi_p = np.quantile(p, [.005, .995]); grid = np.exp(np.linspace(np.log(lo_p / (1 - lo_p)), np.log(hi_p / (1 - hi_p)), 120))
        grid = grid / (1 + grid)
        est, lo, hi = smooth_calibration(p, y, art, grid)
        # bins with equal numbers of relevant articles
        o = np.argsort(p); cpos = np.cumsum(y[o]); nb = 10
        cut = [0] + [int(np.searchsorted(cpos, y.sum() * k / nb)) for k in range(1, nb)] + [len(p)]
        bx = [p[o[a:b]].mean() for a, b in zip(cut[:-1], cut[1:]) if b > a]; by = [y[o[a:b]].mean() for a, b in zip(cut[:-1], cut[1:]) if b > a]
        vmin = max(1e-3, min(lo_p, min(by)) / 1.5); vmax = min(0.997, 1 - (1 - max(hi_p, max(by))) / 1.5)
        ax = axes[0, j]; style(ax); ax.set_xscale('logit'); ax.set_yscale('logit')
        ax.plot([vmin, vmax], [vmin, vmax], color=MUTED, linestyle=(0, (2, 2)), linewidth=0.8)
        inside = (est >= vmin) & (est <= vmax)                      # the curve is not drawn outside the plotted range
        ax.fill_between(grid, np.clip(lo, vmin, vmax), np.clip(hi, vmin, vmax), where=inside, color=PAL[j], alpha=0.18, linewidth=0)
        ax.plot(grid, np.where(inside, est, np.nan), color=PAL[j], linewidth=1.8)
        ax.plot(bx, by, linestyle='none', marker='o', markersize=3.5, markerfacecolor='white', markeredgecolor=PAL[j], markeredgewidth=1.1)
        cal = pooled_calibration(case, m)
        ax.set_title(f'{lab.replace("--", "-")}\nintercept {cal[:, 0].mean():+.2f}, slope {cal[:, 1].mean():.2f}', fontsize=7.5, color=INK)
        tk = [t for t in ticks if vmin <= t <= vmax]
        if len(tk) > 8:                                             # wide range: coarser ticks so that labels do not overlap
            tk = [t for t in [0.001, 0.01, 0.1, 0.5, 0.9, 0.99] if vmin <= t <= vmax]
        for a in (ax.xaxis, ax.yaxis):
            a.set_major_locator(matplotlib.ticker.FixedLocator(tk)); a.set_minor_locator(matplotlib.ticker.NullLocator())
            a.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
        ax.set_xlim(vmin, vmax); ax.set_ylim(vmin, vmax); ax.tick_params(axis='x', labelrotation=45)
        if j == 0:
            ax.set_ylabel('Observed proportion relevant', fontsize=8)
        ax2 = axes[1, j]; style(ax2); ax2.set_xscale('logit')
        hb = np.linspace(logit(vmin), logit(vmax), 31); hb = np.exp(hb) / (1 + np.exp(hb))
        ax2.hist(np.clip(p, vmin, vmax), bins=hb, color=PAL[j], alpha=0.85); ax2.set_yscale('log'); ax2.set_xlim(vmin, vmax)
        ax2.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax2.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(tk)); ax2.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax2.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}')); ax2.tick_params(axis='x', labelrotation=45)
        ax2.set_xlabel('Predicted probability (logit scale)', fontsize=8)
        if j == 0:
            ax2.set_ylabel('Articles', fontsize=8)
    fig.suptitle(f'{CASE_NAME[case]}: calibration of uncalibrated probabilities (out-of-fold, 5 repetitions pooled). Line: smooth '
                 f'calibration curve with 95% band; points: 10 bins with equal numbers of relevant articles', fontsize=8.5, color=INK)
    fig.tight_layout(); save(fig, out, 'fig_reliability')


def f_roc_pr(case, out, D):
    avail = [(m, l) for m, l in MAIN_ALL if folds(case, m) is not None]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.4)); style(a1); style(a2)
    grid = np.linspace(0, 1, 201)
    for j, (m, lab) in enumerate(avail):
        F = folds(case, m); tprs, precs, aucs, aps = [], [], [], []
        for rep in range(5):
            p = np.concatenate([scores(r)[0] for r in F[rep * 5:(rep + 1) * 5]]); y = np.concatenate([scores(r)[1] for r in F[rep * 5:(rep + 1) * 5]])
            fpr, tpr, _ = roc_curve(y, p); tprs.append(np.interp(grid, fpr, tpr)); aucs.append(roc_auc_score(y, p))
            pr, rc, _ = precision_recall_curve(y, p); o = np.argsort(rc, kind='stable'); rc_s, pr_s = rc[o], pr[o]
            pr_i = np.maximum.accumulate(pr_s[::-1])[::-1]  # interpolated precision: best precision at recall >= r
            precs.append(np.interp(grid, rc_s, pr_i)); aps.append(average_precision_score(y, p))
        # 8 categorical hues for the eight text-based models; the two reference baselines in neutral greys
        ref = {'llm_qwen05b_zeroshot': ('#8a8984', (0, (1, 1))), 'label_propagation_combined_k10': ('#4a4944', (0, (6, 2)))}
        c, ls = ref.get(m, (PAL[j % 8], LS[j % 8]))
        a1.plot(grid, np.mean(tprs, 0), color=c, linestyle=ls, linewidth=1.4, label=lab.replace('--', '-'))
        a2.plot(grid, np.mean(precs, 0), color=c, linestyle=ls, linewidth=1.4, label=lab.replace('--', '-'))
    a1.plot([0, 1], [0, 1], color=MUTED, linestyle=(0, (2, 2)), linewidth=0.8); a2.axhline(D['prevalence'], color=MUTED, linestyle=(0, (2, 2)), linewidth=0.8)
    a1.set_xlabel('False positive rate', fontsize=8); a1.set_ylabel('True positive rate', fontsize=8); a1.set_title('(a) ROC curves', fontsize=9, loc='left')
    a2.set_xlabel('Recall', fontsize=8); a2.set_ylabel('Interpolated precision', fontsize=8); a2.set_title('(b) Precision-recall curves', fontsize=9, loc='left')
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=5, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle(f'{CASE_NAME[case]}: curves from predictions pooled within each repetition, averaged over 5 repetitions', fontsize=9)
    fig.tight_layout(); save(fig, out, 'fig_roc_pr')


def f_learning_curve(case, out, curve):
    if not curve:
        return
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    models = [('sbert_lr', 'SBERT + LR'), ('gnn_sage_none', 'SBERT + MLP'), ('gnn_sage_combined_k10', 'SBERT + GraphSAGE'), ('label_propagation_combined_k10', 'Label propagation')]
    xs = sorted(curve)
    for ax, (k, t) in zip(axes, [('average_precision', 'AP'), ('wss_at_0.95', 'WSS@0.95'), ('brier', 'Brier (uncalibrated)')]):
        style(ax)
        for j, (m, lab) in enumerate(models):
            v = [curve[x][m][k] for x in xs]
            if np.all(np.isnan(np.concatenate(v))):
                continue
            mu = np.array([np.nanmean(a) for a in v]); sd = np.array([np.nanstd(a, ddof=1) for a in v])
            ax.plot(np.array(xs) * 100, mu, color=PAL[j], linestyle=LS[j], marker='o', markersize=4, linewidth=1.6, label=lab)
            ax.fill_between(np.array(xs) * 100, mu - sd, mu + sd, color=PAL[j], alpha=0.12, linewidth=0)
        ax.set_xlabel('Labelled share of candidate pool (%)', fontsize=8); ax.set_title(t, fontsize=9, loc='left')
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle(f'{CASE_NAME[case]}: learning curves (means $\\pm$ SD across 25 folds)', fontsize=9)
    fig.tight_layout(); save(fig, out, 'fig_learning_curve')


def f_seed_sensitivity(case, out, D):
    f = RESULTS / case / 'seed_sensitivity.json'
    if not f.exists():
        return
    S = json.loads(f.read_text()); ns = S['n_seeds']; R = {int(k): v for k, v in S['results'].items()}
    ks = sorted(R)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    refs = [(m, l) for m, l in [('sbert_lr', 'SBERT + LR'), ('gnn_sage_combined_k10', 'SBERT + GraphSAGE')] if folds(case, m) is not None]
    for ax, (k, t) in zip(axes, [('roc_auc', 'AUC'), ('average_precision', 'AP'), ('wss_at_0.95', 'WSS@0.95')]):
        style(ax)
        mu = [R[x][k][0] for x in ks]; sd = [R[x][k][1] for x in ks]
        ax.errorbar(ks, mu, yerr=sd, color=PAL[0], marker='o', markersize=4, linewidth=1.6, capsize=3, label='Seed subsets (mean $\\pm$ SD)')
        ax.axhline(R[ns][k][0], color=INK, linestyle=(0, (4, 2)), linewidth=0.9, label=f'All {ns} seeds')
        for j, (m, lab) in enumerate(refs):
            A = metric_arrays(case, m, [k]); ax.axhline(np.nanmean(A[k]), color=PAL[j + 1], linestyle=(0, (1, 2)), linewidth=1.2, label=f'{lab} (supervised)')
        ax.set_xlabel('Number of seed papers', fontsize=8); ax.set_title(t, fontsize=9, loc='left'); ax.set_xticks(ks)
    axes[0].legend(fontsize=6.5, frameon=False)
    fig.suptitle(f'{CASE_NAME[case]}: sensitivity of SBERT semantic ranking to the seed papers (all single seeds; 20 random subsets per larger size)', fontsize=9)
    fig.tight_layout(); save(fig, out, 'fig_seed_sensitivity')


def main(case, skip_bootstrap=False):
    D = load_case(case); out = Path(__file__).parent / 'outputs' / case; out.mkdir(parents=True, exist_ok=True)
    for fn in (t_ablation, t_paired, t_architectures, t_k, t_graph_information, t_workload, t_recall_target, t_calibration, t_protocol_b,
               f_reliability, f_roc_pr, f_seed_sensitivity):
        fn(case, out, D); print('done', fn.__name__, flush=True)
    f_learning_curve(case, out, t_learning_curve(case, out, D)); print('done learning curve', flush=True)
    if not skip_bootstrap:
        t_bootstrap(case, out, D); print('done bootstrap', flush=True)
    print('outputs in', out)




# ------------------------------------------------------------------ calibrated results (supplementary)
def calibrated_folds(case, model):
    """Per-fold test probabilities: uncalibrated, temperature-scaled and Platt-scaled (both fitted on the validation fold)."""
    out = {'none': [], 'temperature': [], 'platt': []}
    for r in folds(case, model):
        pv = np.array(r['p_val_raw']); yv = np.array(r['y_val']); pt, yt = scores(r)
        T = temperature(pv, yv)
        out['none'].append((yt, pt))
        out['temperature'].append((yt, expit(logit(np.clip(pt, EPS, 1 - EPS)) / T)))
        out['platt'].append((yt, platt_apply(pt, platt_fit(pv, yv))))
    return out


def t_calibrated(case, out, D):
    methods = [('none', 'None'), ('temperature', 'Temperature'), ('platt', 'Platt')]
    rows, per = [], {}
    for m, lab in MAIN_PROB:
        if folds(case, m) is None:
            continue
        C = calibrated_folds(case, m); per[m] = {}
        row = [lab]
        for k, _ in methods:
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
    rows.append('/Paired differences in Brier score and log loss after each calibration (negative favours the first model)')
    for a, b, lab in [('gnn_sage_combined_k10', 'sbert_lr', 'SBERT + GraphSAGE $-$ SBERT + LR'),
                      ('gnn_sage_combined_k10', 'gnn_sage_none', 'SBERT + GraphSAGE $-$ SBERT + MLP')]:
        if a in per and b in per:
            rows.append([lab] + sum([[ci(pd(a, b, k, 'brier')), ci(pd(a, b, k, 'log_loss')), '', ''] for k, _ in methods], []))
    head = ['Model'] + sum([[f'Brier ({h})', f'Log loss ({h})', f'Intercept ({h})', f'Slope ({h})'] for _, h in methods], [])
    write_table(out / 'table_calibrated.tex', f'Probability accuracy before and after post hoc calibration on the validation fold ({CASE_NAME[case]}).',
                f'tab:calibrated_{case}', head, rows,
                'Temperature scaling (one parameter, $p\' = \\sigma(\\mathrm{logit}(p)/T)$) and Platt scaling (two parameters, '
                '$p\' = \\sigma(a\\,\\mathrm{logit}(p)+b)$) were fitted by maximum likelihood on the validation fold of each of the 25 '
                'folds and applied once to its test fold. Brier score and log loss are means across folds; calibration intercept (ideal 0) '
                'and slope (ideal 1) are estimated on predictions pooled within each repetition and averaged over the five repetitions. '
                'Both calibrations are monotone, so AUC, AP, WSS and the classification metrics at the validation-selected threshold are '
                'unchanged and are not repeated. Paired differences: 95\\% intervals from the corrected resampled $t$-test.',
                colspec='l' + 'c' * 12)


if __name__ == '__main__':
    main(sys.argv[1], skip_bootstrap='--no-bootstrap' in sys.argv)
    t_calibrated(sys.argv[1], Path(__file__).parent / 'outputs' / sys.argv[1], load_case(sys.argv[1])); print('done calibrated')
