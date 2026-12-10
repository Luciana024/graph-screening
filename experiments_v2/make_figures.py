"""Paper figures with all three case studies in one figure (one row of panels per case study), from stored predictions.

No titles inside the figures: every panel carries only its letter, (a), (b), ..., under the axis label; what each panel
shows is stated in the figure caption (make_combined.py). Called by make_combined.py with the cases of one version.
  k_sensitivity       combined graph with k = 5, 10, 20 minus no edges (paired differences, 95% intervals)
  roc_pr              ROC and interpolated precision-recall curves of all models
  calibration         smooth calibration curves and distributions of the predicted probabilities
  learning_curve      AP, WSS@0.95 and Brier score against the labelled share of the candidate pool
  seed_sensitivity    SBERT semantic ranking with subsets of the seed papers
  threshold_<variant> precision, recall and F1 against the classification threshold (uncalibrated / Platt-calibrated)
"""
import json
from string import ascii_lowercase
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import logit
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from common import RESULTS
from make_outputs import (folds, scores, metric_arrays, paired, smooth_calibration, style, MAIN_ALL, MAIN_PROB, PAL, LS, INK,
                          MUTED, EPS)
import plot_thresholds as PT

LETTERS = list(ascii_lowercase) + [f'a{c}' for c in ascii_lowercase]
# One colour and line style per model, identical in every figure.
STY = {'sbert_seed_ranking': ('#17a2b8', (0, (3, 1, 1, 1, 1, 1))), 'sbert_lr': ('#2a78d6', '-'), 'gnn_sage_combined_k10': ('#eb6834', '-'),
       'gnn_sage_none': ('#1baf7a', '--'), 'tfidf_lr': ('#eda100', '-.'), 'tfidf_svm': ('#6250d6', (0, (3, 1))),
       'specter2_lr': ('#e87ba4', ':'), 'finetuned_sbert': ('#008300', (0, (5, 1, 1, 1))),
       'llm_qwen05b_zeroshot': ('#8a8984', (0, (1, 1))), 'label_propagation_combined_k10': ('#4a4944', (0, (6, 2)))}
CASE_STY = [('#3b5ba5', 'o'), ('#c8553d', 's'), ('#2a9d8f', '^')]   # case studies (k-sensitivity figure): colour + marker
# graph variants (threshold sensitivity of the graph ablation); combined, none and SBERT + LR keep their model colours
GSTY = {'gnn_sage_citation': ('#8c564b', (0, (5, 2))), 'gnn_sage_semantic_k10': ('#9467bd', (0, (1, 1.5)))}


def Z(m):
    """Drawing order: the proposed model (SBERT + GraphSAGE on the combined graph) on top of all other lines."""
    return 5 if m == 'gnn_sage_combined_k10' else 2


def clean(s):
    return s.replace('--', '-').replace('*', '')


def letter(ax, i, xlabel):
    ax.set_xlabel(f'{xlabel}\n({LETTERS[i]})', fontsize=8, color=INK)


def legend_below(fig, ax, ncol, y=-0.02):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=ncol, fontsize=8, frameon=False, bbox_to_anchor=(0.5, y))


def save(fig, path):
    for ext in ('pdf', 'png'):
        fig.savefig(path.with_suffix('.' + ext), dpi=200, bbox_inches='tight')
    plt.close(fig)


# ------------------------------------------------------------------ k sensitivity
def fig_k(cases, Ds, path):
    keys = [('roc_auc', '$\\Delta$AUC'), ('average_precision', '$\\Delta$AP'), ('wss_at_0.95', '$\\Delta$WSS@0.95')]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3))
    for j, (k, h) in enumerate(keys):
        ax = axes[j]; style(ax); ax.axhline(0, color=MUTED, linewidth=0.8, linestyle=(0, (2, 2)))
        for i, c in enumerate(cases):
            r = [paired(c, f'gnn_sage_combined_k{kk}', 'gnn_sage_none', k, Ds[c]) for kk in (5, 10, 20)]
            m = np.array([t[0] for t in r]); lo = np.array([t[1] for t in r]); hi = np.array([t[2] for t in r])
            ax.errorbar(np.arange(3) + (i - 1) * 0.12, m, yerr=[m - lo, hi - m], color=CASE_STY[i][0], marker=CASE_STY[i][1], markersize=5,
                        linewidth=1.6, capsize=3, label=f'Case Study {i + 1}')
        ax.set_xticks(range(3)); ax.set_xticklabels(['5', '10', '20'], fontsize=8)
        ax.set_ylabel(h, fontsize=8); letter(ax, j, 'Number of semantic neighbours $k$')
    fig.tight_layout(); legend_below(fig, axes[0], 3); save(fig, path)


# ------------------------------------------------------------------ ROC and PR
def fig_roc_pr(cases, Ds, path):
    fig, axes = plt.subplots(len(cases), 2, figsize=(10, 4.1 * len(cases)), squeeze=False)
    grid = np.linspace(0, 1, 201)
    for i, c in enumerate(cases):
        a1, a2 = axes[i]; style(a1); style(a2)
        for j, (m, lab) in enumerate(MAIN_ALL):
            F = folds(c, m)
            if F is None:
                continue
            tprs, precs = [], []
            for rep in range(5):
                p = np.concatenate([scores(r)[0] for r in F[rep * 5:(rep + 1) * 5]]); y = np.concatenate([scores(r)[1] for r in F[rep * 5:(rep + 1) * 5]])
                fpr, tpr, _ = roc_curve(y, p); tprs.append(np.interp(grid, fpr, tpr))
                pr, rc, _ = precision_recall_curve(y, p); o = np.argsort(rc, kind='stable')
                precs.append(np.interp(grid, rc[o], np.maximum.accumulate(pr[o][::-1])[::-1]))
            col, ls = STY[m]
            a1.plot(grid, np.mean(tprs, 0), color=col, linestyle=ls, linewidth=1.4, label=clean(lab), zorder=Z(m))
            a2.plot(grid, np.mean(precs, 0), color=col, linestyle=ls, linewidth=1.4, label=clean(lab), zorder=Z(m))
        a1.plot([0, 1], [0, 1], color=MUTED, linestyle=(0, (2, 2)), linewidth=0.8)
        a2.axhline(Ds[c]['prevalence'], color=MUTED, linestyle=(0, (2, 2)), linewidth=0.8)
        a1.set_ylabel('True positive rate', fontsize=8); a2.set_ylabel('Interpolated precision', fontsize=8)
        letter(a1, 2 * i, 'False positive rate'); letter(a2, 2 * i + 1, 'Recall')
    fig.tight_layout(); legend_below(fig, axes[0, 0], 5); save(fig, path)


# ------------------------------------------------------------------ calibration
def fig_calibration(cases, Ds, path):
    nm = len(MAIN_PROB); ticks = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.5, 0.7, 0.9, 0.97, 0.99, 0.997]
    fig, axes = plt.subplots(2 * len(cases), nm, figsize=(2.45 * nm, 5.4 * len(cases)),
                             gridspec_kw={'height_ratios': [3, 1] * len(cases)}, squeeze=False)
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}')
    for i, c in enumerate(cases):
        for j, (m, lab) in enumerate(MAIN_PROB):
            ax, ax2 = axes[2 * i, j], axes[2 * i + 1, j]; style(ax); style(ax2)
            F = folds(c, m)
            p = np.clip(np.concatenate([scores(r)[0] for r in F]), EPS, 1 - EPS); y = np.concatenate([scores(r)[1] for r in F])
            art = np.concatenate([r['test_index'] for r in F])
            lo_p, hi_p = np.quantile(p, [.005, .995])
            g = np.linspace(logit(lo_p), logit(hi_p), 120); grid = 1 / (1 + np.exp(-g))
            est, lo, hi = smooth_calibration(p, y, art, grid)
            o = np.argsort(p); cpos = np.cumsum(y[o]); nb = 10
            cut = [0] + [int(np.searchsorted(cpos, y.sum() * k / nb)) for k in range(1, nb)] + [len(p)]
            bx = [p[o[a:b]].mean() for a, b in zip(cut[:-1], cut[1:]) if b > a]; by = [y[o[a:b]].mean() for a, b in zip(cut[:-1], cut[1:]) if b > a]
            vmin = max(1e-3, min(lo_p, min(by)) / 1.5); vmax = min(0.997, 1 - (1 - max(hi_p, max(by))) / 1.5)
            ax.set_xscale('logit'); ax.set_yscale('logit'); ax2.set_xscale('logit')   # scales first: setting a scale resets the tick locators
            ax.plot([vmin, vmax], [vmin, vmax], color=MUTED, linestyle=(0, (2, 2)), linewidth=0.8)
            inside = (est >= vmin) & (est <= vmax)
            ax.fill_between(grid, np.clip(lo, vmin, vmax), np.clip(hi, vmin, vmax), where=inside, color=STY[m][0], alpha=0.18, linewidth=0)
            ax.plot(grid, np.where(inside, est, np.nan), color=STY[m][0], linewidth=1.8)
            ax.plot(bx, by, linestyle='none', marker='o', markersize=3.5, markerfacecolor='white', markeredgecolor=STY[m][0], markeredgewidth=1.1)
            tk = [t for t in ticks if vmin <= t <= vmax]
            if len(tk) > 7:
                tk = [t for t in [0.001, 0.01, 0.1, 0.5, 0.9, 0.99] if vmin <= t <= vmax]
            for a in (ax.xaxis, ax.yaxis, ax2.xaxis):
                a.set_major_locator(matplotlib.ticker.FixedLocator(tk)); a.set_minor_locator(matplotlib.ticker.NullLocator()); a.set_major_formatter(fmt)
            ax.set_xlim(vmin, vmax); ax.set_ylim(vmin, vmax); ax.tick_params(axis='x', labelrotation=45, labelsize=7)
            ax.tick_params(axis='y', labelsize=7)
            hb = np.linspace(logit(vmin), logit(vmax), 31); hb = 1 / (1 + np.exp(-hb))
            ax2.hist(np.clip(p, vmin, vmax), bins=hb, color=STY[m][0], alpha=0.85); ax2.set_yscale('log'); ax2.set_xlim(vmin, vmax)
            ax2.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax2.tick_params(axis='x', labelrotation=45, labelsize=7)
            ax2.tick_params(axis='y', labelsize=7)
            ax2.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(tk)); ax2.xaxis.set_major_formatter(fmt)
            ax2.xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); ax2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            letter(ax2, i * nm + j, 'Predicted probability')
            if j == 0:
                ax.set_ylabel('Observed proportion relevant', fontsize=8); ax2.set_ylabel('Predictions', fontsize=8)
    fig.tight_layout(h_pad=0.6); save(fig, path)


# ------------------------------------------------------------------ learning curves
# All ten models of the main table, in its order. The semantic ranking and the zero-shot language model use no training labels,
# so their values do not depend on the training share (drawn as horizontal lines without markers).
LC_MODELS = [(m, clean(l)) for m, l in MAIN_ALL]
LC_FIXED = {'sbert_seed_ranking', 'llm_qwen05b_zeroshot'}


def lc_curve(case, D):
    """{model: {fraction: metric arrays}}; a model enters only at training shares for which all 25 folds exist."""
    n = len(D['y']); full = len(D['splits'][0]['train']) / n
    keys = ['average_precision', 'wss_at_0.95', 'brier']
    out = {}
    for m, _ in LC_MODELS:
        out[m] = {}
        for fr, tag in [(0.05, 'p05'), (0.10, 'p10'), (0.20, 'p20'), (0.40, 'p40'), (full, 'full')]:
            name = m if (tag == 'full' or m in LC_FIXED) else f'lc_{m}_{tag}'
            if len(list((RESULTS / case / name).glob('fold_*.json'))) == 25:
                out[m][fr] = metric_arrays(case, name, keys)
    return out


def fig_learning_curve(cases, Ds, path):
    keys = [('average_precision', 'AP'), ('wss_at_0.95', 'WSS@0.95'), ('brier', 'Brier score')]
    fig, axes = plt.subplots(len(cases), 3, figsize=(11, 3.4 * len(cases)), squeeze=False)
    for i, c in enumerate(cases):
        curve = lc_curve(c, Ds[c])
        for j, (k, h) in enumerate(keys):
            ax = axes[i, j]; style(ax)
            for m, lab in LC_MODELS:
                xs = sorted(curve[m])
                if len(xs) < 2 or np.all(np.isnan(np.concatenate([curve[m][x][k] for x in xs]))):
                    continue                                    # not run at reduced shares, or Brier score not defined (score output)
                v = [curve[m][x][k] for x in xs]
                mu = np.array([np.nanmean(a) for a in v]); sd = np.array([np.nanstd(a, ddof=1) for a in v])
                x = np.array(xs) * 100
                ax.plot(x, mu, color=STY[m][0], linestyle=STY[m][1], marker=None if m in LC_FIXED else 'o', markersize=3.5, zorder=Z(m),
                        linewidth=1.5, label=lab)
                if m in ('sbert_lr', 'gnn_sage_combined_k10', 'gnn_sage_none'):
                    ax.fill_between(x, mu - sd, mu + sd, color=STY[m][0], alpha=0.10, linewidth=0)
            ax.set_ylabel(h, fontsize=8); letter(ax, 3 * i + j, 'Labelled share of the candidate pool (%)')
    fig.tight_layout(); legend_below(fig, axes[0, 0], 5); save(fig, path)


# ------------------------------------------------------------------ seed sensitivity
def fig_seed(cases, Ds, path):
    keys = [('roc_auc', 'AUC'), ('average_precision', 'AP'), ('wss_at_0.95', 'WSS@0.95')]
    fig, axes = plt.subplots(len(cases), 3, figsize=(11, 3.3 * len(cases)), squeeze=False)
    for i, c in enumerate(cases):
        S = json.loads((RESULTS / c / 'seed_sensitivity.json').read_text()); ns = S['n_seeds']; R = {int(k): v for k, v in S['results'].items()}
        ks = sorted(R)
        for j, (k, h) in enumerate(keys):
            ax = axes[i, j]; style(ax)
            ax.errorbar(ks, [R[x][k][0] for x in ks], yerr=[R[x][k][1] for x in ks], color=STY['sbert_seed_ranking'][0], marker='o', markersize=4,
                        linewidth=1.6, capsize=3, label='SBERT semantic ranking, seed subsets (mean $\\pm$ SD across subsets)')
            ax.axhline(R[ns][k][0], color=STY['sbert_seed_ranking'][0], linestyle=(0, (4, 2)), linewidth=1.0, label='SBERT semantic ranking, all seeds')
            for q, (m, lab) in enumerate([('sbert_lr', 'SBERT + LR'), ('gnn_sage_combined_k10', 'SBERT + GraphSAGE')]):
                ax.axhline(np.nanmean(metric_arrays(c, m, [k])[k]), color=STY[m][0], linestyle=(0, (1, 2)), linewidth=1.4, label=f'{lab} (supervised)')
            ax.set_xticks(ks); ax.set_ylabel(h, fontsize=8); letter(ax, 3 * i + j, 'Number of seed papers')
    fig.tight_layout(); legend_below(fig, axes[0, 0], 2); save(fig, path)


# Threshold axis. LOGIT_X (set by make_combined.py for the original-abstract version): one logit-scaled threshold axis for all
# case studies; otherwise linear for Case Study 1 and logarithmic for low-prevalence case studies (pi < 0.1).
LOGIT_X = False
THR_LO, THR_HI = 0.001, 0.995
THR_TICKS = [0.001, 0.01, 0.05, 0.2, 0.5, 0.8, 0.95, 0.99]


def thr_grid(pi):
    if LOGIT_X:
        return 1 / (1 + np.exp(-np.linspace(logit(THR_LO), logit(THR_HI), 160)))
    return np.logspace(-3, np.log10(0.99), 120) if pi < 0.1 else np.linspace(0.01, 0.99, 99)


def thr_axis(ax, pi, k):
    """Scale, reference lines and label of a threshold panel; k is the panel index."""
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    if LOGIT_X:
        ax.set_xscale('logit'); ax.set_xlim(THR_LO, THR_HI)
        ax.xaxis.set_major_locator(FixedLocator(THR_TICKS)); ax.xaxis.set_major_formatter(FixedFormatter([f'{t:g}' for t in THR_TICKS]))
        ax.xaxis.set_minor_locator(NullLocator()); ax.tick_params(axis='x', labelsize=7)
        ax.axvline(pi, color=MUTED, linewidth=0.8, linestyle=(0, (2, 2)))
        lab = 'Classification threshold (logit scale)'
    else:
        low = pi < 0.1
        if low:
            ax.set_xscale('log'); ax.axvline(pi, color=MUTED, linewidth=0.8, linestyle=(0, (2, 2)))
        lab = 'Classification threshold' + (' (log scale)' if low else '')
    ax.axvline(0.5, color=MUTED, linewidth=0.8, linestyle=(0, (1, 2)))
    letter(ax, k, lab)


# ------------------------------------------------------------------ threshold curves
def fig_threshold(cases, Ds, path, variant):
    key = 'p_raw' if variant == 'uncalibrated' else 'p_cal'
    fig, axes = plt.subplots(len(cases), 3, figsize=(11, 3.4 * len(cases)), squeeze=False)
    for i, c in enumerate(cases):
        pi = Ds[c]['prevalence']; grid = thr_grid(pi)
        res = {m: PT.curves(c, m, key, grid) for m, *_ in PT.PROB}
        for j, name in enumerate(['Precision', 'Recall', 'F1 score']):
            ax = axes[i, j]; style(ax)
            for m, lab, *_ in PT.PROB:
                ax.plot(grid, res[m][j], color=STY[m][0], linestyle=STY[m][1], linewidth=1.6, label=lab, zorder=Z(m))
            ax.set_ylim(0, 1.02)
            ax.set_ylabel(name, fontsize=8); thr_axis(ax, pi, 3 * i + j)
    fig.tight_layout(); legend_below(fig, axes[0, 0], 6); save(fig, path)


# ------------------------------------------------------------------ threshold sensitivity of the graph ablation
ABL = [('gnn_sage_combined_k10', 'SBERT + GraphSAGE, citation + semantic edges', True),
       ('gnn_sage_citation', 'SBERT + GraphSAGE, citation edges only', False),
       ('gnn_sage_semantic_k10', 'SBERT + GraphSAGE, semantic edges only', False),
       ('gnn_sage_none', 'SBERT + MLP (no edges)', True), ('sbert_lr', 'SBERT + LR', True)]


def fold_curves(case, model, grid):
    """Per-fold precision, recall and F1 of the uncalibrated probabilities at each threshold (precision NaN if nothing is predicted)."""
    P, R, F = [], [], []
    for r in folds(case, model):
        y = np.array(r['y']); p = np.array(r['p_raw'])
        pred = p[None, :] >= grid[:, None]; tp = (pred & (y == 1)).sum(1); npred = pred.sum(1)
        with np.errstate(all='ignore'):
            pr = np.where(npred > 0, tp / npred, np.nan); rc = tp / y.sum(); f1 = np.where(tp > 0, 2 * pr * rc / (pr + rc), 0.0)
        P.append(pr); R.append(rc); F.append(f1)
    return np.array(P), np.array(R), np.array(F)


def fig_threshold_ablation(cases, Ds, path):
    fig, axes = plt.subplots(len(cases), 3, figsize=(11, 3.4 * len(cases)), squeeze=False)
    for i, c in enumerate(cases):
        pi = Ds[c]['prevalence']; grid = thr_grid(pi)
        for m, lab, band in ABL:
            col, ls = GSTY.get(m, STY.get(m))
            arrs = fold_curves(c, m, grid)
            for j, A in enumerate(arrs):
                ax = axes[i, j]
                ok = np.sum(~np.isnan(A), 0) >= 13                      # precision only where defined in >= 13 of 25 folds
                with np.errstate(all='ignore'):
                    mu = np.where(ok, np.nanmean(A, 0), np.nan); sd = np.where(ok, np.nanstd(A, 0, ddof=1), np.nan)
                ax.plot(grid, mu, color=col, linestyle=ls, linewidth=1.6, label=lab, zorder=Z(m))
                if band:
                    ax.fill_between(grid, mu - sd, mu + sd, color=col, alpha=0.10, linewidth=0)
        for j, name in enumerate(['Precision', 'Recall', 'F1 score']):
            ax = axes[i, j]; style(ax); ax.set_ylim(0, 1.02)
            ax.set_ylabel(name, fontsize=8); thr_axis(ax, pi, 3 * i + j)
    fig.tight_layout(); legend_below(fig, axes[0, 0], 3); save(fig, path)


def all_figures(cases, Ds, fdir):
    fig_k(cases, Ds, fdir / 'k_sensitivity.pdf'); print('  fig k', flush=True)
    fig_roc_pr(cases, Ds, fdir / 'roc_pr.pdf'); print('  fig roc_pr', flush=True)
    fig_calibration(cases, Ds, fdir / 'calibration.pdf'); print('  fig calibration', flush=True)
    fig_learning_curve(cases, Ds, fdir / 'learning_curve.pdf'); print('  fig learning curve', flush=True)
    fig_seed(cases, Ds, fdir / 'seed_sensitivity.pdf'); print('  fig seeds', flush=True)
    for v in ('uncalibrated', 'calibrated'):
        fig_threshold(cases, Ds, fdir / f'threshold_{v}.pdf', v)
    fig_threshold_ablation(cases, Ds, fdir / 'threshold_ablation.pdf')
    print('  fig thresholds', flush=True)
