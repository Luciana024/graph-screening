"""Threshold analyses from stored predictions (no retraining).

Figure: Precision, Recall and F1 against the classification threshold, mean over 25 test folds,
for uncalibrated and Platt-calibrated probabilities. Precision is shown only at thresholds
where at least 13 of 25 folds classify one or more records as relevant. Case Study 2 (2% relevant) uses a log
threshold axis so that the low-threshold region is visible.
Table: threshold chosen on each validation fold as the highest threshold reaching 95% recall,
applied once to the test fold (test recall, folds below 0.95, share of test records excluded).
Usage: python plot_thresholds.py [orig]
"""
import json, math, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import RESULTS, CASES as _CASES, load_case
ORIG = len(sys.argv) > 1 and sys.argv[1] == 'orig'   # python plot_thresholds.py orig -> original-text versions
CASES = ['case1', 'case2orig', 'case3orig'] if ORIG else _CASES   # Case Study 1 has no original-text variant
SUF = '_orig' if ORIG else ''

OUT = Path(__file__).parent / 'outputs'; OUT.mkdir(exist_ok=True)
PROB = [('gnn_sage_combined_k10', 'SBERT + GraphSAGE', '#eb6834', '-'), ('gnn_sage_none', 'SBERT + MLP (no edges)', '#1baf7a', '--'),
        ('sbert_lr', 'SBERT + LR', '#2a78d6', '-'), ('tfidf_lr', 'TF-IDF + LR', '#eda100', '-.'),
        ('specter2_lr', 'SPECTER2 + LR', '#e87ba4', ':'), ('finetuned_sbert', 'Fine-tuned SBERT', '#008300', (0, (5, 1, 1, 1)))]
ALL = ['sbert_seed_ranking', 'specter2_seed_ranking', 'sbert_lr', 'gnn_sage_combined_k10', 'gnn_sage_none', 'gnn_sage_citation',
       'gnn_sage_semantic_k10', 'tfidf_lr', 'tfidf_svm', 'specter2_lr', 'finetuned_sbert', 'llm_qwen05b_zeroshot',
       'label_propagation_combined_k10']
INK, MUTED, GRID = '#1f1f1e', '#6b6a63', '#e4e3de'


def folds(case, model):
    return [json.loads(f.read_text()) for f in sorted((RESULTS / case / model).glob('fold_*.json'))]


def curves(case, model, key, grid):
    P, R, F = [], [], []
    for r in folds(case, model):
        y = np.array(r['y']); p = np.array(r[key])
        pr, rc, f1 = [], [], []
        for t in grid:
            pred = p >= t; tp = np.sum(pred & (y == 1)); npred = pred.sum()
            prec = tp / npred if npred else np.nan; rec = tp / y.sum()
            pr.append(prec); rc.append(rec); f1.append(0 if not tp else 2 * prec * rec / (prec + rec))
        P.append(pr); R.append(rc); F.append(f1)
    P = np.array(P, float); defined = np.sum(~np.isnan(P), 0)
    with np.errstate(all='ignore'):
        prec = np.where(defined >= 13, np.nanmean(P, 0), np.nan)  # precision shown where defined in >= half the folds
    return prec, np.mean(R, 0), np.mean(F, 0)


def style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(MUTED); ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelsize=8); ax.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True)


def figure(variant):
    key = 'p_raw' if variant == 'uncalibrated' else 'p_cal'
    cases = [c for c in CASES if all(len(list((RESULTS / c / m).glob('fold_*.json'))) == 25 for m, *_ in PROB)]
    fig, axes = plt.subplots(len(cases), 3, figsize=(11, 3.3 * len(cases)), constrained_layout=True, squeeze=False)
    for row, case in enumerate(cases):
        pi = load_case(case)['prevalence']; low = pi < 0.1
        grid = np.logspace(-3, np.log10(0.99), 120) if low else np.linspace(0.01, 0.99, 99)
        res = {m: curves(case, m, key, grid) for m, *_ in PROB}
        for col, (j, name) in enumerate([(0, 'Precision'), (1, 'Recall'), (2, 'F1-score')]):
            ax = axes[row, col]; style(ax)
            for m, label, c, ls in PROB:
                ax.plot(grid, res[m][j], color=c, linestyle=ls, linewidth=1.6, label=label)
            ax.set_ylim(0, 1.02)
            if low:
                ax.set_xscale('log'); ax.axvline(pi, color=MUTED, linewidth=0.8, linestyle=(0, (2, 2)))
                ax.text(pi * 1.08, 0.97, r'$\pi$', color=MUTED, fontsize=8, va='top')
            ax.axvline(0.5, color=MUTED, linewidth=0.8, linestyle=(0, (1, 2)))
            ax.set_xlabel('Classification threshold' + (' (log scale)' if low else ''), fontsize=8, color=INK)
            ax.set_ylabel(name, fontsize=8, color=INK)
            ax.set_title(f"({'abcdefghi'[row * 3 + col]}) Case Study {case[4]}{' (original abstracts)' if case.endswith('orig') else ''}: {name}",
                         fontsize=9, color=INK, loc='left')
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=6, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.05))
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'threshold_curves_{variant}{SUF}.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)


def recall_target_table():
    rows = []
    for case in CASES:
        for m in ALL:
            fs = folds(case, m)
            if len(fs) < 25:
                continue
            rec, exc, below = [], [], 0
            for r in fs:
                sv = np.array(r.get('p_val_raw', r.get('score_val'))); yv = np.array(r['y_val'])
                st = np.array(r.get('p_raw', r.get('score'))); yt = np.array(r['y'])
                pos = np.sort(sv[yv == 1])[::-1]; t = pos[math.ceil(0.95 * len(pos)) - 1]
                rc = np.mean(st[yt == 1] >= t); rec.append(rc); exc.append(np.mean(st < t)); below += rc < 0.95
            rows.append({'case': case, 'model': m, 'test_recall_mean': float(np.mean(rec)), 'test_recall_sd': float(np.std(rec, ddof=1)),
                         'test_recall_min': float(np.min(rec)), 'folds_below_0.95': int(below), 'excluded_mean': float(np.mean(exc))})
    (RESULTS / f'table_s4_recall_target{SUF}.json').write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(f"{r['case']} {r['model']:32s} recall {r['test_recall_mean']:.3f}±{r['test_recall_sd']:.3f} (min {r['test_recall_min']:.2f})  "
              f"folds<0.95 {r['folds_below_0.95']:2d}/25  excluded {r['excluded_mean']:.3f}")


if __name__ == '__main__':
    for v in ('uncalibrated', 'calibrated'):
        figure(v)
    recall_target_table()
    print('figures in', OUT)
