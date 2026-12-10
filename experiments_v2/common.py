"""Shared data access, calibration and evaluation for the second-revision experiments.

Data:   Case Study 1 -> data_v2/case1 ; Case Study 2 -> case_study_synergy/case2_split_5x5 ;
        Case Study 3 -> case_study_viguie/case3_split_5x5 (see SYNERGY below)
Graphs: graph_knn/results/<case>/edges_<graph>.npy (unique undirected pairs, i < j)
Output: experiments_v2/results/<case>/<model>/fold_XX.json and summary files.
"""
import csv, json, os
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             precision_recall_fscore_support, roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'experiments_v2/results'
os.environ.setdefault('HF_HOME', str(ROOT / 'model_cache'))
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
C_GRID = np.logspace(-3, 2, 11)
EPS = 1e-6


# ---------------------------------------------------------------- data
def load_case(case):
    """Return dict with ids, texts, y, embeddings, splits, prevalence."""
    if case == 'case1':
        base = ROOT / 'data_v2/case1'
        rows = json.loads((base / 'evaluation_datasets.json').read_text())['case1']
        ids = [r['id'] for r in rows]
        texts = [(r['TI'] + ' ' + r['AB']).strip() for r in rows]
        y = np.array([int(r['class']) for r in rows])
        E = np.load(base / 'case1_minilm_documents.npy')
        splits = json.loads((base / 'splits.json').read_text())['case1']
    elif case in SYNERGY:
        S = SYNERGY[case]
        cand = list(csv.DictReader(open(S['split'] / 'candidates.csv', encoding='utf-8')))
        recs = synergy_records(case)
        ids = [c['openalex_id'] for c in cand]
        texts = [(recs[i]['title'] + ' ' + recs[i]['abstract']).strip() for i in ids]
        y = np.array([int(c['label_included']) for c in cand])
        E = np.load(S['split'] / f'{case}_minilm_documents.npy')
        splits = json.loads((S['split'] / 'splits.json').read_text())[case]
    else:
        raise ValueError(case)
    assert len(ids) == len(texts) == len(y) == len(E) and len(splits) == 25
    return {'case': case, 'ids': ids, 'texts': texts, 'y': y, 'E': E.astype(np.float32),
            'splits': splits, 'prevalence': float(y.mean())}


# SYNERGY+ case studies: corpus records, candidate pool / splits, seeds and seed groups
SYNERGY = {
    'case2': {'records': ROOT / 'case_study_synergy/van_Ballegooijen_2024/records.csv',
              'split': ROOT / 'case_study_synergy/case2_split_5x5',
              'seeds': ROOT / 'case_study_synergy/seeds/seeds_van_Ballegooijen_2024.csv',
              'seed_group': lambda s: s['direct_indirect']},          # direct vs indirect psychotherapy
    'case3': {'records': ROOT / 'case_study_viguie/Viguie_2020/records.csv',
              'split': ROOT / 'case_study_viguie/case3_split_5x5',
              'seeds': ROOT / 'case_study_viguie/seeds/seeds_Viguie_2020.csv',
              'seed_group': lambda s: 'all'},                         # one centroid
}
# Original-text versions (case2orig, case3orig; the versions analysed in the article): identical candidates, labels, folds, seeds and references, but only
# the abstracts distributed with SYNERGY (case_study_synergy/code/build_original_text.py).
for _c in ('case2', 'case3'):
    _d = ROOT / 'case_study_original_text' / f'{_c}orig'
    SYNERGY[f'{_c}orig'] = {'records': _d / 'records.csv', 'split': _d / 'split', 'seeds': SYNERGY[_c]['seeds'],
                            'seed_group': SYNERGY[_c]['seed_group']}
CASES = ['case1', 'case2', 'case3']


def synergy_records(case):
    return {r['openalex_id']: r for r in csv.DictReader(open(SYNERGY[case]['records'], encoding='utf-8'))}


def synergy_seeds(case):
    """[(openalex_id, title, abstract, group)] for a SYNERGY case."""
    recs = synergy_records(case); S = SYNERGY[case]
    rows = list(csv.DictReader(open(S['seeds'], encoding='utf-8')))
    return [(r['openalex_id'], recs[r['openalex_id']]['title'], recs[r['openalex_id']]['abstract'], S['seed_group'](r)) for r in rows]


def candidate_title_abstract(case):
    """[(title, abstract)] in candidate order (title only where no abstract)."""
    if case == 'case1':
        rows = json.loads((ROOT / 'data_v2/case1/evaluation_datasets.json').read_text())['case1']
        return [(r['TI'], r['AB']) for r in rows]
    recs = synergy_records(case)
    cand = list(csv.DictReader(open(SYNERGY[case]['split'] / 'candidates.csv', encoding='utf-8')))
    return [(recs[c['openalex_id']]['title'], recs[c['openalex_id']]['abstract']) for c in cand]


def load_edges(case, graph):
    """Unique undirected pairs (m, 2). graph: citation | semantic_k{5,10,20} | combined_k{..} | none."""
    if graph == 'none':
        return np.empty((0, 2), dtype=np.int64)
    return np.load(ROOT / f'graph_knn/results/{case}/edges_{graph}.npy')


# ---------------------------------------------------------------- calibration
def to_logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return logit(p)


def platt_fit(p_val, y_val):
    """Platt scaling on the logit of the model output; returns (a, b) with p' = expit(a*logit(p)+b)."""
    m = LogisticRegression(penalty=None, solver='lbfgs', max_iter=1000)
    m.fit(to_logit(p_val).reshape(-1, 1), y_val)
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def platt_apply(p, ab):
    a, b = ab
    return expit(a * to_logit(p) + b)


def calibration_intercept_slope(y, p):
    """Calibration slope: logistic regression of y on logit(p). Intercept: calibration-in-the-large,
    fitted with logit(p) as an offset (slope fixed at 1). Ideal values: intercept 0, slope 1."""
    z = to_logit(p)
    slope = LogisticRegression(penalty=None, max_iter=1000).fit(z.reshape(-1, 1), y).coef_[0, 0]

    def nll(a):
        q = expit(a[0] + z)
        return -np.sum(y * np.log(np.clip(q, EPS, 1)) + (1 - y) * np.log(np.clip(1 - q, EPS, 1)))
    intercept = minimize(nll, [0.0], method='BFGS').x[0]
    return float(intercept), float(slope)


# ---------------------------------------------------------------- metrics
def wss_at(y, s, r):
    """Work saved over sampling at recall r (Cohen et al., 2006)."""
    order = np.argsort(-s, kind='stable'); ys = y[order]
    need = int(np.ceil(r * ys.sum()))
    k = int(np.searchsorted(np.cumsum(ys), need) + 1)  # records screened to reach `need` relevant
    return float((len(y) - k) / len(y) - (1 - r))


def tnr_at_recall(y, s, r=0.95):
    """Normalised WSS (Kusa et al., 2023): true-negative rate at the cut-off reaching recall r."""
    order = np.argsort(-s, kind='stable'); ys = y[order]
    k = int(np.searchsorted(np.cumsum(ys), int(np.ceil(r * ys.sum()))) + 1)
    return float((ys[k:] == 0).sum() / (y == 0).sum())


def threshold_metrics(y, p, t):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p >= t, average='binary', zero_division=0)
    return {f'precision_at_{t}': float(pr), f'recall_at_{t}': float(rc), f'f1_at_{t}': float(f1)}


def evaluate(y, p, probabilistic=True):
    """All test metrics for one fold. Probability metrics only for probabilistic outputs."""
    y = np.asarray(y); p = np.asarray(p, float)
    m = {'n': int(len(y)), 'positives': int(y.sum()),
         'roc_auc': float(roc_auc_score(y, p)), 'average_precision': float(average_precision_score(y, p)),
         'wss_at_0.95': wss_at(y, p, .95), 'wss_at_0.99': wss_at(y, p, .99),
         'tnr_at_recall_0.95': tnr_at_recall(y, p, .95)}
    if probabilistic:
        pc = np.clip(p, EPS, 1 - EPS)
        ci, cs = calibration_intercept_slope(y, pc)
        m.update({'brier': float(brier_score_loss(y, pc)), 'log_loss': float(log_loss(y, pc, labels=[0, 1])),
                  'mae': float(np.mean(np.abs(y - pc))), 'calibration_intercept': ci, 'calibration_slope': cs,
                  'mean_predicted': float(pc.mean()), 'observed_rate': float(y.mean())})
        for t in (.5, .6, .7):
            m.update(threshold_metrics(y, pc, t))
    return m


# ---------------------------------------------------------------- results
def save_fold(case, model, fold, payload):
    d = RESULTS / case / model; d.mkdir(parents=True, exist_ok=True)
    (d / f'fold_{fold:02d}.json').write_text(json.dumps(payload, indent=1))


def fold_done(case, model, fold):
    return (RESULTS / case / model / f'fold_{fold:02d}.json').exists()


def summarise(case, model):
    d = RESULTS / case / model
    folds = [json.loads(f.read_text()) for f in sorted(d.glob('fold_*.json'))]
    assert len(folds) == 25, (case, model, len(folds))
    out = {}
    for variant in [k for k in folds[0] if k.startswith('metrics')]:
        keys = folds[0][variant].keys()
        out[variant] = {k: (float(np.mean([f[variant][k] for f in folds])), float(np.std([f[variant][k] for f in folds], ddof=1)))
                        for k in keys if isinstance(folds[0][variant][k], (int, float))}
    (d / 'summary.json').write_text(json.dumps(out, indent=1))
    return out


def local_snapshot(name):
    """Path of the locally cached model snapshot (ROOT/model_cache/hub)."""
    base = ROOT / 'model_cache/hub' / ('models--' + name.replace('/', '--')) / 'snapshots'
    dirs = sorted(d for d in base.iterdir() if d.is_dir()) if base.exists() else []
    if not dirs:
        raise FileNotFoundError(f'{name} not in {base}')
    return str(dirs[-1])


def best_device(allow_mps=True):
    """'cuda' if available, else 'mps' (Apple GPU, if allowed), else 'cpu'."""
    import torch
    if torch.cuda.is_available():
        return 'cuda'
    if allow_mps and torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'
