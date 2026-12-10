"""Case Study 2 (van Ballegooijen et al., 2024; SYNERGY+): candidate pool, 5x5 splits,
frozen MiniLM features and seed-based semantic ranking.

Label: final inclusion in the original review (label_included). Records excluded at
title/abstract or full-text stage are irrelevant. Corpus: all English records with a title or
abstract, as released in SYNERGY+ (abstracts only from the SYNERGY+ release; reviews and other record types retained, so that the task
reproduces the original screening). Seeds: 17 studies included in Meerwijk et al. (2016) and
in the original review; removed from the candidate pool.

Splits follow Case Study 1 exactly: for repeat r, StratifiedKFold(5, shuffle, seed 20261112+r);
within each outer development set, a stratified 80/20 train/validation split (seed 20262112+fold).

Text: title + ' ' + abstract (title only where no abstract), encoded with all-MiniLM-L6-v2,
max 256 tokens, unit-normalised; the same encoding is used for seeds and candidates.
Semantic ranking: one centroid per seed group (direct / indirect psychotherapy, the
distinction studied by the original review, fixed before scoring), maximum cosine
similarity, min-max scaling over the unlabelled candidate pool. No labels used.
"""
import csv, hashlib, json, os, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / 'case_study_synergy'
OUT = D / 'case2_split_5x5'
os.environ['SOSS_REVISION_OUT'] = str(ROOT / 'data_v2/case1')  # models are loaded from ROOT/model_cache
sys.path.insert(0, str(ROOT / 'literature_review/experiments'))
from experiment_common import init_torch, local_model, metrics
from sklearn.model_selection import StratifiedKFold, train_test_split

KEYS = ['precision_at_0.5', 'recall_at_0.5', 'f1_at_0.5', 'roc_auc', 'average_precision',
        'brier', 'log_loss', 'mae', 'wss_at_0.95', 'wss_at_0.99']


def text(title, abstract):
    return (title + ' ' + abstract).strip()


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(OUT)
    OUT.mkdir(parents=True, exist_ok=True)
    recs = list(csv.DictReader(open(D / 'van_Ballegooijen_2024/records.csv', encoding='utf-8')))
    seeds = list(csv.DictReader(open(D / 'seeds/seeds_van_Ballegooijen_2024.csv', encoding='utf-8')))
    sid = {s['openalex_id'] for s in seeds}
    assert len(seeds) == 17 and all(s['corpus_label_included'] == '1' for s in seeds)
    byid = {r['openalex_id']: r for r in recs}
    assert sid <= set(byid)
    rows = [r for r in recs if r['openalex_id'] not in sid]
    y = np.array([int(r['label_included']) for r in rows])
    assert len(rows) == 8390 and y.sum() == 164

    with (OUT / 'candidates.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['index', 'openalex_id', 'label_included', 'label_abstract_included', 'has_abstract'])
        for i, r in enumerate(rows):
            w.writerow([i, r['openalex_id'], r['label_included'], r['label_abstract_included'], r['has_abstract']])

    splits, summary = [], []
    for repeat in range(5):
        outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261112 + repeat)
        tested = []
        for k, (dev, test) in enumerate(outer.split(np.zeros(len(y)), y)):
            fold = repeat * 5 + k
            train, val = train_test_split(dev, test_size=.2, stratify=y[dev], random_state=20262112 + fold)
            parts = {'train': sorted(train.tolist()), 'val': sorted(val.tolist()), 'test': sorted(test.tolist())}
            assert set(train) | set(val) | set(test) == set(range(len(y)))
            splits.append({'fold': fold, 'repeat': repeat, 'fold_in_repeat': k, **parts})
            summary.append({'fold': fold, **{f'{p}_n': len(v) for p, v in parts.items()},
                            **{f'{p}_pos': int(y[v].sum()) for p, v in parts.items()}})
            tested += test.tolist()
        assert sorted(tested) == list(range(len(y)))
    (OUT / 'splits.json').write_text(json.dumps({'case2': splits}))
    with (OUT / 'split_summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)

    if '--data-only' in sys.argv:
        print(json.dumps({'n_candidates': len(rows), 'n_relevant': int(y.sum()), 'title_only': sum(r['has_abstract'] == '0' for r in rows),
                          'pos_per_test_fold': sorted({x['test_pos'] for x in summary}), 'pos_per_val_fold': sorted({x['val_pos'] for x in summary})}))
        return
    init_torch()
    from sentence_transformers import SentenceTransformer
    ckpt = local_model('sentence-transformers/all-MiniLM-L6-v2')
    enc = SentenceTransformer(ckpt, device='cpu'); enc.max_seq_length = 256
    E = enc.encode([text(r['title'], r['abstract']) for r in rows], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    np.save(OUT / 'case2_minilm_documents.npy', E.astype(np.float32))
    stexts = [text(byid[s['openalex_id']]['title'], byid[s['openalex_id']]['abstract']) for s in seeds]
    S = enc.encode(stexts, normalize_embeddings=True)
    np.save(OUT / 'case2_minilm_seeds.npy', S)
    tok = [len(enc.tokenizer(t)['input_ids']) for t in stexts]

    groups = sorted({s['direct_indirect'] for s in seeds})
    centers = []
    for g in groups:
        c = S[[i for i, s in enumerate(seeds) if s['direct_indirect'] == g]].mean(0); centers.append(c / np.linalg.norm(c))
    raw = (E @ np.array(centers).T).max(1)
    score = (raw - raw.min()) / (raw.max() - raw.min())
    np.save(OUT / 'case2_seed_ranking_scores.npy', score)

    fm = []
    for s in splits:
        te = np.array(s['test']); m = metrics(y[te], score[te], .5)
        fm.append({'fold': s['fold'], **{k: m[k] for k in KEYS}})
    with (OUT / 'seed_ranking_fold_metrics.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(fm[0])); w.writeheader(); w.writerows(fm)
    summ = {k: (float(np.mean([r[k] for r in fm])), float(np.std([r[k] for r in fm], ddof=1))) for k in KEYS}
    protocol = {'n_candidates': len(rows), 'n_relevant': int(y.sum()), 'n_seeds': len(seeds),
                'seed_groups': {g: sum(s['direct_indirect'] == g for s in seeds) for g in groups},
                'seed_token_lengths': tok, 'encoder': ckpt, 'max_seq_length': 256,
                'title_only_candidates': sum(r['has_abstract'] == '0' for r in rows),
                'seed_ranking_summary': summ,
                'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (OUT / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    print(json.dumps({k: protocol[k] for k in ['n_candidates', 'n_relevant', 'n_seeds', 'seed_groups', 'title_only_candidates']}))
    print('seed tokens', tok)
    print('pos per test fold', [x['test_pos'] for x in summary], 'pos per val fold', sorted({x['val_pos'] for x in summary}))
    for k, (a, b) in summ.items():
        print(f'{k}: {a:.3f} ± {b:.3f}')


if __name__ == '__main__':
    main()
