"""Case Study 1 semantic ranking with seeds encoded like candidates (Review comment 15).

Change from the previous version (seed_direction_centroids): seeds are encoded from
title + abstract with all-MiniLM-L6-v2 (max 256 tokens), the same encoder, text and
settings as the candidate features used by SBERT+LR and GraphSAGE. Previously seeds were
encoded from PDF text truncated to 128 tokens with paraphrase-MiniLM-L6-v2.
Everything else is unchanged: three domain centroids (7/6/3 seeds), maximum cosine
similarity, min-max scaling over the unlabelled candidate pool, same 25 folds.
No labels are used to build the score.
"""
import csv, hashlib, json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'data_v2/case1'
OLD = ROOT / '_first_revision_archive/seed_direction_centroids/results/case1'
OUT = ROOT / 'seed_tiab_ranking/results/case1'
os.environ['SOSS_REVISION_OUT'] = str(SOURCE)
sys.path.insert(0, str(ROOT / 'literature_review/experiments'))
import numpy as np
from experiment_common import init_torch, local_model, metrics, texts

GROUPS = {'visitation': 7, 'mobility': 6, 'bias': 3}
KEYS = ['precision_at_0.5', 'recall_at_0.5', 'f1_at_0.5', 'roc_auc', 'average_precision',
        'brier', 'log_loss', 'mae', 'wss_at_0.95', 'wss_at_0.99']


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f'Results already exist: {OUT}')
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = json.loads((SOURCE / 'seeds.json').read_text())['case1']
    rows = json.loads((SOURCE / 'evaluation_datasets.json').read_text())['case1']
    splits = json.loads((SOURCE / 'splits.json').read_text())['case1']
    # Domain assignment fixed before scoring in seed_direction_centroids (matched by DOI).
    with (OLD / 'seed_grouping_16.csv').open(encoding='utf-8-sig') as f:
        assigned = {r['DI']: r['domain'] for r in csv.DictReader(f)}
    assert len(assigned) == 16 and set(assigned) == {r['doi'] for r in seeds}
    assert sorted(assigned.values()).count('visitation') == 7 and list(assigned.values()).count('mobility') == 6
    assert not {r['doi'] for r in seeds} & {r['doi'] for r in rows}
    assert all(r['TI'].strip() and r['AB'].strip() for r in seeds)

    init_torch()
    from sentence_transformers import SentenceTransformer
    checkpoint = local_model('sentence-transformers/all-MiniLM-L6-v2')
    enc = SentenceTransformer(checkpoint, device='cpu'); enc.max_seq_length = 256
    E = enc.encode(texts(rows), batch_size=32, normalize_embeddings=True)
    frozen = np.load(SOURCE / 'case1_minilm_documents.npy')
    diff = float(np.max(np.abs(E - frozen)))
    assert diff < 1e-4, f'candidate re-encoding does not match frozen features: {diff}'
    E = frozen  # use exactly the features of SBERT+LR / GraphSAGE
    S = enc.encode(texts(seeds), batch_size=32, normalize_embeddings=True)
    seed_tokens = [len(enc.tokenizer(t)['input_ids']) for t in texts(seeds)]

    names = [r['doi'] for r in seeds]
    centers = []
    for d in GROUPS:
        c = S[[i for i, n in enumerate(names) if assigned[n] == d]].mean(0); centers.append(c / np.linalg.norm(c))
    sim = E @ np.array(centers).T; raw = sim.max(1)
    score = (raw - raw.min()) / (raw.max() - raw.min())
    np.save(OUT / 'seed_embeddings.npy', S); np.save(OUT / 'domain_centroids.npy', np.array(centers))
    np.save(OUT / 'candidate_scores.npy', score)

    y = np.array([r['class'] for r in rows]); new, old = [], []
    for s in splits:
        te = np.array(s['test'])
        m = metrics(y[te], score[te], .5)
        new.append({'model': 'Seeds: title+abstract, all-MiniLM-L6-v2 (new)', 'fold': s['fold'], **{k: m[k] for k in KEYS}})
        rec = {'case': 'case1', 'fold': s['fold'], 'repeat': s['repeat'], 'model': 'SBERT_seed_ranking_tiab', 'metrics': m,
               'test': [{'id': rows[i]['id'], 'y': int(y[i]), 'p': float(score[i])} for i in te]}
        d = OUT / 'runs' / f'fold_{s["fold"]:02d}'; d.mkdir(parents=True)
        (d / 'SBERT_seed_ranking_tiab.json').write_text(json.dumps(rec, indent=2))
        o = json.loads((OLD / 'runs' / f'fold_{s["fold"]:02d}' / 'SBERT_domain_centroids.json').read_text())
        assert [v['id'] for v in o['test']] == [rows[i]['id'] for i in te]
        old.append({'model': 'Seeds: PDF text, paraphrase-MiniLM-L6-v2 (previous)', 'fold': s['fold'], **{k: o['metrics'][k] for k in KEYS}})
    write_csv(OUT / 'fold_metrics.csv', old + new)
    summary = []
    for recs in (old, new):
        r = {'model': recs[0]['model']}
        for k in KEYS:
            v = np.array([x[k] for x in recs]); r[k + '_mean'] = float(v.mean()); r[k + '_std'] = float(v.std(ddof=1))
        summary.append(r)
    write_csv(OUT / 'comparison_mean_std.csv', summary)
    protocol = {'encoder': 'sentence-transformers/all-MiniLM-L6-v2', 'checkpoint': checkpoint, 'max_seq_length': 256,
                'seed_text': 'title + abstract (same as candidates)', 'candidate_features': 'frozen case1_minilm_documents.npy',
                'candidate_reencoding_max_abs_diff': diff, 'seed_token_lengths': seed_tokens,
                'seeds_truncated_at_256': int(sum(t > 256 for t in seed_tokens)),
                'centroids': 'per-domain mean of unit seed vectors, renormalised; max cosine; min-max over 315 candidates',
                'groups': GROUPS, 'labels_used': False,
                'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (OUT / 'protocol.json').write_text(json.dumps(protocol, indent=2, ensure_ascii=False))
    for r in summary:
        print(r['model']); print('  ' + '  '.join(f'{k}={r[k+"_mean"]:.3f}±{r[k+"_std"]:.3f}' for k in KEYS))
    print('candidate re-encoding max diff', diff, '| seed tokens', seed_tokens)


if __name__ == '__main__':
    main()
