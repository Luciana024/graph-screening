"""Build the data package for the Zenodo deposit.

Release case names: case1 (Case Study 1), case2 = case2orig, case3 = case3orig (original SYNERGY+ text).
Titles and abstracts are not redistributed: Case Study 1 records come from commercial databases, and the
SYNERGY+ texts are available from SYNERGY+ itself. Usage: ~/venvs/soss-ra/bin/python build_zenodo_release.py
"""
import csv, gzip, json, shutil
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'experiments_v2/results'
OUT = ROOT / 'zenodo_release/screening_graph_data'
CASES = {'case1': 'case1', 'case2': 'case2orig', 'case3': 'case3orig'}

MODELS = {
    # main comparison (Table 2)
    'sbert_seed_ranking': 'SBERT (semantic ranking)', 'sbert_lr': 'SBERT + LR',
    'gnn_sage_none': 'SBERT + MLP (no edges)', 'gnn_sage_combined_k10': 'SBERT + GraphSAGE',
    'tfidf_lr': 'TF-IDF + LR', 'tfidf_svm': 'TF-IDF + SVM', 'specter2_lr': 'SPECTER2 + LR',
    'finetuned_sbert': 'Fine-tuned SBERT', 'llm_qwen05b_zeroshot': 'Qwen2.5-0.5B (zero-shot)',
    'label_propagation_combined_k10': 'Label propagation (combined graph)',
    # graph ablation (Table 3) and k sensitivity (Fig. 3, Table S2)
    'gnn_sage_citation': 'SBERT + GraphSAGE, citation edges only',
    'gnn_sage_semantic_k10': 'SBERT + GraphSAGE, semantic edges only (k = 10)',
    'gnn_sage_combined_k5': 'SBERT + GraphSAGE, combined graph (k = 5)',
    'gnn_sage_combined_k20': 'SBERT + GraphSAGE, combined graph (k = 20)',
    'label_propagation_citation': 'Label propagation (citation graph)',
    'label_propagation_semantic_k10': 'Label propagation (semantic graph, k = 10)',
    # architectures (Table S3)
    'gnn_gcn_none': 'SBERT + GCN (no edges)', 'gnn_gcn_combined_k10': 'SBERT + GCN, combined graph',
    'gnn_gat_none': 'SBERT + GAT (no edges)', 'gnn_gat_combined_k10': 'SBERT + GAT, combined graph',
}
ARRAYS = {'val_index', 'y_val', 'p_val_raw', 'score_val', 'test_index', 'y', 'p_raw', 'p_cal', 'score',
          'metrics', 'metrics_raw', 'metrics_calibrated', 'val_loss_by_epoch', 'grid_val_log_loss'}


def doi_key(s):
    return str(s).strip().lower().replace('http://dx.doi.org/', '').replace('https://doi.org/', '')


def write_csv(path, rows, cols):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)


def case1_tables(d):
    rows = json.loads((ROOT / 'data_v2/case1/evaluation_datasets.json').read_text())['case1']
    seeds = json.loads((ROOT / 'data_v2/case1/seeds.json').read_text())['case1']
    a = pd.read_excel(ROOT / 'literature_review/data/top_gnn_ranked (30July)_LL（manual annotation)_2step.xlsx')
    a['k'] = a['DI'].map(doi_key); a = a.drop_duplicates('k')
    ta = dict(zip(a['k'], a['title-abstract relevance']))
    cand = [{'index': i, 'doi': r['doi'], 'label_title_abstract': int(ta[doi_key(r['doi'])]),
             'label_included': int(r['class']), 'has_abstract': int(r['AB_source'] != 'none (title only)'),
             'abstract_source': {'source workbook': 'database export', 'openalex': 'OpenAlex',
                                 'semantic_scholar': 'Semantic Scholar', 'none (title only)': 'none'}[r['AB_source']]}
            for i, r in enumerate(rows)]
    assert len(cand) == 315 and sum(c['label_included'] for c in cand) == 127
    assert sum(c['label_title_abstract'] for c in cand) == 141
    write_csv(d / 'candidates.csv', cand, list(cand[0]))
    grp = {r['DI']: r['domain'] for r in csv.DictReader(open(
        ROOT / '_first_revision_archive/seed_direction_centroids/results/case1/seed_grouping_16.csv', encoding='utf-8-sig'))}
    sd = [{'doi': s['doi'], 'group': grp[s['doi']]} for s in seeds]
    assert len(sd) == 16 and sorted(sum(x['group'] == g for x in sd) for g in ('visitation', 'mobility', 'bias')) == [3, 6, 7]
    shutil.copy(ROOT / 'seed_tiab_ranking/results/case1/seed_embeddings.npy', d / 'embeddings_minilm_seeds.npy')
    write_csv(d / 'seeds.csv', sd, ['doi', 'group'])
    shutil.copy(ROOT / 'data_v2/case1/case1_minilm_documents.npy', d / 'embeddings_minilm_candidates.npy')
    return json.loads((ROOT / 'data_v2/case1/splits.json').read_text())['case1']


def synergy_tables(d, src):
    base = ROOT / 'case_study_original_text' / src
    recs = {r['openalex_id']: r for r in csv.DictReader(open(base / 'records.csv', encoding='utf-8'))}
    split = list(csv.DictReader(open(base / 'split/candidates.csv', encoding='utf-8')))
    cand = []
    for c in split:
        r = recs[c['openalex_id']]
        assert r['label_included'] == c['label_included']
        cand.append({'index': int(c['index']), 'openalex_id': c['openalex_id'], 'doi': r['doi'],
                     'label_title_abstract': int(r['label_abstract_included']),
                     'label_included': int(r['label_included']), 'has_abstract': int(c['has_abstract']),
                     'publication_year': r['publication_year'], 'type': r['type'], 'language': r['language']})
    write_csv(d / 'candidates.csv', cand, list(cand[0]))
    if src == 'case2orig':
        sp = ROOT / 'case_study_synergy/seeds/seeds_van_Ballegooijen_2024.csv'; grp = lambda s: s['direct_indirect'].lower()
    else:
        sp = ROOT / 'case_study_viguie/seeds/seeds_Viguie_2020.csv'; grp = lambda s: 'all'
    sd = [{'openalex_id': s['openalex_id'], 'doi': recs[s['openalex_id']]['doi'], 'group': grp(s)}
          for s in csv.DictReader(open(sp, encoding='utf-8'))]
    write_csv(d / 'seeds.csv', sd, ['openalex_id', 'doi', 'group'])
    shutil.copy(base / f'split/{src}_minilm_documents.npy', d / 'embeddings_minilm_candidates.npy')
    shutil.copy(base / f'split/{src}_minilm_seeds.npy', d / 'embeddings_minilm_seeds.npy')
    return json.loads((base / 'split/splits.json').read_text())[src]


def predictions(d, src, splits):
    models = dict(MODELS)
    for p in sorted((RES / src).glob('lc_*')):
        models[p.name] = f'Learning curve: {p.name}'
    settings, metrics = {}, []
    with gzip.open(d / 'predictions.csv.gz', 'wt', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['model', 'fold', 'set', 'index', 'y', 'score', 'p_platt'])
        for m in models:
            files = sorted((RES / src / m).glob('fold_*.json'))
            assert len(files) == 25, (src, m, len(files))
            settings[m] = []
            for fp in files:
                r = json.loads(fp.read_text()); k = r['fold']; sp = splits[k]
                prob = bool(r['probabilistic'])
                sv = r['p_val_raw'] if prob else r['score_val']
                st = r['p_raw'] if prob else r['score']
                vi = r.get('val_index', sp['val']); ti = r.get('test_index', sp['test'])
                assert list(vi) == list(sp['val']) and list(ti) == list(sp['test']) and len(st) == len(ti)
                yv = r.get('y_val'); yt = r['y'] if 'y' in r else None
                for j, (i, s) in enumerate(zip(vi, sv)):
                    w.writerow([m, k, 'val', i, yv[j] if yv else '', f'{s:.6g}', ''])
                pc = r.get('p_cal')
                for j, (i, s) in enumerate(zip(ti, st)):
                    w.writerow([m, k, 'test', i, yt[j] if yt else '', f'{s:.6g}', f'{pc[j]:.6g}' if pc else ''])
                settings[m].append({kk: v for kk, v in r.items() if kk not in ARRAYS})
                mr = r.get('metrics_raw', r.get('metrics'))
                row = {'model': m, 'fold': k, **mr}
                for kk, v in (r.get('metrics_calibrated') or {}).items():
                    row[f'platt_{kk}'] = v
                metrics.append(row)
    (d / 'fold_settings.json').write_text(json.dumps({'models': models, 'folds': settings}, indent=1))
    pd.DataFrame(metrics).to_csv(d / 'fold_metrics.csv', index=False)
    for extra in ('seed_sensitivity.json',):
        if (RES / src / extra).exists():
            shutil.copy(RES / src / extra, d / extra)


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    for name, src in CASES.items():
        d = OUT / name; d.mkdir(parents=True)
        splits = case1_tables(d) if name == 'case1' else synergy_tables(d, src)
        assert len(splits) == 25
        json.dump([{'fold': s['fold'], 'repeat': s['repeat'], 'train': s['train'], 'val': s['val'], 'test': s['test']}
                   for s in splits], open(d / 'splits.json', 'w'))
        shutil.copy(ROOT / f'experiments_v2/features/{src}_specter2.npy', d / 'embeddings_specter2_candidates.npy')
        g = ROOT / 'graph_knn/results' / src
        n = len(pd.read_csv(d / 'candidates.csv'))
        for e in ('citation', 'semantic_k5', 'semantic_k10', 'semantic_k20'):
            E = np.load(g / f'edges_{e}.npy'); assert E.max() < n
            pd.DataFrame(E, columns=['source', 'target']).to_csv(d / f'edges_{e}.csv', index=False)
        predictions(d, src, splits)
        print(name, 'done')


if __name__ == '__main__':
    main()
