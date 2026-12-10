"""Graphs for the SYNERGY case studies (case2, case3); same rules as build_graphs_case1.py.

Citation edges: two candidates are linked if the OpenAlex ID of one appears in the OpenAlex
reference list (referenced_works) of the other; only links between candidates (seeds excluded).
Semantic edges: kNN (k = 5, 10, 20) on the frozen all-MiniLM-L6-v2 embeddings, union
symmetrisation. Labels (final inclusion) are used only for the descriptive statistics.
Outputs: graph_knn/results/<case>/edges_<graph>.npy, graph_statistics.csv, metadata.json
Usage: python build_graphs_synergy.py case2|case3
"""
import csv, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(ROOT / 'experiments_v2'))
from build_graphs_case1 import knn_adjacency, stats, KS
from common import SYNERGY, load_case, synergy_records


def main(case):
    OUT = ROOT / 'graph_knn/results' / case; OUT.mkdir(parents=True, exist_ok=True)
    D = load_case(case); ids = D['ids']; idx = {k: i for i, k in enumerate(ids)}; y = D['y']; n = len(y)
    E = D['E'] / np.linalg.norm(D['E'], axis=1, keepdims=True)
    refs = {}
    for line in open(SYNERGY[case]['records'].parent / 'references.jsonl', encoding='utf-8'):
        r = json.loads(line); refs[r['openalex_id']] = r['referenced_works']
    C = np.zeros((n, n), bool)
    for a in ids:
        for b in refs.get(a, []):
            j = idx.get(b)
            if j is not None and j != idx[a]:
                C[idx[a], j] = C[j, idx[a]] = True
    recs = synergy_records(case)
    meta = {'missing_doi': sum(not recs[k]['doi'] for k in ids), 'missing_reflist': sum(not refs.get(k) for k in ids),
            'title_only': sum(recs[k]['has_abstract'] == '0' for k in ids)}
    graphs = {'citation': C}
    for k in KS:
        S = knn_adjacency(E, k); graphs[f'semantic_k{k}'] = S; graphs[f'combined_k{k}'] = S | C
    out = []
    for name, A in graphs.items():
        np.save(OUT / f'edges_{name}.npy', np.argwhere(np.triu(A, 1)).astype(np.int64))
        s = {'graph': name, **stats(A, y)}
        if name.startswith('combined'):
            S = graphs[name.replace('combined', 'semantic')]
            s['shared'] = int(np.triu(S & C, 1).sum()); s['citation_only_new'] = int(np.triu(C & ~S, 1).sum())
        out.append(s)
    keys = list(out[-1])
    with (OUT / 'graph_statistics.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(out)
    (OUT / 'metadata.json').write_text(json.dumps({'n': n, 'relevant': int(y.sum()), **meta}, indent=2))
    for s in out:
        print(' | '.join(f'{k}={v:.3f}' if isinstance(v, float) else f'{k}={v}' for k, v in s.items()))
    print(meta, 'n', n, 'relevant', int(y.sum()))


if __name__ == '__main__':
    main(sys.argv[1])
