"""Two additional graphs for the redundancy analysis (second revision, supplementary).

tfidf_k10  Semantic edges from TF-IDF instead of SBERT. Each text is cut to the first 256
           SBERT tokens (the text SBERT sees; original characters kept via token offsets);
           TF-IDF as in the TF-IDF baselines (uni+bigrams, min_df 2, max 30,000 features,
           sublinear tf), fitted on all candidate texts without labels; cosine kNN, k = 10,
           union symmetrisation.
bc3        Bibliographic coupling: two candidates are linked if their reference lists share at
           least 3 references (2 gave a mean degree of 111 in Case Study 2, above the preset limit of 100) (any reference, inside or outside the candidate pool). References
           are DOIs from the CR field (Case Study 1) or OpenAlex identifiers (Case Study 2).
Labels are used only for the descriptive statistics.
Usage: python build_extra_graphs.py case1|case2|case3
"""
import csv, json, re, sys
from pathlib import Path
import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments_v2'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_case, load_edges, local_snapshot
from build_graphs_case1 import knn_adjacency, stats
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoTokenizer

MIN_SHARED = 3  # raised from 2: with 2, Case Study 2 had mean degree 111 (pre-set limit 100)
DOI = r'10\.\d{4,9}/[^\s;,)]+'


def truncated_texts(texts):
    tok = AutoTokenizer.from_pretrained(local_snapshot('sentence-transformers/all-MiniLM-L6-v2'))
    out = []
    for t in texts:
        enc = tok(t, add_special_tokens=False, return_offsets_mapping=True)
        off = enc['offset_mapping']
        out.append(t if len(off) <= 254 else t[:off[253][1]])  # 256 incl. [CLS] and [SEP]
    return out


def reference_lists(case, n):
    if case == 'case1':
        rows = json.loads((ROOT / 'data_v2/case1/evaluation_datasets.json').read_text())['case1']
        return [set(d.lower().strip() for d in re.findall(DOI, r['CR'])) for r in rows]
    from common import SYNERGY, load_case as _lc
    cand = _lc(case)['ids']
    refs = {}
    for line in open(SYNERGY[case]['records'].parent / 'references.jsonl', encoding='utf-8'):
        r = json.loads(line); refs[r['openalex_id']] = set(r['referenced_works'])
    return [refs.get(c, set()) for c in cand]


def dense_adj(pairs, n):
    A = np.zeros((n, n), bool); A[pairs[:, 0], pairs[:, 1]] = True
    return A | A.T


def main(case):
    D = load_case(case); y = D['y']; n = len(y); OUT = ROOT / 'graph_knn/results' / case
    # TF-IDF semantic graph
    T = truncated_texts(D['texts'])
    X = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True).fit_transform(T)
    Xd = X.toarray().astype(np.float32); Xd /= np.maximum(np.linalg.norm(Xd, axis=1, keepdims=True), 1e-12)
    A_tf = knn_adjacency(Xd, 10); del Xd
    # bibliographic coupling
    R = reference_lists(case, n); vocab = {}
    rows, cols = [], []
    for i, rs in enumerate(R):
        for r in rs:
            rows.append(i); cols.append(vocab.setdefault(r, len(vocab)))
    M = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(n, len(vocab)))
    Cnt = (M @ M.T).tocoo()
    keep = (Cnt.row != Cnt.col) & (Cnt.data >= MIN_SHARED)
    A_bc = np.zeros((n, n), bool); A_bc[Cnt.row[keep], Cnt.col[keep]] = True
    # existing graphs for overlap
    A_sb = dense_adj(load_edges(case, 'semantic_k10'), n); A_ci = dense_adj(load_edges(case, 'citation'), n)
    res = []
    for name, A in [('tfidf_k10', A_tf), (f'bc{MIN_SHARED}', A_bc), ('semantic_k10 (existing)', A_sb), ('citation (existing)', A_ci)]:
        s = {'graph': name, **stats(A, y)}
        iu = np.triu_indices(n, 1); e = A[iu]
        for other, B in [('semantic_k10', A_sb), ('citation', A_ci)]:
            b = B[iu]; s[f'share_also_in_{other}'] = float((e & b).sum() / max(e.sum(), 1))
        res.append(s)
        if not name.endswith('(existing)'):
            np.save(OUT / f'edges_{name}.npy', np.argwhere(np.triu(A, 1)).astype(np.int64))
    # mean SBERT cosine similarity of linked pairs (redundancy with node features)
    E = D['E'] / np.linalg.norm(D['E'], axis=1, keepdims=True)
    def mean_cos(A):
        p = np.argwhere(np.triu(A, 1)); return float(np.mean(np.sum(E[p[:, 0]] * E[p[:, 1]], 1))) if len(p) else float('nan')
    rng = np.random.default_rng(0); rp = rng.integers(0, n, (20000, 2)); rp = rp[rp[:, 0] != rp[:, 1]]
    base = float(np.mean(np.sum(E[rp[:, 0]] * E[rp[:, 1]], 1)))
    for s, A in zip(res, [A_tf, A_bc, A_sb, A_ci]):
        s['mean_sbert_cosine_of_linked_pairs'] = mean_cos(A)
    print(f'{case}: n={n}, relevant={int(y.sum())}, prevalence={y.mean():.3f}, mean SBERT cosine of random pairs={base:.3f}, '
          f'references per article median={np.median([len(r) for r in R]):.0f}, articles with no references={sum(len(r) == 0 for r in R)}')
    for s in res:
        print('  ' + ' | '.join(f'{k}={v:.3f}' if isinstance(v, float) else f'{k}={v}' for k, v in s.items()))
    (OUT / 'extra_graph_statistics.json').write_text(json.dumps({'random_pair_sbert_cosine': base, 'graphs': res}, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
