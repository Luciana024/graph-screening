"""Case Study 1 data, second revision (data_v2/case1).

Starts from the frozen first-revision dataset (same 315 candidates, labels, seeds and
25 folds) and fills empty abstracts with the texts found in abstract_fill_case1
(OpenAlex / Semantic Scholar). Records with no abstract found stay title-only.
MiniLM features are recomputed from scratch; no cached embedding is reused.
"""
import csv, hashlib, json, os, shutil, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / '_first_revision_archive/outputs/case1_split_5x5_20261112'
FILL = ROOT / 'abstract_fill_case1/case1_missing_abstracts_lookup.csv'
OUT = ROOT / 'data_v2/case1'
os.environ['SOSS_REVISION_OUT'] = str(OLD)  # only used to locate local model weights
sys.path.insert(0, str(ROOT / 'literature_review/experiments'))
from experiment_common import init_torch, local_model, texts


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(OUT)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = json.loads((OLD / 'evaluation_datasets.json').read_text())['case1']
    fill = {r['id']: r for r in csv.DictReader(open(FILL, encoding='utf-8-sig'))}
    n_filled = 0
    for r in rows:
        r['AB_source'] = 'source workbook'
        if not r['AB'].strip():
            f = fill[r['id']]
            assert f['doi'] == r['doi']
            if f['abstract'].strip():
                r['AB'] = f['abstract'].strip(); r['AB_source'] = f['source']; n_filled += 1
            else:
                r['AB_source'] = 'none (title only)'
    (OUT / 'evaluation_datasets.json').write_text(json.dumps({'case1': rows}, ensure_ascii=False, indent=1))
    for name in ['splits.json', 'seeds.json']:
        shutil.copy(OLD / name, OUT / name)

    init_torch()
    from sentence_transformers import SentenceTransformer
    ckpt = local_model('sentence-transformers/all-MiniLM-L6-v2')
    enc = SentenceTransformer(ckpt, device='cpu'); enc.max_seq_length = 256
    E = enc.encode(texts(rows), batch_size=32, normalize_embeddings=True)
    np.save(OUT / 'case1_minilm_documents.npy', E.astype(np.float32))
    old = np.load(OLD / 'case1_minilm_documents.npy')
    changed = [rows[i]['id'] for i in range(len(rows)) if np.max(np.abs(E[i] - old[i])) > 1e-4]

    y = [r['class'] for r in rows]
    info = {'n': len(rows), 'relevant': sum(y), 'abstracts_filled': n_filled,
            'title_only': [r['id'] for r in rows if not r['AB'].strip()],
            'title_only_relevant': sum(r['class'] for r in rows if not r['AB'].strip()),
            'embeddings_changed_vs_previous': changed, 'encoder': ckpt, 'max_seq_length': 256,
            'splits_sha256_same_as_previous': hashlib.sha256((OUT / 'splits.json').read_bytes()).hexdigest()
                                             == hashlib.sha256((OLD / 'splits.json').read_bytes()).hexdigest(),
            'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (OUT / 'build_info.json').write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=1))


if __name__ == '__main__':
    main()
