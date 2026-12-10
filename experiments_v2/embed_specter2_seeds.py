"""SPECTER2 embeddings of the seed papers (run in ~/venvs/soss-specter).

Same encoder and input as embed_specter2.py (title [SEP] abstract, max 512 tokens, CLS,
proximity adapter). Output: features/<case>_specter2_seeds.npy and a JSON with the seed
group of each row (Case 1: three application domains fixed before scoring; Case 2: direct
vs indirect psychotherapy, as in the SBERT semantic ranking).
Usage: python embed_specter2_seeds.py case1|case2|case3
"""
import csv, json, os, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('HF_HOME', str(ROOT / 'model_cache'))
import torch
from transformers import AutoTokenizer
from adapters import AutoAdapterModel
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import candidate_title_abstract, synergy_seeds


def seeds(case):
    if case == 'case1':
        rows = json.loads((ROOT / 'data_v2/case1/seeds.json').read_text())['case1']
        grp = {r['DI']: r['domain'] for r in csv.DictReader(open(
            ROOT / '_first_revision_archive/seed_direction_centroids/results/case1/seed_grouping_16.csv', encoding='utf-8-sig'))}
        return [(r['TI'], r['AB'], grp[r['doi']]) for r in rows]
    return [(t, a, g) for _, t, a, g in synergy_seeds(case)]


def main(case):
    tok = AutoTokenizer.from_pretrained('allenai/specter2_base')
    model = AutoAdapterModel.from_pretrained('allenai/specter2_base')
    model.load_adapter('allenai/specter2', source='hf', load_as='proximity', set_active=True); model.eval()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; model.to(dev)
    S = seeds(case)
    texts = [ti + tok.sep_token + ab if ab.strip() else ti for ti, ab, _ in S]
    b = tok(texts, padding=True, truncation=True, max_length=512, return_tensors='pt').to(dev)
    with torch.no_grad():
        E = model(**b).last_hidden_state[:, 0, :].cpu().numpy().astype(np.float32)
    out = ROOT / 'experiments_v2/features' / f'{case}_specter2_seeds.npy'
    np.save(out, E)
    out.with_suffix('.json').write_text(json.dumps({'groups': [g for _, _, g in S]}, indent=1))
    print('saved', out, E.shape, sorted(set(g for _, _, g in S)))


if __name__ == '__main__':
    main(sys.argv[1])
