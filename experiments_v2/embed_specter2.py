"""SPECTER2 document embeddings (run in ~/venvs/soss-specter, which has the `adapters` library).

Model: allenai/specter2_base with the proximity adapter allenai/specter2 (the adapter recommended
for general document embeddings). Input: title + [SEP] + abstract (title only where no abstract),
max 512 tokens; embedding = final-layer [CLS] vector (768-d), as in the SPECTER2 model card.
Output: experiments_v2/features/<case>_specter2.npy, row order identical to common.load_case.
Usage: python embed_specter2.py case1|case2|case3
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


def records(case):
    return candidate_title_abstract(case)


def main(case):
    out = ROOT / 'experiments_v2/features' / f'{case}_specter2.npy'
    out.parent.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained('allenai/specter2_base')
    model = AutoAdapterModel.from_pretrained('allenai/specter2_base')
    model.load_adapter('allenai/specter2', source='hf', load_as='proximity', set_active=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; model.to(dev).eval()
    texts = [ti + tok.sep_token + ab if ab.strip() else ti for ti, ab in records(case)]
    vecs = []
    for i in range(0, len(texts), 16):
        b = tok(texts[i:i + 16], padding=True, truncation=True, max_length=512, return_tensors='pt').to(dev)
        with torch.no_grad():
            vecs.append(model(**b).last_hidden_state[:, 0, :].cpu().numpy())
        if i % 800 == 0:
            print(case, i, len(texts), flush=True)
    E = np.vstack(vecs).astype(np.float32)
    np.save(out, E)
    (out.with_suffix('.json')).write_text(json.dumps({'base': 'allenai/specter2_base', 'adapter': 'allenai/specter2 (proximity)',
                                                      'input': 'title [SEP] abstract; title only if no abstract', 'max_length': 512,
                                                      'pooling': 'CLS', 'shape': list(E.shape)}, indent=1))
    print('saved', out, E.shape)


if __name__ == '__main__':
    main(sys.argv[1])
