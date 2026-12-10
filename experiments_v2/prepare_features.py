"""Frozen SBERT features and SBERT seed ranking for the SYNERGY case studies (case2, case3).

Candidates and seeds: title + ' ' + abstract (title only where no abstract), all-MiniLM-L6-v2,
max 256 tokens, L2-normalised (identical to Case Study 1). Seed ranking: one centroid per seed
group (case2: direct / indirect psychotherapy; case3: one centroid), maximum cosine similarity,
min-max scaled over the candidate pool. No labels are used.
Outputs (in the case's split folder): <case>_minilm_documents.npy, <case>_minilm_seeds.npy,
<case>_seed_ranking_scores.npy, features_info.json
Usage: python prepare_features.py case2|case3
"""
import json, sys
import numpy as np
from common import best_device, SYNERGY, candidate_title_abstract, synergy_seeds, local_snapshot


def main(case):
    from sentence_transformers import SentenceTransformer
    out = SYNERGY[case]['split']
    enc = SentenceTransformer(local_snapshot('sentence-transformers/all-MiniLM-L6-v2'), device=best_device(allow_mps=False)); enc.max_seq_length = 256
    texts = [(t + ' ' + a).strip() for t, a in candidate_title_abstract(case)]
    E = enc.encode(texts, batch_size=64, normalize_embeddings=True).astype(np.float32)
    seeds = synergy_seeds(case)
    S = enc.encode([(t + ' ' + a).strip() for _, t, a, _ in seeds], normalize_embeddings=True)
    groups = sorted({g for *_, g in seeds}); centres = []
    for g in groups:
        c = S[[i for i, s in enumerate(seeds) if s[3] == g]].mean(0); centres.append(c / np.linalg.norm(c))
    raw = (E @ np.array(centres).T).max(1); score = (raw - raw.min()) / (raw.max() - raw.min())
    np.save(out / f'{case}_minilm_documents.npy', E); np.save(out / f'{case}_minilm_seeds.npy', S)
    np.save(out / f'{case}_seed_ranking_scores.npy', score)
    info = {'case': case, 'n_candidates': len(texts), 'n_seeds': len(seeds),
            'seed_groups': {g: sum(s[3] == g for s in seeds) for g in groups},
            'seed_token_lengths': [len(enc.tokenizer((t + ' ' + a).strip())['input_ids']) for _, t, a, _ in seeds],
            'candidates_over_256_tokens': int(sum(len(enc.tokenizer(t)['input_ids']) > 256 for t in texts))}
    (out / 'features_info.json').write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != 'seed_token_lengths'}))


if __name__ == '__main__':
    main(sys.argv[1])
