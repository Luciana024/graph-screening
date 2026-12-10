"""Case Study 3 (Viguie et al., 2021; SYNERGY+): seeds, candidate pool and 5x5 splits (data only).

Seeds: studies cited by the five earlier reviews named in the original review (Schaeffer et al.
2012; Ciscar & Dowling 2014; Chandramowli & Felder 2014; Auffhammer & Mansur 2014; Dell et al.
2014), matched through their OpenAlex reference lists, that the original review finally included
and that have an abstract (23 of 24); removed from the candidate pool. One centroid.
Splits: identical rule to Case Studies 1 and 2 (StratifiedKFold(5, shuffle, seed 20261112 + repeat);
stratified 80/20 train/validation split with seed 20262112 + fold).
"""
import csv, json
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[2]; D = ROOT / 'case_study_viguie'; OUT = D / 'case3_split_5x5'
recs = {r['openalex_id']: r for r in csv.DictReader(open(D / 'Viguie_2020/records.csv', encoding='utf-8'))}
pr = json.load(open(D / 'prior_review_references.json'))
cand_seeds = sorted({x for o in pr for x in o['included']})
cited_by = {x: [o['review'] for o in pr if x in o['included']] for x in cand_seeds}
seeds = [x for x in cand_seeds if recs[x]['has_abstract'] == '1' and recs[x]['label_included'] == '1']
dropped = [x for x in cand_seeds if x not in seeds]
with open(D / 'seeds/seeds_Viguie_2020.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f); w.writerow(['openalex_id', 'doi', 'year', 'title', 'cited_by_reviews', 'abstract_source'])
    for x in seeds:
        r = recs[x]; w.writerow([x, r['doi'], r['publication_year'], r['title'], '; '.join(cited_by[x]), r['abstract_source']])
rows = [r for k, r in recs.items() if k not in set(seeds)]
y = np.array([int(r['label_included']) for r in rows])
OUT.mkdir(exist_ok=True)
assert not any(OUT.iterdir()), 'output folder not empty'
with open(OUT / 'candidates.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f); w.writerow(['index', 'openalex_id', 'label_included', 'label_abstract_included', 'has_abstract'])
    for i, r in enumerate(rows):
        w.writerow([i, r['openalex_id'], r['label_included'], r['label_abstract_included'], r['has_abstract']])
splits, summary = [], []
for repeat in range(5):
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261112 + repeat); tested = []
    for k, (dev, test) in enumerate(outer.split(np.zeros(len(y)), y)):
        fold = repeat * 5 + k
        train, val = train_test_split(dev, test_size=.2, stratify=y[dev], random_state=20262112 + fold)
        parts = {'train': sorted(train.tolist()), 'val': sorted(val.tolist()), 'test': sorted(test.tolist())}
        splits.append({'fold': fold, 'repeat': repeat, 'fold_in_repeat': k, **parts})
        summary.append({'fold': fold, **{f'{p}_n': len(v) for p, v in parts.items()}, **{f'{p}_pos': int(y[v].sum()) for p, v in parts.items()}})
        tested += test.tolist()
    assert sorted(tested) == list(range(len(y)))
(OUT / 'splits.json').write_text(json.dumps({'case3': splits}))
with open(OUT / 'split_summary.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
print(json.dumps({'seeds': len(seeds), 'seed_candidates_dropped': [(x, recs[x]['title'][:70], 'abstract' if recs[x]['has_abstract'] == '1' else 'no abstract') for x in dropped],
                  'seed_abstract_sources': {s: sum(recs[x]['abstract_source'] == s for x in seeds) for s in set(recs[x]['abstract_source'] for x in seeds)},
                  'n_candidates': len(rows), 'n_relevant': int(y.sum()), 'prevalence': round(float(y.mean()), 4),
                  'title_only': sum(r['has_abstract'] == '0' for r in rows),
                  'pos_per_test_fold': sorted({s['test_pos'] for s in summary}), 'pos_per_val_fold': sorted({s['val_pos'] for s in summary}),
                  'train_pos': sorted({s['train_pos'] for s in summary})}, indent=1))
