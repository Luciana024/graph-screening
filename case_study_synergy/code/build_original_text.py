"""Original-text versions of Case Studies 2 and 3 (case2orig, case3orig): the versions analysed in the article.

Identical to the versions with retrieved abstracts (case2, case3) in every respect (records, exclusions including non-English records,
candidate pool, labels, 25 folds, seeds, reference lists and citation edges) except the abstracts:
only abstracts distributed with SYNERGY are kept (abstract_source == 'synergy', after the same
copyright cleaning); abstracts retrieved later (OpenAlex API, PubMed, Semantic Scholar, Crossref,
original review database) are removed, so those records are represented by their title only.
Outputs: case_study_original_text/<case>orig/{records.csv, references.jsonl, split/{candidates.csv, splits.json}}
Usage: python build_original_text.py case2|case3
"""
import csv, json, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = {'case2': (ROOT / 'case_study_synergy/van_Ballegooijen_2024', ROOT / 'case_study_synergy/case2_split_5x5'),
       'case3': (ROOT / 'case_study_viguie/Viguie_2020', ROOT / 'case_study_viguie/case3_split_5x5')}


def main(case):
    rec_dir, split_dir = SRC[case]; new = case + 'orig'
    out = ROOT / 'case_study_original_text' / new; (out / 'split').mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(rec_dir / 'records.csv', encoding='utf-8'))); fields = list(rows[0].keys())
    kept = removed = 0
    for r in rows:
        if r['has_abstract'] == '1' and r['abstract_source'] != 'synergy':
            r['abstract'] = ''; r['has_abstract'] = '0'; r['abstract_source'] = 'removed (not in SYNERGY)'; removed += 1
        kept += r['has_abstract'] == '1'
        r['text'] = (r['title'] + ' ' + r['abstract']).strip()
    with open(out / 'records.csv', 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    shutil.copyfile(rec_dir / 'references.jsonl', out / 'references.jsonl')
    by = {r['openalex_id']: r for r in rows}
    cand = list(csv.DictReader(open(split_dir / 'candidates.csv', encoding='utf-8'))); cf = list(cand[0].keys())
    for c in cand:
        c['has_abstract'] = by[c['openalex_id']]['has_abstract']
    with open(out / 'split' / 'candidates.csv', 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cf); w.writeheader(); w.writerows(cand)
    splits = json.loads((split_dir / 'splits.json').read_text())[case]
    (out / 'split' / 'splits.json').write_text(json.dumps({new: splits}))
    pos = [c for c in cand if c['label_included'] == '1']
    info = {'case': new, 'records': len(rows), 'abstracts_kept_from_synergy': kept, 'abstracts_removed': removed,
            'candidates': len(cand), 'candidates_title_only': sum(c['has_abstract'] == '0' for c in cand),
            'relevant': len(pos), 'relevant_title_only': sum(c['has_abstract'] == '0' for c in pos)}
    (out / 'build_info.json').write_text(json.dumps(info, indent=1)); print(json.dumps(info))


if __name__ == '__main__':
    main(sys.argv[1])
