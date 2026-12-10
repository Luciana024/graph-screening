"""Build a SYNERGY+ case study corpus.

Same rules for every dataset:
  * text: title from OpenAlex; abstract from the SYNERGY+ field abstract_inverted_index_cleaned,
    otherwise (optional, --original-db=<json>) the abstract in the database published by the
    original review team, matched by DOI, otherwise the published abstract retrieved by fetch_abstracts.py (OpenAlex API, Semantic
    Scholar, PubMed, Crossref; source recorded per record); valid if >= 20 words or >= 100
    characters; records without an abstract from any source keep their title only;
  * removed: records with neither title nor abstract; non-English publications
    (OpenAlex language != 'en'); titles in square brackets, which denote English
    translations of non-English titles; records on a manually verified non-English list
    (if a list exists for the dataset); abstracts on a manually verified 'not an abstract'
    list are discarded (title only);
  * copyright or database statements at the end of an abstract are removed;
  * all other records are retained, whatever their type (reviews, letters, book chapters ...);
  * references: OpenAlex referenced_works from the SYNERGY+ release.
Labels: label_included (final inclusion, main label) and label_abstract_included (reference).
Usage: python build_synergy_case.py <SYNERGY key> <raw dir> <output dir> <retrieved_abstracts.json> [manual_checks.json]
"""
import csv, glob, json, os, re, sys, zipfile
from collections import Counter

KEY, RAW, OUT = sys.argv[1], sys.argv[2].rstrip('/') + '/', sys.argv[3].rstrip('/') + '/'
ORIG_DB = {}
for a in [x for x in sys.argv if x.startswith('--original-db=')]:
    ORIG_DB = json.load(open(a.split('=', 1)[1])); sys.argv.remove(a)
RETRIEVED = json.load(open(sys.argv[4]))
MANUAL = json.load(open(sys.argv[5])) if len(sys.argv) > 5 else {'non_english_text': {}, 'junk_abstract': {}}
os.makedirs(OUT, exist_ok=True)
BRACKET = re.compile(r'^\s*\[[^\]]{10,}\]')


def clean(s):
    return re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', ' ', s or '')).strip()


def recon(inv):
    if not inv:
        return ''
    return clean(' '.join(w for _, w in sorted((p, w) for w, ps in inv.items() for p in ps)))


COPYRIGHT = re.compile(r'[\(\[]?\s*(©|\(c\)\s*\d{4}|copyright\b|all rights reserved|psycinfo database record|'
                       r'published by elsevier|elsevier (ltd|b\.v\.|inc)\b)', re.I)


def strip_copyright(a):
    """Remove a copyright or database statement at the end of an abstract (only if it starts in
    the second half of the text, so that no abstract content is removed)."""
    for m in COPYRIGHT.finditer(a):
        if m.start() > len(a) / 2:
            return a[:m.start()].rstrip(' .;,(') + '.'
    return a


def valid(a):
    return bool(a) and (len(a.split()) >= 20 or len(a) >= 100)


sid = lambda url: url.rsplit('/', 1)[-1].upper()
works = []
for f in sorted(glob.glob(RAW + 'works_*.zip')):
    with zipfile.ZipFile(f) as z:
        for nm in sorted(z.namelist()):
            if nm.endswith('.json'):
                works += json.loads(z.read(nm))
labels = {sid(r['openalex_id']): r for r in csv.DictReader(open(RAW + 'labels.csv', encoding='utf-8'))}
assert len(works) == len(labels)
lab = lambda i, k: int(float(labels[i][k] or 0))
n_raw = len(works)
flow = [('Records released in SYNERGY+', n_raw, works)]


def title_of(w):
    return clean(w.get('title') or w.get('display_name') or '')


def abstract_and_source(w):
    a, src = _abstract_and_source(w)
    return (strip_copyright(a), src) if a else (a, src)


def _abstract_and_source(w):
    a = recon(w.get('abstract_inverted_index_cleaned'))
    if valid(a):
        return a, 'synergy'
    o = ORIG_DB.get((w.get('doi') or '').replace('https://doi.org/', '').strip().lower())
    if o and valid(clean(o['abstract'])):
        return clean(o['abstract']), 'original_review_database'
    r = RETRIEVED.get(sid(w['id']))
    if r and valid(clean(r['abstract'])):
        return clean(r['abstract']), r['source']
    return '', 'none'


def abstract_of(w):
    return abstract_and_source(w)[0]


steps = [('no title and no abstract', lambda w: not title_of(w) and not abstract_of(w)),
         ('non-English publication (OpenAlex language)', lambda w: (w.get('language') or '') != 'en'),
         ('non-English publication (translated title in brackets)', lambda w: bool(BRACKET.match(title_of(w)))),
         ('non-English title or abstract (manual check)', lambda w: sid(w['id']) in MANUAL['non_english_text'])]
removed = []
for name, rule in steps:
    out = [w for w in works if rule(w)]
    works = [w for w in works if not rule(w)]
    removed.append((name, out))

ids = {sid(w['id']) for w in works}
rows, refs_out, edges = [], [], set()
for w in works:
    i = sid(w['id']); title = title_of(w); abstract, source = abstract_and_source(w)
    if i in MANUAL['junk_abstract']:
        abstract, source = '', 'none (discarded: not an abstract)'
    refs = [sid(r) for r in (w.get('referenced_works') or [])]
    internal = sorted({r for r in refs if r in ids and r != i})
    edges |= {tuple(sorted((i, r))) for r in internal}
    src = (w.get('primary_location') or {}).get('source') or {}
    rows.append({'openalex_id': i, 'doi': (w.get('doi') or '').replace('https://doi.org/', '').strip().lower(),
                 'pmid': (re.search(r'(\d+)\s*$', (w.get('ids') or {}).get('pmid') or '') or [None, ''])[1], 'title': title, 'abstract': abstract, 'abstract_source': source,
                 'has_abstract': int(bool(abstract)), 'text': (title + '. ' + abstract) if abstract else title,
                 'label_abstract_included': lab(i, 'label_abstract_included'), 'label_included': lab(i, 'label_included'),
                 'publication_year': w.get('publication_year') or '', 'type': w.get('type') or '',
                 'language': w.get('language') or '', 'journal': src.get('display_name') or '',
                 'is_oa': int((w.get('open_access') or {}).get('is_oa', False)),
                 'n_references': len(refs), 'n_internal_references': len(internal)})
    refs_out.append({'openalex_id': i, 'referenced_works': refs})

with open(OUT + 'records.csv', 'w', newline='', encoding='utf-8') as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
with open(OUT + 'references.jsonl', 'w', encoding='utf-8') as fh:
    for r in refs_out:
        fh.write(json.dumps(r) + '\n')
with open(OUT + 'citation_edges.csv', 'w', newline='', encoding='utf-8') as fh:
    wr = csv.writer(fh); wr.writerow(['source', 'target']); wr.writerows(sorted(edges))
meta = json.load(open(RAW + 'metadata.json'))
json.dump({'key': KEY, 'review_doi': meta['publication']['doi'],
           'eligibility_criteria': meta['publication']['eligibility_criteria'],
           'citation': open(RAW + 'CITATION.txt', encoding='utf-8').read().strip(),
           'data_doi': meta['data'].get('doi') or meta['data'].get('url'),
           'abstract_policy': 'SYNERGY+ abstract_inverted_index_cleaned, else published abstract retrieved on 2026-12-07 from OpenAlex API, Semantic Scholar, PubMed or Crossref'},
          open(OUT + 'review_metadata.json', 'w'), indent=2, ensure_ascii=False)

flow_rows = [{'step': 'Records released in SYNERGY+', 'records': n_raw,
              'final_included': sum(lab(sid(w['id']), 'label_included') for w in flow[0][2]),
              'title_abstract_included': sum(lab(sid(w['id']), 'label_abstract_included') for w in flow[0][2])}]
for name, ws in removed:
    flow_rows.append({'step': 'Excluded: ' + name, 'records': len(ws),
                      'final_included': sum(lab(sid(w['id']), 'label_included') for w in ws),
                      'title_abstract_included': sum(lab(sid(w['id']), 'label_abstract_included') for w in ws)})
flow_rows.append({'step': 'Corpus', 'records': len(rows), 'final_included': sum(r['label_included'] for r in rows),
                  'title_abstract_included': sum(r['label_abstract_included'] for r in rows)})
with open(OUT + 'record_flow.csv', 'w', newline='', encoding='utf-8') as fh:
    wr = csv.DictWriter(fh, fieldnames=list(flow_rows[0])); wr.writeheader(); wr.writerows(flow_rows)
pos = [r for r in rows if r['label_included']]
summary = {'n_records': len(rows), 'final_included': len(pos), 'prevalence': round(len(pos) / len(rows), 4),
           'with_abstract': sum(r['has_abstract'] for r in rows), 'title_only': sum(1 - r['has_abstract'] for r in rows),
           'relevant_with_abstract': sum(r['has_abstract'] for r in pos),
           'abstract_source': dict(Counter(r['abstract_source'] for r in rows)),
           'missing_doi': sum(not r['doi'] for r in rows), 'empty_reference_list': sum(r['n_references'] == 0 for r in rows),
           'citation_edges': len(edges), 'type': dict(Counter(r['type'] for r in rows).most_common()),
           'open_access_share': round(sum(r['is_oa'] for r in rows) / len(rows), 3)}
json.dump({'record_flow': flow_rows, **summary}, open(OUT + 'build_summary.json', 'w'), indent=2)
for f in flow_rows:
    print(f"  {f['step']:62s} {f['records']:6d} {f['final_included']:5d} {f['title_abstract_included']:5d}")
print(json.dumps(summary, indent=1))
