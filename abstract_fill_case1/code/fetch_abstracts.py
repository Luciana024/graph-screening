"""Look up abstracts for Case Study 1 records whose AB field is empty in the source workbook.
Sources tried in order: OpenAlex, Crossref, Semantic Scholar. Results are written for manual
review; the source workbook and frozen dataset are not modified."""
import csv, html, json, re, time, urllib.parse, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'abstract_fill_case1'
UA = {'User-Agent': 'research-abstract-lookup/1.0'}

def get(url):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
            return json.loads(r.read().decode())
    except Exception as e:
        return {'_error': str(e)}

def openalex(doi):
    d = get('https://api.openalex.org/works/doi:' + urllib.parse.quote(doi))
    inv = d.get('abstract_inverted_index')
    if not inv: return '', d.get('type', d.get('_error', ''))
    pos = sorted((p, w) for w, ps in inv.items() for p in ps)
    return ' '.join(w for _, w in pos), d.get('type', '')

def crossref(doi):
    d = get('https://api.crossref.org/works/' + urllib.parse.quote(doi))
    a = (d.get('message') or {}).get('abstract', '')
    a = html.unescape(re.sub(r'<[^>]+>', ' ', a))
    return re.sub(r'\s+', ' ', a).strip(), (d.get('message') or {}).get('type', d.get('_error', ''))

def s2(doi):
    d = get('https://api.semanticscholar.org/graph/v1/paper/DOI:' + urllib.parse.quote(doi) + '?fields=abstract,title')
    return (d.get('abstract') or '').strip(), d.get('_error', '')

rows = json.loads((ROOT / '_first_revision_archive/outputs/case1_split_5x5_20261112/evaluation_datasets.json').read_text())['case1']
out = []
for r in rows:
    if r['AB'].strip(): continue
    rec = {'id': r['id'], 'class': r['class'], 'doi': r['doi'], 'title': r['TI'], 'abstract': '', 'source': '', 'type': ''}
    for name, fn in [('openalex', openalex), ('crossref', crossref), ('semantic_scholar', s2)]:
        a, t = fn(r['doi']); time.sleep(1)
        if name != 'semantic_scholar' and t and not rec['type']: rec['type'] = t
        if len(a) > 100:
            rec['abstract'], rec['source'] = a, name; break
    out.append(rec)
    print(rec['id'], rec['class'], rec['type'], rec['source'] or 'NOT FOUND', '|', rec['title'][:60], '|', rec['abstract'][:120])
with (OUT / 'case1_missing_abstracts_lookup.csv').open('w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
