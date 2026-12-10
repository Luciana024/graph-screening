"""Look up OpenAlex document type, language and source type for every Case Study 1 record (by DOI).
Read-only metadata query; writes data_v2/case1/openalex_types/case1_openalex_types.csv."""
import csv, json, time, urllib.parse, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'data_v2/case1/openalex_types/case1_openalex_types.csv'
rows = json.loads((ROOT / 'data_v2/case1/evaluation_datasets.json').read_text())['case1']
seeds = json.loads((ROOT / 'data_v2/case1/seeds.json').read_text())['case1']
items = [(r['id'], r['doi'], r['class'], 'candidate', r['TI']) for r in rows] + [(s['id'], s['doi'], 1, 'seed', s['TI']) for s in seeds]
found = {}
dois = [d for _, d, _, _, _ in items]
for i in range(0, len(dois), 50):
    q = '|'.join(dois[i:i + 50])
    url = 'https://api.openalex.org/works?per-page=50&select=doi,type,type_crossref,language,primary_location&filter=doi:' + urllib.parse.quote(q, safe='|:/')
    with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'research-metadata-lookup/1.0'}), timeout=60) as r:
        for w in json.loads(r.read())['results']:
            d = (w.get('doi') or '').lower().replace('https://doi.org/', '')
            src = ((w.get('primary_location') or {}).get('source') or {})
            found[d] = (w.get('type'), w.get('type_crossref'), w.get('language'), src.get('type'), src.get('display_name'))
    time.sleep(1)
with OUT.open('w', newline='', encoding='utf-8') as f:
    wr = csv.writer(f); wr.writerow(['id', 'doi', 'label', 'role', 'openalex_type', 'crossref_type', 'language', 'source_type', 'source', 'title'])
    for id_, d, lab, role, ti in items:
        t = found.get(d.lower(), (None,) * 5)
        wr.writerow([id_, d, lab, role, *t, ti])
print('records', len(items), 'found in OpenAlex', sum(d.lower() in found for d in dois))
