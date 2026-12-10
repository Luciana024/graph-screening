"""Retrieve published abstracts for SYNERGY+ records that have no abstract in the release.

Only records without a valid abstract in abstract_inverted_index_cleaned are queried. Sources,
in order (a later source is queried only for records still missing an abstract):
  1. OpenAlex API, by OpenAlex ID (abstract_inverted_index)
  2. Semantic Scholar Graph API, batch by DOI
  3. PubMed E-utilities, efetch by PMID (PMIDs from SYNERGY+ labels)
  4. Crossref REST API, by DOI (JATS tags stripped)
Every raw response is stored under <out>/<source>/ so the retrieval can be audited and resumed.
A record counts as having an abstract if the text has >= 20 words or >= 100 characters.
Usage: python fetch_abstracts.py <raw SYNERGY+ dir> <output dir>
"""
import csv, glob, json, os, re, sys, time, urllib.error, urllib.parse, urllib.request, zipfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import date

RAW, OUT = sys.argv[1].rstrip('/') + '/', sys.argv[2].rstrip('/') + '/'
UA = {'User-Agent': 'research-abstract-retrieval/1.0'}
for d in ('openalex', 's2', 'pubmed', 'crossref'):
    os.makedirs(OUT + d, exist_ok=True)


def clean(s):
    return re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', ' ', s or '')).strip()


def recon(inv):
    if not inv:
        return ''
    return clean(' '.join(w for _, w in sorted((p, w) for w, ps in inv.items() for p in ps)))


def valid(a):
    return bool(a) and (len(a.split()) >= 20 or len(a) >= 100)


def http(url, data=None, headers=None, tries=6):
    for t in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers={**UA, **(headers or {})})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(min(60, 2 ** t * 2))
        except Exception:
            time.sleep(min(60, 2 ** t * 2))
    return None


sid = lambda u: u.rsplit('/', 1)[-1].upper()
works = []
for f in sorted(glob.glob(RAW + 'works_*.zip')):
    with zipfile.ZipFile(f) as z:
        for nm in sorted(z.namelist()):
            if nm.endswith('.json'):
                works += json.loads(z.read(nm))
labels = {sid(r['openalex_id']): r for r in csv.DictReader(open(RAW + 'labels.csv', encoding='utf-8'))}
need = {sid(w['id']): w for w in works if not valid(recon(w.get('abstract_inverted_index_cleaned')))}
found = {}
print(f'records {len(works)}, without SYNERGY+ abstract {len(need)}', flush=True)

# 1. OpenAlex
ids = sorted(need)
for i in range(0, len(ids), 50):
    fp = OUT + f'openalex/batch_{i // 50:04d}.json'
    if not os.path.exists(fp):
        url = 'https://api.openalex.org/works?per-page=50&select=id,abstract_inverted_index&filter=openalex_id:' + '|'.join(ids[i:i + 50])
        raw = http(url)
        open(fp, 'wb').write(raw or b'{"results": []}'); time.sleep(0.2)
    for r in json.load(open(fp)).get('results', []):
        a = recon(r.get('abstract_inverted_index'))
        if valid(a):
            found[sid(r['id'])] = (a, 'openalex_api')
print('after OpenAlex:', len(found), flush=True)

# 2. Semantic Scholar (batch by DOI)
doi = lambda w: (w.get('doi') or '').replace('https://doi.org/', '').strip().lower()
todo = [k for k in ids if k not in found and doi(need[k])]
for i in range(0, len(todo), 400):
    fp = OUT + f's2/batch_{i // 400:04d}.json'
    chunk = todo[i:i + 400]
    if not os.path.exists(fp):
        body = json.dumps({'ids': ['DOI:' + doi(need[k]) for k in chunk]}).encode()
        raw = http('https://api.semanticscholar.org/graph/v1/paper/batch?fields=abstract,externalIds', data=body,
                   headers={'Content-Type': 'application/json'}, tries=8)
        open(fp, 'wb').write(raw or b'[]'); time.sleep(3)
    res = json.load(open(fp))
    for k, r in zip(chunk, res if isinstance(res, list) and len(res) == len(chunk) else [None] * len(chunk)):
        if r and valid(clean(r.get('abstract'))):
            found[k] = (clean(r['abstract']), 'semantic_scholar')
print('after Semantic Scholar:', len(found), flush=True)

# 3. PubMed by PMID
def pmid_of(k):  # PMID from the OpenAlex record (ids.pmid, a PubMed URL), else from labels.csv
    v = ((need[k].get('ids') or {}).get('pmid') or labels[k].get('pmid') or '').strip()
    m = re.search(r'(\d+)\s*$', v)
    return m.group(1) if m else ''


pm = {k: pmid_of(k) for k in ids if k not in found}
pm = {k: v for k, v in pm.items() if v}
pmids = sorted(set(pm.values())); abst = {}
for i in range(0, len(pmids), 200):
    fp = OUT + f'pubmed/batch_{i // 200:04d}.xml'
    if not os.path.exists(fp):
        raw = http('https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&retmode=xml&id=' + ','.join(pmids[i:i + 200]))
        open(fp, 'wb').write(raw or b'<PubmedArticleSet/>'); time.sleep(0.4)
    try:
        root = ET.parse(fp).getroot()
    except ET.ParseError:
        continue
    for art in root.iter('PubmedArticle'):
        p = art.findtext('.//PMID')
        txt = clean(' '.join(''.join(x.itertext()) for x in art.iter('AbstractText')))
        if p and valid(txt):
            abst[p] = txt
for k, p in pm.items():
    if p in abst:
        found[k] = (abst[p], 'pubmed')
print('after PubMed:', len(found), flush=True)

# 4. Crossref by DOI
todo = [k for k in ids if k not in found and doi(need[k])]
fp = OUT + 'crossref/crossref.json'
cr = json.load(open(fp)) if os.path.exists(fp) else {}


def one(k):
    d = doi(need[k])
    raw = http('https://api.crossref.org/works/' + urllib.parse.quote(d, safe=''), tries=4)
    if not raw:
        return d, None
    try:
        return d, json.loads(raw)['message'].get('abstract')
    except Exception:
        return d, None


rest = [k for k in todo if doi(need[k]) not in cr]
with ThreadPoolExecutor(4) as ex:
    for n, (d, a) in enumerate(ex.map(one, rest), 1):
        cr[d] = a
        if n % 200 == 0:
            json.dump(cr, open(fp, 'w')); print('  crossref', n, len(rest), flush=True)
json.dump(cr, open(fp, 'w'))
for k in todo:
    a = clean(cr.get(doi(need[k])) or '')
    a = re.sub(r'^(abstract|summary)\s*[:.]?\s*', '', a, flags=re.I)
    if valid(a):
        found[k] = (a, 'crossref')
print('after Crossref:', len(found), flush=True)

json.dump({k: {'abstract': a, 'source': s} for k, (a, s) in found.items()},
          open(OUT + 'retrieved_abstracts.json', 'w'), ensure_ascii=False)
json.dump({'retrieved_on': date.today().isoformat(), 'records': len(works), 'without_synergy_abstract': len(need),
           'retrieved': len(found), 'by_source': {s: sum(v[1] == s for v in found.values())
                                                  for s in ('openalex_api', 'semantic_scholar', 'pubmed', 'crossref')}},
          open(OUT + 'retrieval_summary.json', 'w'), indent=1)
print(open(OUT + 'retrieval_summary.json').read())
