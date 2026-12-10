"""Record flow of the three candidate pools (Figure: construction of the candidate pools).

Counts are taken from the build records, not typed by hand where a record exists:
  Case Study 1: annotation workbook (343 rows) -> Case1_with_AI_class.xlsx (332) -> DOI de-duplication (331) -> 16 seeds -> 315
  Case Studies 2 and 3: case_study_*/<key>/build_summary.json (SYNERGY+ v3.0 record flow), seeds from the split summaries.
Numbers in parentheses are relevant articles. Usage: python make_flow.py <output.pdf>
"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, EDGE, FILL, XFILL = '#1f1f1e', '#6b6a63', '#9a9890', '#f4f3ef', '#ffffff'
CASE_COL = ['#3b5ba5', '#c8553d', '#2a9d8f']


def synergy(path):
    """(records, title-abstract included, final included) after each step of the SYNERGY+ record flow."""
    flow = {s['step']: s for s in json.loads(Path(path).read_text())['record_flow']}
    g = lambda s: (flow[s]['records'], flow[s]['title_abstract_included'], flow[s]['final_included'])
    notext = flow['Excluded: no title and no abstract']['records']
    ne = sum(flow[k]['records'] for k in ('Excluded: non-English publication (OpenAlex language)',
                                          'Excluded: non-English publication (translated title in brackets)',
                                          'Excluded: non-English title or abstract (manual check)'))
    return g('Records released in SYNERGY+'), notext, ne, g('Corpus')


def case1():
    """Case Study 1 from the annotation workbook (title-abstract and full-text labels) and the frozen pool."""
    import pandas as pd
    a = pd.read_excel(ROOT / 'literature_review/data/top_gnn_ranked (30July)_LL（manual annotation)_2step.xlsx')
    ta, ft = a['title-abstract relevance'], a['相关性0/1/不好判断'].astype(str)
    start = (len(a), int((ta == 1).sum()), int((ft == '1').sum()), int(((ta == 1) & (ft == '0')).sum()),
             int(((ta == 1) & (ft == '无法判断')).sum()))
    key = lambda s: str(s).strip().lower().replace('http://dx.doi.org/', '').replace('https://doi.org/', '')
    a['k'] = a['DI'].map(key); a = a.drop_duplicates('k')
    rows = json.loads((ROOT / 'data_v2/case1/evaluation_datasets.json').read_text())['case1']
    seeds = json.loads((ROOT / 'data_v2/case1/seeds.json').read_text())['case1']
    lab = {key(r['doi']): r['class'] for r in rows}
    pool_ta = int(a[a['k'].isin(lab)]['title-abstract relevance'].sum())
    seed_ta = int(a[a['k'].isin({key(s.get('doi', s.get('DI', ''))) for s in seeds})]['title-abstract relevance'].sum())
    pool = (len(rows), pool_ta, sum(lab.values()))
    mid = (len(rows) + len(seeds), pool_ta + seed_ta, sum(lab.values()) + len(seeds))
    return start, mid, pool, len(seeds)


def fmt(n):
    return f'{n:,}'


def stages(n, ta, ft):
    return f'Title/abstract: {fmt(n - ta)} excluded, {fmt(ta)} included\nFull text: {fmt(ta - ft)} excluded, {fmt(ft)} included'


def main(out):
    s2, nt2, ne2, m2 = synergy(ROOT / 'case_study_synergy/van_Ballegooijen_2024/build_summary.json')
    s3, nt3, ne3, m3 = synergy(ROOT / 'case_study_viguie/Viguie_2020/build_summary.json')
    c1s, c1m, c1p, sd1 = case1()
    seeds = [sd1, 17, 23]
    p2 = (m2[0] - 17, m2[1] - 17, m2[2] - 17); p3 = (m3[0] - 23, m3[1] - 23, m3[2] - 23)
    assert c1p == (315, 141, 127) and c1m == (331, 157, 143) and p2[::2] == (8390, 164) and p3[::2] == (5926, 297)
    cols = [
        dict(title='Case Study 1\nMobile phone app data in urban studies',
             origin='Database search by the authors:\nWeb of Science, Scopus,\nGoogle Scholar, Semantic Scholar',
             start=f'Records labelled by the authors: {c1s[0]}\nTitle/abstract: {c1s[0] - c1s[1]} excluded, {c1s[1]} included\n'
                   f'Full text: {c1s[3]} excluded, {c1s[2]} included, {c1s[4]} undetermined',
             excl='Relevance undetermined: 11\nDuplicate DOI: 1',
             mid=f'{c1m[0]}\n' + stages(*c1m), seeds=seeds[0], pool=c1p),
        dict(title='Case Study 2\nPsychotherapy and suicidal ideation\nand suicide attempts',
             origin='Original review search:\n15,006 records identified\n(van Ballegooijen et al., 2025)',
             start=f'Released in SYNERGY+ v3.0: {fmt(s2[0])}\n' + stages(*s2),
             excl=f'No title or abstract: {nt2}\nNon-English: {ne2}',
             mid=f'{fmt(m2[0])}\n' + stages(*m2), seeds=seeds[1], pool=p2),
        dict(title='Case Study 3\nClimate change adaptation\nand energy demand',
             origin='Original review search:\n10,117 records; 6,684 unique\n(Viguié et al., 2021)',
             start=f'Released in SYNERGY+ v3.0: {fmt(s3[0])}\n' + stages(*s3),
             excl=(f'No title or abstract: {nt3}\n' if nt3 else '') + f'Non-English: {ne3}',
             mid=f'{fmt(m3[0])}\n' + stages(*m3), seeds=seeds[2], pool=p3)]

    fig, ax = plt.subplots(figsize=(14, 7.6)); ax.set_xlim(-0.02, 3.09); ax.set_ylim(1.55, 10); ax.axis('off')
    W, Wx = 0.80, 0.45
    rows = {'title': 9.45, 'origin': 8.35, 'start': 7.0, 'excl': 5.8, 'mid': 4.6, 'seed': 3.4, 'pool': 2.15}
    H = {'origin': 0.85, 'start': 0.95, 'excl': 0.62, 'mid': 0.8, 'seed': 0.5, 'pool': 0.95}

    def box(x, y, w, h, text, fill=FILL, edge=EDGE, ls='-', bold=False, size=7.4, color=INK):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0.012,rounding_size=0.03',
                                    fc=fill, ec=edge, lw=0.9, ls=ls))
        ax.text(x, y, text, ha='center', va='center', fontsize=size, color=color, fontweight='bold' if bold else 'normal',
                linespacing=1.3)

    def arrow(x0, y0, x1, y1, ls='-'):
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle='-|>', color=MUTED, lw=0.9, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=9))

    for i, c in enumerate(cols):
        x = 0.5 + i; xm = x - 0.09; xe = x + 0.33
        ax.text(x, rows['title'], c['title'], ha='center', va='center', fontsize=9.2, fontweight='bold', color=CASE_COL[i],
                linespacing=1.25)
        box(xm, rows['origin'], W, H['origin'], c['origin'], fill='#ffffff', ls=(0, (3, 2)), size=7.3, color=MUTED)
        arrow(xm, rows['origin'] - H['origin'] / 2, xm, rows['start'] + H['start'] / 2, ls=(0, (3, 2)))
        box(xm, rows['start'], W, H['start'], c['start'])
        yb = rows['excl']
        ax.plot([xm, xm], [rows['start'] - H['start'] / 2, rows['mid'] + H['mid'] / 2], color=MUTED, lw=0.9)
        arrow(xm, rows['mid'] + H['mid'] / 2 + 0.02, xm, rows['mid'] + H['mid'] / 2)
        arrow(xm, yb, xe - Wx / 2, yb)
        box(xe, yb, Wx, H['excl'], 'Excluded\n' + c['excl'], fill=XFILL, size=7.3)
        box(xm, rows['mid'], W, H['mid'], c['mid'])
        ax.plot([xm, xm], [rows['mid'] - H['mid'] / 2, rows['pool'] + H['pool'] / 2], color=MUTED, lw=0.9)
        arrow(xm, rows['pool'] + H['pool'] / 2 + 0.02, xm, rows['pool'] + H['pool'] / 2)
        arrow(xm, rows['seed'], xe - Wx / 2, rows['seed'])
        box(xe, rows['seed'], Wx, H['seed'], f'Seed papers\nremoved: {c["seeds"]}', fill=XFILL, size=7.3)
        n, ta, r = c['pool']
        box(xm, rows['pool'], W, H['pool'], f'Candidate pool: {fmt(n)}\n' + stages(n, ta, r)
            + f'\nRelevant {r}, irrelevant {fmt(n - r)}', fill='#ffffff', edge=CASE_COL[i], size=7.4)
    fig.savefig(out, bbox_inches='tight'); fig.savefig(Path(out).with_suffix('.png'), dpi=200, bbox_inches='tight')
    print('saved', out)


if __name__ == '__main__':
    main(sys.argv[1])
