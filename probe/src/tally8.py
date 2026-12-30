"""tally8.py RES.jsonl ...: the table of a scored form (plane or 3-D results): per kind and cell: scenes, worst and median single / mixture, misses, silent misses (counted twice in 'points'); does the error fall; the swimmer's sheet on three body grids; helper term."""
import sys, json, re, statistics as st
from collections import defaultdict
KIND = {'ball-soft': 'disc', 'ball': 'disc', 'box-tilt': 'box', 'block-soft': 'box', 'hairpin-stiff': 'hairpin', 'sheet-dense': 'sheet', 'swim-thin': 'swim', 'round-thin': 'round', 'slot-thin': 'slot', 'joined-dense': 'joined'}
FILM = 'rounds flats post three end corners film'
def kind(n):
    if re.fullmatch(r'(ball|box|turn|dense)-(100|1000)|dense-\d+', n): return 'dense'
    if n in KIND: return KIND[n]
    return 'film' if any(n.startswith(f) for f in FILM.split()) else re.sub(r'-.*', '', n) or n
R = [json.loads(l) for f in sys.argv[1:] for l in open(f)]; None
def body(r): return r['opt_own'] if 'opt_own' in r else 1.
main = [r for r in R if body(r) == 1 and r.get('lift', 1) == 1]; T = defaultdict(list)
for r in main: T[kind(r['scene']), r['cell']].append(r)
print('%-9s %5s %6s %16s %16s %6s %6s %6s' % ('kind', 'cell', 'scenes', 'worst', 'median', 'misses', 'silent', 'points')); tot = defaultdict(lambda: [0, 0, 0, 0])
for (k, c), v in sorted(T.items(), key=lambda q: (-q[0][1], q[0][0])):
    j = [r for r in v if r['verdict'] != 'not judged']; m = [r for r in j if r['verdict'] == 'MISS']; s = [r for r in m if not r.get('warn')]; w = [r.get('worst', 999.) for r in j] or [0]; x = [r.get('worst_mix', 999.) for r in j] or [0]; print('%-9s %5g %3d/%-3d %7.1f / %-7.1f %7.1f / %-7.1f %5d %6d %6d' % (k, c, len(j), len(v), max(w), max(x), st.median(w), st.median(x), len(m), len(s), len(m)+len(s)), ' '.join('%s(%s/%s)' % (r['scene'], r.get('worst', 'stop'), r.get('worst_mix', '')) for r in m)); t = tot[c]; t[0] += len(j); t[1] += len(m); t[2] += len(s); t[3] += len(m)+len(s)
for c, t in tot.items(): print('all at cell %g: judged %d, misses %d, silent %d, points %d' % (c, *t))
E1 = {r['scene']: r for r in main if r['cell'] == 1 and 'worst' in r}
for c in sorted({r['cell'] for r in main if r['cell'] < 1}, reverse=True):
    q = [(r['scene'], r['worst']/E1[r['scene']]['worst']) for r in main if r['cell'] == c and 'worst' in r and r['scene'] in E1 and E1[r['scene']]['worst'] > max(1., 3*r['own'][0])]; lim = .6 if c <= .5 else .75
    if q: g = [v for _, v in q]; print('falling, cell 1 to %g (limit %g of the whole-cell error): %d of %d scenes, median %.2f -> %s; not: %s' % (c, lim, sum(v <= lim for v in g), len(g), st.median(g), 'FALLS' if sum(v <= lim for v in g) >= .8*len(g) and st.median(g) <= lim else 'DOES NOT FALL', [(n, round(v, 2)) for n, v in q if v > lim]))
for r in R:
    if body(r) != 1 and r.get('lift', 1) == 1: b = next((q for q in main if q['scene'] == r['scene'] and q['cell'] == r['cell']), {}); print('body grid %g, cell %g: %s %s / %s (own grid 1: %s / %s)' % (body(r), r['cell'], r['scene'], r.get('worst'), r.get('worst_mix'), b.get('worst'), b.get('worst_mix')))
    if r.get('lift', 1) != 1 and body(r) == 1: print('helper x %g: %s cell %g, a load moves by at most %s %%' % (r['lift'], r['scene'], r['cell'], r.get('moved_by_lift')))
