"""python runp.py rest|path NAMES H,H : runs at H, 2 H and 2 H with the lattice moved by half a cell of H"""
import sys, time, json, resource, traceback, numpy as np
import present, lcore, p4cells, p4rule4, p4look, p4geo, p4place, measure
from scn import *
kind, nm, hs = sys.argv[1:4]; COST = ('unknowns', 'matrix', 'setup', 'fill', 'fillwork', 'points', 'cells', 'hmin')


def go(sc, X, h, mv):
    off = tuple(np.array(sc['off']) + mv); t = time.time()
    try:
        if kind == 'rest': r = present.rest(bare(sc), h=h, off=off, pts=X)
        else: dt, N, ev = when(sc); r = present.path(bare(sc), h=h, off=off, dt=dt, steps=N, pts=X, every=ev)
        r['cost'] = {k: float(r[k]) for k in COST}
    except Refused as e: r = dict(refused=str(e))
    except Exception: r = dict(refused='error ' + traceback.format_exc()[-400:])
    print(sc['name'], h, mv, r.get('refused', 'ok'), 'sec %.0f' % (time.time() - t), 'peak', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, flush=True); return r


for a in nm.split(','):
    sc = get(a); have = {}; X, q = places(sc) if kind == 'rest' else grid(sc); n = len(q)
    for h in map(float, hs.split(',')):
        for z, mv in ((h, 0.), (2 * h, 0.), (2 * h, h / 2)):
            if (z, mv) not in have: have[z, mv] = go(sc, X, z, mv)
        r = have[h, 0.]; o = dict(cost=json.dumps({k: have[z].get('cost') for k, z in (('main', (h, 0.)), ('twin', (2 * h, 0.)), ('moved', (2 * h, h / 2)))}), bad=json.dumps({k: have[z].get('refused') for k, z in (('main', (h, 0.)), ('twin', (2 * h, 0.)), ('moved', (2 * h, h / 2)))}))
        if 'refused' in r: store('p%s_%s_%g' % ('p' if kind == 'path' else '', a, h), **o); continue
        if kind == 'rest':
            s = Sum(q); o.update(key=s.key, n=s.n, sum=s(r['u'][:, :n]), film=r['u'][:, n:], R=r['R'], X=X[n:], warn=r['warn'], marks=json.dumps(r['marks'], default=float))
            for k, z in (('a', (2 * h, 0.)), ('b', (2 * h, h / 2))):
                if 'refused' not in have[z]: d = have[z]['u'] - r['u']; o.update({'dsum' + k: s(d[:, :n]), 'dsq' + k: s.sq(d[:, :n]), 'dfilm' + k: d[:, n:], 'R' + k: have[z]['R'], 'warn' + k: have[z]['warn']})
        else:
            o.update(pack(path_sums(sc, r['u'], r['tu'], X, q)), t=r['t'], tu=r['tu'], F=r['F'], warn=r['warn'], marks=json.dumps(r['marks'], default=float))
            for k, z in (('a', (2 * h, 0.)), ('b', (2 * h, h / 2))):
                if 'refused' not in have[z]: o.update({k + i: v for i, v in pack(path_sums(sc, np.nan_to_num(have[z]['u']) - np.nan_to_num(r['u']), r['tu'], X, q)).items()}); o['F' + k] = have[z]['F']
        store('p%s_%s_%g' % ('p' if kind == 'path' else '', a, h), **o)
