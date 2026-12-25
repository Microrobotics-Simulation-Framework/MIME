"""python up.py OUT ID[+ID..] [set=poses.json] [shrink=..] [a=6,6,10] [b=8,8,12] [L=..] [m=..]: upper side and placement mark on the leaves of the answer; one record a pose"""
import sys, os, json, time, resource, traceback, numpy as np
from geom import Ellipsoid
from d3geo import bodies
from upper3 import Points, Field
import pmark
out = sys.argv[1]; kw = dict(a.split('=') for a in sys.argv[3:]); os.makedirs(out, exist_ok=True); P = json.load(open(kw.get('set', 'poses.json'))); oa, ob = (tuple(int(i) for i in kw.get(k, d).split(',')) for k, d in (('a', '6,6,10'), ('b', '8,8,12')))
for nm in sys.argv[2].split('+'):
    t = [time.time()]; tick = lambda: t.append(time.time()); c = P[nm]; o = dict(case=nm, kind=c['kind'], gap=c['gap'], opts=kw)
    try:
        g = (bodies(c), Ellipsoid(c['cavity']['c'], c['cavity']['r']), c['mid'], 1., int(kw.get('L', c['L'])), float(kw.get('m', 3)))
        A = Points(*g, oa); tick(); o['leaves'] = len(A.lv); o['points'] = [A.n]
        if 'shrink' not in kw:
            for s in ('P5', 'P5c'):
                try: o['place_' + s] = pmark.mark(c, A.lv, s)
                except MemoryError as x: o['place_' + s] = [None, str(x)]
        tick(); print(nm, o.get('place_P5'), o.get('place_P5c'), flush=True)
        B = Points(*g, ob); tick(); o['points'].append(B.n); F = Field(A, B, float(kw.get('shrink', 0))).solve(A); tick(); o['UA'] = F.value(A).tolist(); o['by'] = F.by.tolist(); tick(); o['U'] = F.value(B).tolist(); tick(); o['info'] = F.info
    except Exception as x: traceback.print_exc(); o['error'] = repr(x)
    o['t'] = np.diff(t).tolist(); o['peak'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024; json.dump(o, open('%s/%s%s.json' % (out, nm, kw.get('tag', '')), 'w'), default=lambda v: v.item())
    print(nm, 't', np.round(o['t']).tolist(), 'peak %.1f' % (o['peak'] / 2**30), o.get('info'), o.get('error', ''), flush=True)
