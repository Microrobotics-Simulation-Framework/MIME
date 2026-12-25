"""python chk.py SEED FIRST:LAST  two separate fitted solvers on drawn scenes at rest; for slots also: what does filling the slot change in the measures"""
import sys, json, time, traceback, numpy as np, gen, ref, mine, measure as me
from iface import *
a, b = map(int, sys.argv[2].split(':')); L = gen.scenes(int(sys.argv[1]))[a:b]; out = open('out.jsonl', 'a')
def say(**k): z = json.dumps(k, default=float); print(z, flush=True); out.write(z+'\n'); out.flush()
def cmp(sc, p, q, c): f = me.force(p['R'], q['R']); v = me.speed(p['u'], q['u'], c, me.speeds(sc, sc['solids'])); j = me.joint(p['R'], q['R'], nbody(sc)); return dict(force=f[0], where=f[1], joint=j, cell=v['cell'], probe=v['probe'])
for sc in L:
    X, c = points(sc); r = {}
    for k, f in dict(ref=lambda s: ref.rest(s, .5, pts=X), ref4=lambda s: ref.rest(s, .4, pts=X), mine=lambda s: mine.rest(s, pts=X)).items():
        t = time.time()
        try: r[k] = f(sc); r[k]['sec'] = time.time()-t
        except Exception: say(scene=sc['name'], who=k, error=traceback.format_exc()[-300:])
    for x, y in (('ref', 'ref4'), ('mine', 'ref4')):
        if x in r and y in r: say(scene=sc['name'], least=sc['least'], pair=x+'/'+y, **cmp(sc, r[x], r[y], c), leak=r['ref4'].get('leak'), miss=r['ref4'].get('miss'), n=r[x]['n'], sec=r[x]['sec'])
    if sc['group'] == 'slots' and len(sc['wall']['blocks']) == 2 and 'ref' in r:
        p = np.array(sc['probe']); d = p[1]-p[0]; w = 4*np.hypot(*d); B = np.array(sc['wall']['blocks']); e = min((q[1]-q[0] for q in B), key=lambda v: np.hypot(*v)); s = json.loads(json.dumps(sc)); s['solids'].append(box(p[0], np.hypot(*e), .8*w, np.arctan2(e[1], e[0]), body=-1))
        P, k = points(s)
        try: u = ref.rest(s, .5, pts=P); o = ref.rest(sc, .5, pts=P); say(scene=sc['name'], pair='filled/open', slot=w, thick=np.hypot(*e), **cmp(sc, u, o, k))
        except Exception: say(scene=sc['name'], who='filled', error=traceback.format_exc()[-300:])
