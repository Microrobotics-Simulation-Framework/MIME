"""own scenes: a body with a closed hole and a second body close to the hole's wall. python holes.py MODULE H,H : writes out/"""
import sys, os, json, importlib, numpy as np
from iface import *
def scenes():
    o = []
    for g in (.1, .02, .005):
        for a in (0., .35):
            for w in ('box', 'disc'):
                f = frame((4.4, 2.9), 3., 2.6, 1.8, 1.4, a, 0); y = -.7+g+(.25 if w == 'box' else .3); c = move([[.1, y]], (0, 0), (0, 0, a))[0]+[4.4, 2.9]; q = box(tuple(c), .9, .5, a, 1) if w == 'box' else disc(tuple(c), .3, 1)
                s = scene('hol_%s_%g_%g' % (w, g, a), 'many', wall(rect(0, 0, 9, 6)), [f, q]); b, G = check(s); assert not b, b; s['off'] = [.21, .37]; s['off2'] = [.6, .1]; o.append(s)
    return o
if __name__ == '__main__':
    M = importlib.import_module(sys.argv[1]); os.makedirs('out', exist_ok=True); R = []
    for s in scenes():
        for h in map(float, sys.argv[2].split(',')):
            X, c = points(s)
            try: a = M.rest(s, h=h, off=tuple(x*h for x in s['off']), pts=X); r = dict(R=np.asarray(a['R']).tolist(), u=[[[float('%.6g' % z) for z in p] for p in q[::3]] for q in np.asarray(a['u'])], hmin=a.get('hmin'), warn=bool(a.get('warn')), cells=a.get('cells'))
            except Exception as e: r = dict(error=repr(e)[:300])
            if sys.argv[1] == 'codep' and 'R' in r:
                import present; S = present.space(s, pose(s, 0.), h, [x*h for x in s['off']]); f = s['solids'][0]['rim'][1]; m = inpoly(f, S.X); l = np.unique(S.a[m]); r.update(area=float(S.W[m].sum()), true=1.8*1.4-(.45 if s['solids'][1]['rim'] else np.pi*.09), hole_hmin=float(S.tree.H[l].min()), hole_cells=len(l), regions=int(len(np.unique(S.reg[S.has]))))
            R.append(dict(scene=s['name'], h=h, **r)); print(s['name'], h, r.get('error') or np.diag(r['R']).round(3).tolist(), {k: r.get(k) for k in ('area', 'true', 'hole_hmin', 'hole_cells', 'regions', 'warn')}, flush=True)
    json.dump(R, open('out/hol_%s.json' % sys.argv[1], 'w'))
