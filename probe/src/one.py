"""one.py WHO SCENE.json POINT cell=1 ...: one step (or none, REST) of a scene with bodies held or moved at unit speed; forces on the moving body. WHO: ref | 1c | 1b | 1 | str | fault (1c with one planted error)"""
import sys, json, time, math, resource, os, numpy as np
from concurrent.futures import ProcessPoolExecutor
import scene8, scene9
def read(S, P):
    if S.d.get('hold'): h = scene9.holding(S, P); return dict(hold=h[:2].tolist())
    X = scene9.resistance(S, P); d = S.d; i = 3*d['mover']; o = {k: X[i:i+2, i:i+2]@np.array(v) for k, v in d['dirs'].items()}; o['turn'] = X[i+2:i+3, i+2]; return {k: v.tolist() for k, v in o.items()}
class Moved:
    def __init__(s, F, h, tau=0): s.F, s.h, s.tau = F, np.array(h), tau
    def __call__(s, x):                            # tau > 0: carried along its own way for one step (three passes)
        y = np.atleast_2d(x)-s.h; u = s.F(y)
        for _ in range(3 if s.tau else 0): u = s.F(y-s.tau*u)
        return u
def load(f, point, dt=.05):
    S = load_(f, point, dt); d = S.d
    if d.get('hold'): S.old = Moved(scene8.Field('%s/%s-%s-start.npz' % (os.environ.get('FLOW', 'st'), d['flow'], point)), d['shift'], d.get('carry', 0))
    return S
def load_(f, point, dt=.05): d = json.load(open(f)); d['name'] = os.path.basename(f)[:-5]; d['rho'] = scene9.POINT[point]/dt; return scene8.Scene(d)
def solve(who, S, cell, **k):
    if who == 'ref':
        import truth9; f = k.get('f', 1.); truth9.CORNER = k.get('corner', .001); F = truth9.solve(S, f); return F.P, dict(tri=F.nt, last=float(F.last))
    if who == 'str':
        import form as F; f = F.Form([dict(poly=b.outline, mu=None, rho=b.rho, th=b.pose.th, K=None) for b in S.bodies], S.room, S.rho0, h=cell, hb=1., lift=1e-13).solve(len(S.names), S.force, S.laws); return f.P, dict(n=f.n, pts=f.npt, res=float(f.res), warn=[])
    M = __import__({'1c': 'form1c', '1b': 'form1b', '1': 'latform'}[who]); r = M.solve(S, cell, **k); f = r['form'] if 'form' in r else None; return r['P'], dict(n=r['n'], pts=r['pts'], steps=r['steps'], res=getattr(f, 'res', None), warn=[str(w) for w in r['warn']])
def job(a):
    who, f, point, cell, k = a; t = time.time(); S = load(f, point)
    try: P, c = solve(who, S, cell, **k); r = read(S, P)
    except Exception as e: import traceback; traceback.print_exc(); r, c = None, dict(failed=repr(e)[:300])
    d = dict(who=who, scene=S.name, point=point, cell=cell, k=k, F=r, **c, sec=round(time.time()-t), gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, 2)); print(json.dumps(d), flush=True); return d
if __name__ == '__main__':
    J = []; n = int(os.environ.get('JOBS', 1))
    for a in sys.argv[1:]:                         # WHO:SCENE:POINT:CELL[:key=value]
        w, s, p, c, *k = a.split(':')
        for q in p.split('/'):
            for h in c.split('/'): J.append((w, 'sc/%s.json' % s, q, float(h), {x.split('=')[0]: float(x.split('=')[1]) for x in k}))
    if n == 1: [job(j) for j in J]
    else:
        with ProcessPoolExecutor(n, max_tasks_per_child=1) as p: list(p.map(job, J))
