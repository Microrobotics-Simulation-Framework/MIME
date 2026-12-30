"""truth9.py: fitted reference at rest and for one step. python truth9.py TEST POINT [q=0,.25,...] [dt=.05] [old=1] [f=1] -> out/TEST-POINT[-old][-dt].npz: q, X (resistance, or holding force if old), X0 (the same on 1.45 times wider triangles)
python truth9.py tilt DENSITY: the old flow for the box turned .3 (round 8's own march)."""
import sys, os, json, time, resource, numpy as np
import scene9, fem8
from fem8 import Fem, mesh
CORNER = .004
def tris(S, f): return mesh([b.outline for b in S.bodies], S.room, 3. if f == 1 else 2., 1. if f == 1 else f/1.45*1.4, S.rho0**-.5 if S.rho0 else None, corner=CORNER)
def solve(S, f):
    for fem8.DEL in (1e-7, 1e-6, 1e-5):
        F = Fem(S, tris(S, f))
        if np.isfinite(F.P).all() and F.last < 1e-6: return F
    return Fem(S, tris(S, f), solver='lu')
def main(test, point, o):
    global CORNER; CORNER = float(o.get('corner', .004)); old = bool(int(o.get('old', 0))); dt = float(o.get('dt', .05)); Q = [float(v) for v in o['q'].split(',')] if 'q' in o else scene9.PLACES[test]; r = scene9.holding if old else scene9.resistance; X, X0, nt = [], [], []; os.makedirs('out', exist_ok=True); n = 'out/%s-%s%s%s' % (test, point, '-old' if old else '', '' if dt == .05 else '-%g' % dt)
    for q in Q:
        t = time.time(); S = scene9.one(test, q, point, dt, old); A = [solve(S, f) for f in (1.45, 1.)]; X0.append(r(S, A[0].P)); X.append(r(S, A[1].P)); nt.append([a.nt for a in A]); d = np.diag(X[-1]) if not old else X[-1]; e = X0[-1]-X[-1]; e = 100*np.diag(e)/d if not old else 100*np.linalg.norm(e[:2])/np.linalg.norm(d[:2]); print(json.dumps(dict(scene=S.name, old=old, tri=nt[-1], X=[float('%.7g' % v) for v in d], own_pct=np.round(e, 4).tolist(), last=float('%.1g' % A[1].last), sec=round(time.time()-t), gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, 1))), flush=True); np.savez(n, q=np.array(Q[:len(X)]), X=np.array(X), X0=np.array(X0), tri=np.array(nt))
if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'tilt':
        import gen8, ref8; d = float(a[1]); s = gen8.make('dense', None, 'tilt-%g' % d, shape='box', A=2., H=1.6, density=d, way=.3, c=np.array(gen8.C0), th=.3); gen8.save(s); ref8.march(os.path.join('scenes', s['name']+'.json')); os.makedirs('out', exist_ok=True); os.replace('scenes/old/tilt-%g.npz' % d, 'out/tilt-%g.npz' % d)
    else: main(a[0], a[1], dict(v.split('=', 1) for v in a[2:]))
