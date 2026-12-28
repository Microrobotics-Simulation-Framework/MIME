"""python run.py rest OUT n rise copies | march OUT density(mid|dense) first_step steps n rise copies"""
import json, resource, sys, time
import numpy as np
from form import *
ROOM = ((0, 0, 0), (8, 6, 6)); HALF = (1., .8, .6); H = float(os.environ.get('CELL', 1.)); EXT = 3 if H == 1 else 2
def pose(t): return (2.4 + t, 3.07, 2.9)
mode, out = sys.argv[1:3]; res = dict(args=sys.argv[3:]); t0 = time.time()
def save(): res.update(sec=round(time.time() - t0, 1), gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6); json.dump(res, open(out, 'w'), indent=1); print({k: v for k, v in res.items() if k != 'steps'}, flush=True)
if mode == 'rest':
    n, rise, cp = int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]); sp = Space(ROOM, HALF, pose(0.), h=H, copies=cp, ext=EXT, L=lengths(H, 9.)); R, X, tot, r = rest(sp, n=n, rise=rise, log=True); res.update(R=R.tolist(), points=tot, unknowns=sp.N, residual=r); print(np.array2string(R, precision=4, suppress_small=True)); save()
elif mode == 'push':                                                # one step from still fluid, six motions, box at time t: density t n rise
    rho = dict(thin=.1, mid=10., dense=1000.)[sys.argv[3]]; t, n, rise = float(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6]); sp = Space(ROOM, HALF, pose(t), h=H, ext=EXT, L=lengths(H, (.05 / rho) ** .5)); G, C, R0, *_, tot = assemble(sp, 1., rho / .05, n=n, rise=rise, log=True); s = Solver(G, sp.kind[sp.on]); X = s(C); A = R0 - C.T @ X; res.update(R=A.tolist(), points=tot, unknowns=sp.N, residual=s.res); print(np.diag(A).round(3).tolist()); save()
else:
    rho = dict(thin=.1, mid=10., dense=1000.)[sys.argv[3]]; k0, m, n, rise, cp = int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), float(sys.argv[7]), int(sys.argv[8]); dt = .05; q = np.array([1., 0, 0, 0, 0, 0])
    sp = Space(ROOM, HALF, pose(k0 * dt), h=H, copies=cp, ext=EXT, L=lengths(H, 9.)); R, X, tot, r = rest(sp, n=n, rise=rise, log=True); res.update(R=R.tolist(), steps=[]); save(); old = (sp, X[:, 0], q)
    for k in range(k0 + 1, k0 + m + 1):
        new = Space(ROOM, HALF, pose(k * dt), h=H, copies=cp, ext=EXT, L=lengths(H, (dt / rho) ** .5)); F, Y, A, tot, r = step(new, old, q, rho, dt, n=n, rise=rise, log=True); old = (new, Y, q); res['steps'].append(dict(k=k, F=F.tolist(), A=A.tolist(), points=tot, unknowns=new.N, residual=r, t=round(time.time() - t0, 1))); print(k, F.round(4).tolist(), np.diag(A).round(3).tolist(), flush=True); save()
