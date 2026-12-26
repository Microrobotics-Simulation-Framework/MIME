"""python score.py CASE H N ARM: a scorer's path (fresh.py, one unit of time, N steps, from the resting flow; density 100) with this seat's rows"""
import sys, os, json, time, numpy as np, vel, fresh, iface
from iface import placed, solid_at, rigid
from one import arm
c, h, N, n = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; arm(n); sc = fresh.trip(c); dt = 1/N; F = []; os.makedirs('out', exist_ok=True); t0 = time.time(); res = []
def carry(S, Z, U, P):
    Sd = placed(sc, P)
    def f(X):
        V = np.empty((len(X), 2)); i = solid_at(Sd, X) >= 0; V[i] = rigid(X[i], Sd[0]['ref'], U)
        if (~i).any(): V[~i] = S.at(X[~i], Z)[0]
        return V
    return f
U = iface.rate(sc, 0.)[0]; P = iface.pose(sc, 0.); P = np.array(P).reshape(1, 3); S = vel.Space(sc, P, fresh.OFF, h, 0.); Z, p, f = S.solve(U[:, None]); old = carry(S, Z, U, P)
for k in range(1, N+1):
    P = np.array(iface.pose(sc, k*dt)).reshape(1, 3); S = vel.Space(sc, P, fresh.OFF, h, sc['rho']/dt, old); Z, p, f = S.solve(U[:, None], [0]); r = (S.K@Z+S.B.T@p-f)[S.nq:S.nq+3, 0]; F.append(r.tolist()); old = carry(S, Z, U, P); res.append(S.res)
    if k % 8 == 0: print(k, ' '.join('%.1f' % v for v in r), 'res %.0e' % S.res, '%.0f s' % (time.time()-t0), flush=True); json.dump(dict(case=c, h=h, N=N, arm=n, F=F, res=res), open('out/score_%s_%g_%d_%s.json' % (c, h, N, n.replace('/', 'd')), 'w'))
