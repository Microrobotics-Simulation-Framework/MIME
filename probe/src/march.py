"""python march.py BODY(box|disc|turn) PROG(ramp|const) H ARM [steps a off]: body carried from rest; a = density/step = 1600, step 1/16; ramp: speed up over 16 steps, then held. Force of each step"""
import sys, os, json, time, numpy as np, vel
from iface import scene, wall, rect, box, disc, placed, solid_at, rigid
from one import arm
import cases
body, prog, h, n = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]; N = int(sys.argv[5]) if len(sys.argv) > 5 else 32; a = float(sys.argv[6]) if len(sys.argv) > 6 else 1600.; off = cases.OFF if len(sys.argv) > 7 and sys.argv[7] == 'off' else cases.O
arm(n); dt = 1/16; U0 = np.array([1., .5, 0.]); c = (2.63+1, 3.12+.5); b = dict(box=box(c, 2, 1), disc=disc(c, .8), turn=box(c, 2, 1, .3), plate=box(c, 2.2, .05))[body]; sc = scene('m', 'm', cases.R8, [b]); P = np.zeros((1, 3)); old = None; F = []; os.makedirs('out', exist_ok=True); E = []; t0 = time.time(); H = []
def carry(S, Z, U, P):
    Sd = placed(sc, P)
    def f(X):
        V = np.empty((len(X), 2)); i = solid_at(Sd, X) >= 0; V[i] = rigid(X[i], Sd[0]['ref'], U)
        if (~i).any(): V[~i] = S.at(X[~i], Z)[0]
        return V
    return f
for k in range(1, N+1):
    U = U0*(min(k/16, 1) if prog == 'ramp' else 1.); P = P+U*dt; S = vel.Space(sc, P, off, h, a, old); Z, p, f = S.solve(U[:, None], [0] if old else []); r = (S.K@Z+S.B.T@p-f)[S.nq:S.nq+3, 0]; F.append(r.tolist()); E.append(float(.5*Z[:, 0]@(S.K@Z)[:, 0]-Z[:, 0]@f[:, 0]+.5*S.c0)); old = carry(S, Z, U, P); H.append(S.res)
    print(k, ' '.join('%.1f' % v for v in r), 'res %.0e' % S.res, '%.0f s' % (time.time()-t0), flush=True)
    json.dump(dict(body=body, prog=prog, h=h, arm=n, a=a, off=off.tolist(), F=F, E=E, res=H), open('out/march_%s_%s_%g_%s_%s.json' % (body, prog, h, n.replace('/', 'd'), 'off' if off[0] else 'on'), 'w'))
