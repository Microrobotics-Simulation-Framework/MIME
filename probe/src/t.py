"""t.py SCENE p ..: boundary integral, resistance and velocity at the asked points; the control: points inside the moving body"""
import sys, json, gc, numpy as np, com
from bi import *
@jit
def speeds(X, kd, P, MA, MB, Y, W, Xc, Rc, x, bw, qx, qw, crit, far, g, V):
    p, m = len(x), len(kd); out, st, wk = np.empty((p, p, 6)), np.empty((400, 4)), np.empty(1)
    for i in range(len(X)):
        xt = X[i]
        for k in range(m):
            out[:] = 0; d2 = (Xc[k, 0] - xt[0])**2 + (Xc[k, 1] - xt[1])**2 + (Xc[k, 2] - xt[2])**2
            if d2 > far * far * Rc[k]:
                for s in range(p):
                    for t in range(p): j = k * p * p + s * p + t; add(xt, Y[j], W[j], out[s, t])
            else: st[0, 0], st[0, 1], st[0, 2], st[0, 3] = -1, 1, -1, 1; boxes(kd[k], P[k], MA[k], MB[k], xt, st, 1, crit, x, bw, qx, qw, out, wk)
            for s in range(p):
                for t in range(p):
                    j = 3 * (k * p * p + s * p + t); o = out[s, t]
                    for c in range(g.shape[1]): a, b, d = g[j, c], g[j + 1, c], g[j + 2, c]; V[i, 0, c] += o[0] * a + o[3] * b + o[4] * d; V[i, 1, c] += o[3] * a + o[1] * b + o[5] * d; V[i, 2, c] += o[4] * a + o[5] * b + o[2] * d
nm = sys.argv[1]; S = json.load(open('scenes.json'))[nm]; C = com.Case(nm, {})
for q in sys.argv[2:]:
    p = int(q); S_ = S['bodies']; bod = [(np.array(b['centre']), b['length']) for b in S_]          # the finest patches that keep the matrix under 30,000
    for cg in (1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 10, 12):
        W = [ball(i, b['c'], b['axes'], np.array(b['R']), 1) if b['kind'] == 'ellipsoid' else box(i, b['c'], b['half'], np.array(b['R']), 2) for i, b in enumerate(S_)] + [ball(-1, S['cavity']['c'], S['cavity']['r'], np.eye(3), n=1)]; W = near(W, cg); N = 3 * p * p * sum(len(w.kd) for w in W)
        if N <= 30000: break
    print(nm, q, cg, [len(w.kd) for w in W], N, flush=True)
    if N > 31000: print('too large', flush=True); continue
    B = BI(W, bod, p); cat = lambda n: np.array([v for w in W for v in getattr(w, n)]); kd, P, MA, MB = cat('kd'), cat('P'), cat('ma'), cat('mb'); m = len(kd); Xc, Rc = np.empty((m, 3)), np.zeros(m); D, Y = np.empty((2, 3)), np.empty(3)
    for k in range(m):
        geo(kd[k], P[k], MA[k], MB[k], 0., 0., Y, D); Xc[k] = Y
        for u in (-1., 0., 1.):
            for w in (-1., 0., 1.): geo(kd[k], P[k], MA[k], MB[k], u, w, Y, D); Rc[k] = max(Rc[k], ((Y - Xc[k])**2).sum())
    x, w = np.polynomial.legendre.leggauss(p); qx, qw = np.polynomial.legendre.leggauss(p + 6); mv = C.c['moving']; c, l = bod[mv]; r = np.random.default_rng(0).standard_normal((8, 3)); r *= .3 * (min(S['bodies'][mv].get('axes', S['bodies'][mv].get('half')))) / np.linalg.norm(r, axis=1)[:, None]; Z = np.concatenate([C.X, c + r]); V = np.zeros((len(Z), 3, C.nt)); speeds(Z, kd, P, MA, MB, B.X, B.W, Xc, Rc, x, bary(x), qx, qw, 1.5, 7., np.ascontiguousarray(B.g), V); V /= 8 * math.pi
    E = np.zeros((8, 3, C.nt)); E[:, :, 6 * mv:6 * mv + 3] = np.eye(3)
    for t in range(3): E[:, :, 6 * mv + 3 + t] = np.cross(np.eye(3)[t], r / l)
    C.kw['tag'] = '_%d' % p; C.put('T', B.R, V[:-8], n=N, cg=cg, asym=B.asym, inside=float(abs(V[-8:] - E).max())); del B; gc.collect()
