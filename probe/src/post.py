"""post.py SCENE p [bad]: solve the collocation integral as before, then test its density: velocity it makes at new random wall points, by an own adaptive rule, against the rigid motion"""
import sys, os, json, math, time, numpy as np, com
from bi import *
@jit
def basis(x, u, o):
    for j in range(len(x)):
        v = 1.
        for i in range(len(x)):
            if i != j: v *= (u - x[i]) / (x[j] - x[i])
        o[j] = v
@jit
def vel(xt, kd, P, MA, MB, x, gg, qx, qw, V):
    """sum over patches of the integral of the point-force field times the density gg[k, s, t, 3, c]"""
    p, q, nc = len(x), len(qx), gg.shape[4]; X, Y, D = np.empty(3), np.empty(3), np.empty((2, 3)); st = np.empty((400, 4)); a, b = np.empty((q, p)), np.empty((q, p)); f = np.empty((3, nc)); V[:] = 0; H = np.empty((p, 3, nc))
    for k in range(len(kd)):
        st[0] = (0., 0., 1., 1.); n = 1
        while n:
            n -= 1; u, v, A, B = st[n]; geo(kd[k], P[k], MA[k], MB[k], u, v, X, D); rad = 0.; la = 0.; lb = 0.; d = 0.
            for i in range(3): d += (X[i] - xt[i])**2
            for w in range(8):
                su, sv = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))[w]; geo(kd[k], P[k], MA[k], MB[k], u + su * A, v + sv * B, Y, D); r = 0.
                for i in range(3): r += (Y[i] - X[i])**2
                rad = max(rad, r)
                if sv == 0: la = max(la, r)
                if su == 0: lb = max(lb, r)
            if d < 2.89 * rad and rad > 1e-20 and n < 396:
                if la >= lb: st[n] = (u - A / 2, v, A / 2, B); st[n + 1] = (u + A / 2, v, A / 2, B)
                else: st[n] = (u, v - B / 2, A, B / 2); st[n + 1] = (u, v + B / 2, A, B / 2)
                n += 2; continue
            if rad <= 1e-20 and d < 2.89 * rad: continue
            for i in range(q): basis(x, u + A * qx[i], a[i]); basis(x, v + B * qx[i], b[i])
            for i in range(q):
                H[:] = 0
                for s in range(p):
                    for t in range(p):
                        for c in range(3):
                            for e in range(nc): H[t, c, e] += a[i, s] * gg[k, s, t, c, e]
                for j in range(q):
                    f[:] = 0
                    for t in range(p):
                        for c in range(3):
                            for e in range(nc): f[c, e] += b[j, t] * H[t, c, e]
                    geo(kd[k], P[k], MA[k], MB[k], u + A * qx[i], v + B * qx[j], X, D); d0, d1, d2 = xt[0] - X[0], xt[1] - X[1], xt[2] - X[2]; r = math.sqrt(d0 * d0 + d1 * d1 + d2 * d2); w = A * B * qw[i] * qw[j]
                    for e in range(nc): z = (d0 * f[0, e] + d1 * f[1, e] + d2 * f[2, e]) / r**3; V[0, e] += w * (f[0, e] / r + d0 * z); V[1, e] += w * (f[1, e] / r + d1 * z); V[2, e] += w * (f[2, e] / r + d2 * z)
def main():
    nm, p = sys.argv[1], int(sys.argv[2]); bad = 'bad' in sys.argv; S = json.load(open('scenes.json'))[nm]; C = com.Case(nm, {}); S_ = S['bodies']; bod = [(np.array(b['centre']), b['length']) for b in S_]
    for cg in ((6,) if bad else (1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 10, 12)):
        W = [ball(i, b['c'], b['axes'], np.array(b['R']), 1) if b['kind'] == 'ellipsoid' else box(i, b['c'], b['half'], np.array(b['R']), 1 if bad else 2, 1 if bad else 4) for i, b in enumerate(S_)] + [ball(-1, S['cavity']['c'], S['cavity']['r'], np.eye(3), n=1)]; W = near(W, cg); N = 3 * p * p * sum(len(w.kd) for w in W)
        if N <= (30000 if len(sys.argv) < 4 or bad else int(sys.argv[3])): break
    B = BI(W, bod, p); cat = lambda n: np.array([v for w in W for v in getattr(w, n)]); kd, P, MA, MB = cat('kd'), cat('P'), cat('ma'), cat('mb'); m = len(kd); x = np.polynomial.legendre.leggauss(p)[0]; qx, qw = np.polynomial.legendre.leggauss(p + 4); who = np.array([w.body for w in W for _ in w.kd]); mv = C.c['moving']; c, l = bod[mv]
    g = B.g @ C.M; gg = np.ascontiguousarray(g.reshape(m, p, p, 3, -1)); nc = gg.shape[4]; r = np.random.default_rng(77); M = 16; V = np.empty((3, nc)); X, D = np.empty(3), np.empty((2, 3)); cor = np.zeros(nc); ab = np.zeros(nc); var = np.zeros(nc); em = {'moving': 0., 'other': 0.}; a, b = np.empty(p), np.empty(p); t0 = time.time(); Ld = C.M[6 * mv:6 * mv + 6]
    for k in range(m):
        z = []
        for i in range(M):
            u, v = -1 + .5 * (i % 4 + r.random()), -1 + .5 * (i // 4 + r.random()); geo(kd[k], P[k], MA[k], MB[k], u, v, X, D); vel(X.copy(), kd, P, MA, MB, x, gg, qx, qw, V); U = np.zeros((3, nc))
            if who[k] == mv: U = Ld[:3] + np.cross(Ld[3:].T, (X - c) / l).T
            e = U - V / (8 * math.pi); basis(x, u, a); basis(x, v, b); f = np.einsum('s,t,stce->ce', a, b, gg[k]); z.append((e * f).sum(0)); ab += np.linalg.norm(e, axis=0) * np.linalg.norm(f, axis=0); w = 'moving' if who[k] == mv else 'other'; em[w] = max(em[w], abs(e).max())
        z = np.array(z); cor += z.sum(0); var += M * z.var(0, ddof=1)
    F = np.diag(C.M.T @ (.5 * (B.R + B.R.T)) @ C.M); os.makedirs('out', exist_ok=True); json.dump(dict(case=nm, p=p, bad=bad, n=N, F=F.tolist(), corr=cor.tolist(), sd=np.sqrt(var).tolist(), bound=ab.tolist(), worst=em), open('out/post_%s_%d%s.json' % (nm, p, 'bad' if bad else ''), 'w'))
    print('POST', nm, p, 'bad' if bad else '', N, 'F', np.round(F, 4).tolist(), 'correction %', np.round(100 * cor / F, 4).tolist(), '+-', np.round(100 * np.sqrt(var) / F, 4).tolist(), 'bound %', np.round(100 * ab / F, 4).tolist(), 'worst velocity', em, 'test %.0f s' % (time.time() - t0), flush=True)
if __name__ == '__main__': main()
