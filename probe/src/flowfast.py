"""the same flow as flow.py, read fast: four-sided cells by one 3 x 3 product, wedges by Newton; cells sorted into boxes. Same speeds as flow.py (checked on the file's own test places)"""
import os, sys, numpy as np, numba as nb
from flow import Flow
@nb.njit(cache=False, parallel=True)
def run(P, G, O, IV, PR, C, E1, E2, ne, st, li, lo, h, nn, half, c, v, out, bad):
    for i in nb.prange(len(P)):
        x, y, z = P[i]; m = y < 0; y = abs(y)
        if abs(x - c[0]) < half and abs(y - c[1]) < half and abs(z - c[2]) < half:
            for d in range(3): out[i, d] = v[d]
            continue
        a = min(max(int((x - lo[0])/h), 0), nn[0] - 1); b = min(max(int((y - lo[1])/h), 0), nn[1] - 1); e = min(max(int((z - lo[2])/h), 0), nn[2] - 1); q = (a*nn[1] + b)*nn[2] + e; best = 1e9; be = -1; r0 = r1 = r2 = 0.
        for j in range(st[q], st[q + 1]):
            k = li[j]; dx, dy, dz = x - O[k, 0], y - O[k, 1], z - O[k, 2]; A = IV[k]; u = A[0, 0]*dx + A[0, 1]*dy + A[0, 2]*dz; s = A[1, 0]*dx + A[1, 1]*dy + A[1, 2]*dz; t = A[2, 0]*dx + A[2, 1]*dy + A[2, 2]*dz
            if PR[k]:          # a wedge that narrows: a few turns of Newton from the straight guess
                H = G[k]
                for _ in range(8):
                    f0 = H[0, 0] + u*H[1, 0] + s*H[2, 0] + t*H[3, 0] + u*t*H[4, 0] + s*t*H[5, 0] - x; f1 = H[0, 1] + u*H[1, 1] + s*H[2, 1] + t*H[3, 1] + u*t*H[4, 1] + s*t*H[5, 1] - y; f2 = H[0, 2] + u*H[1, 2] + s*H[2, 2] + t*H[3, 2] + u*t*H[4, 2] + s*t*H[5, 2] - z
                    a0, a1, a2 = H[1, 0] + t*H[4, 0], H[1, 1] + t*H[4, 1], H[1, 2] + t*H[4, 2]; b0, b1, b2 = H[2, 0] + t*H[5, 0], H[2, 1] + t*H[5, 1], H[2, 2] + t*H[5, 2]; c0, c1, c2 = H[3, 0] + u*H[4, 0] + s*H[5, 0], H[3, 1] + u*H[4, 1] + s*H[5, 1], H[3, 2] + u*H[4, 2] + s*H[5, 2]
                    n0, n1, n2 = b1*c2 - b2*c1, b2*c0 - b0*c2, b0*c1 - b1*c0; D = a0*n0 + a1*n1 + a2*n2
                    if abs(D) < 1e-14: u = 9.; break
                    du = (f0*n0 + f1*n1 + f2*n2)/D
                    m0, m1, m2 = c1*a2 - c2*a1, c2*a0 - c0*a2, c0*a1 - c1*a0; ds = (f0*m0 + f1*m1 + f2*m2)/D; l0, l1, l2 = a1*b2 - a2*b1, a2*b0 - a0*b2, a0*b1 - a1*b0; dt = (f0*l0 + f1*l1 + f2*l2)/D
                    u = min(max(u - du, -5.), 5.); s = min(max(s - ds, -5.), 5.); t = min(max(t - dt, -5.), 5.)
                    if abs(du) + abs(ds) + abs(dt) < 1e-13: break
            w = max(-u, -s, -t, u + s - 1, t - 1) if PR[k] else max(-u, -s, -t, u + s + t - 1)
            if w < best:
                best = w; be = k; r0, r1, r2 = u, s, t
                if w <= 0: break
        bad[i] = best
        if be < 0: continue
        r0 = min(max(r0, 0.), 1.); r1 = min(max(r1, 0.), 1.); r2 = min(max(r2, 0.), 1.); p = PR[be]; g = E1[p]; q0 = q1 = q2 = 0.
        for l in range(ne[p]):
            f = 1.
            for _ in range(g[l, 0]): f *= r0
            for _ in range(g[l, 1]): f *= r1
            for _ in range(g[l, 2]): f *= r2
            q0 += f*C[be, l, 0]; q1 += f*C[be, l, 1]; q2 += f*C[be, l, 2]
        out[i, 0] = q0; out[i, 1] = -q1 if m else q1; out[i, 2] = q2
class Fast:
    def __init__(s, fn, h=.08):
        f = Flow(fn); s.c, s.v, k = f.c, f.v, f.k; s.G, s.O, s.IV, s.PR, CC, LO, HI = [], [], [], [], [], [], []; s.ne = np.zeros(2, np.int64); s.E1 = np.zeros((2, 200, 3), np.int64)
        for kind, G, C, lo, hi, _ in f.parts:
            p = int(kind == 'prism'); ex = [(i, j, l) for i in range(k + 1) for j in range(k + 1 - i) for l in range((k + 1) if p else (k + 1 - i - j))]; s.ne[p] = len(ex); s.E1[p, :len(ex)] = ex
            g6 = np.zeros((len(G), 6, 3)); g6[:, :G.shape[1]] = G; s.G.append(g6); s.O.append(G[:, 0]); s.IV.append(np.linalg.inv(np.stack([G[:, 1], G[:, 2], G[:, 3]], -1))); s.PR.append(np.full(len(G), p)); c = np.zeros((len(G), 200, 3)); c[:, :len(ex)] = C; CC.append(c); LO.append(lo); HI.append(hi)
        s.G, s.O, s.IV, s.PR, s.C, LO, HI = (np.concatenate(a) for a in (s.G, s.O, s.IV, s.PR, CC, LO, HI)); s.lo = LO.min(0); s.h = h; s.nn = np.ceil((HI.max(0) - s.lo)/h - 1e-9).astype(np.int64); a = np.clip(((LO - 1e-6 - s.lo)/h).astype(int), 0, s.nn - 1); b = np.clip(((HI + 1e-6 - s.lo)/h).astype(int), 0, s.nn - 1); bx = []; cl = []
        for e in range(len(a)):
            i, j, l = (np.arange(a[e, d], b[e, d] + 1) for d in range(3)); q = ((i[:, None, None]*s.nn[1] + j[None, :, None])*s.nn[2] + l[None, None]).ravel(); bx.append(q); cl.append(np.full(len(q), e))
        bx, cl = np.concatenate(bx), np.concatenate(cl); o = np.argsort(bx, kind='stable'); s.li = cl[o]; s.st = np.zeros(s.nn.prod() + 1, np.int64); np.add.at(s.st, bx + 1, 1); s.st = np.cumsum(s.st)
    def __call__(s, X):
        out = np.zeros_like(X); bad = np.full(len(X), -1.); run(np.ascontiguousarray(X, float), s.G, s.O, s.IV, s.PR, s.C, s.E1, s.E1, s.ne, s.st, s.li, s.lo, s.h, s.nn, 1 - 1e-12, s.c, s.v, out, bad); s.lost = int((bad > 1e-6).sum()); return out
if __name__ == '__main__':
    import time; f = Fast(sys.argv[1]); d = np.load(sys.argv[1]); x = np.concatenate([d[a + '_chkx'] for a in ('tet', 'prism')]); u = np.concatenate([d[a + '_chku'] for a in ('tet', 'prism')]); print('largest miss at', len(x), 'test places', abs(f(x) - u).max(), 'lost', f.lost, '; shifted .01:', abs(f(x + [.01, 0, 0]) - u).max())
    q = np.random.default_rng(1).uniform([-3, -3, 0], [3, 3, 5], (400000, 3)); t = time.time(); f(q); print('random: lost', f.lost, 'sec', time.time() - t)
