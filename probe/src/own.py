"""own.py: slow flow (viscosity 1) round one rigid ellipsoid in a ball vessel of radius R. The velocity is that of smooth force densities on a confocal ellipsoid inside the body
and on a sphere outside the vessel (spherical harmonics in the parameter sphere), fitted by least squares on both walls and checked at other wall points.
python own.py OUT NAME[+NAME..] [nb nc]"""
import sys, json, math, os, time
import numpy as np
from scipy.special import sph_harm_y_all


def harm(n, s):
    """real spherical harmonics up to degree n at unit vectors s, (points, (n+1)^2)"""
    t, p = np.arccos(np.clip(s[:, 2], -1, 1)), np.arctan2(s[:, 1], s[:, 0]); Y = sph_harm_y_all(n, n, t, p); o = []
    for l in range(n + 1):
        o.append(Y[l, 0].real)
        for m in range(1, l + 1): o += [math.sqrt(2) * Y[l, m].real, math.sqrt(2) * Y[l, m].imag]
    return np.array(o).T


def grid(n):
    """product rule on the unit sphere, n by 2 n"""
    z, w = np.polynomial.legendre.leggauss(n); f = (np.arange(2 * n) + .5) * math.pi / n; r = np.sqrt(1 - z**2)
    return np.stack([np.outer(r, np.cos(f)), np.outer(r, np.sin(f)), np.outer(z, np.ones(2 * n))], -1).reshape(-1, 3), np.repeat(w, 2 * n) * math.pi / n


def field(X, Y, H):
    """velocity at X, (3 X, 3 columns of H) of the densities H (weights in) at Y"""
    k = H.shape[1]; out = np.empty((len(X), 3, k, 3)); m = max(1, 4000000 // len(Y))
    for a in range(0, len(X), m):
        d = X[a:a + m, None] - Y[None]; i = 1 / np.sqrt((d**2).sum(2)); i3 = i**3
        for p in range(3):
            for q in range(p, 3):
                v = (d[:, :, p] * d[:, :, q] * i3 + (i if p == q else 0)) @ H; out[a:a + m, p, :, q] = v
                if p != q: out[a:a + m, q, :, p] = v
    return out.reshape(3 * len(X), 3 * k) / (8 * math.pi)


def solve(c, nb=10, nc=24, seed=0):
    b = c['bodies'][0]; p = b['parts'][0]; A = np.array(p['axes'], float); Q = np.array(p['R'], float); C = np.array(p['c'], float); V = np.array(c['cavity']['c'], float); R = c['cavity']['r']; L = b['length']; cen = np.array(b['centre'], float)
    o = np.argsort(-A); A = A[o]; Q = Q[:, o]                       # shortest axis last
    e = A.min()**2; inn = np.sqrt(A**2 - (.8 if A[2] > .25 * A[0] else .99) * e)                    # confocal ellipsoid inside
    xi = math.atanh(min(A[2] / A[0], .999)) - math.atanh(min(inn[2] / inn[0], .999)) if A[2] < .98 * A[0] else math.log(A[0] / inn[0]); nq = int(min(300, nb + 20 / max(xi, .02)))
    S, w = grid(nq); Hb = harm(nb, S) * w[:, None]; Yb = C + (S * inn) @ Q.T
    So, wo = grid(nc + 50); ro = 1.45 * R; Hc = harm(nc, So) * wo[:, None]; Yc = V + ro * So
    Sb, vb = grid(2 * nb + 4); Sc, vc = grid(int(1.6 * nc) + 4); Xb = C + (Sb * A) @ Q.T; Xc = V + R * Sc

    def mat(X): return np.hstack([field(X, Yb, Hb), field(X, Yc, Hc)])

    def bc(X, on):
        U = np.zeros((len(X), 3, 6))
        if on:
            r = (X - cen) / L
            for j in range(3): U[:, j, j] = 1
            U[:, 1, 3], U[:, 2, 3] = -r[:, 2], r[:, 1]; U[:, 2, 4], U[:, 0, 4] = -r[:, 0], r[:, 2]; U[:, 0, 5], U[:, 1, 5] = -r[:, 1], r[:, 0]
        return U.reshape(-1, 6)
    W = np.sqrt(np.repeat(np.concatenate([vb, vc]), 3))[:, None]; M = np.vstack([mat(Xb), mat(Xc)]) * W; B = np.vstack([bc(Xb, 1), bc(Xc, 0)]) * W
    sc = np.linalg.norm(M, axis=0); M /= sc; U_, s_, Vt = np.linalg.svd(M, full_matrices=False); k = s_ > 1e-12 * s_[0]; x = (Vt[k].T @ ((U_[:, k].T @ B) / s_[k, None])) / sc[:, None]
    g = np.random.default_rng(seed); t = g.standard_normal((400, 3)); t /= np.linalg.norm(t, axis=1)[:, None]; near = (C - V) / np.linalg.norm(C - V) + .25 * t[:200]; near /= np.linalg.norm(near, axis=1)[:, None]
    Zb = C + (t * A) @ Q.T; Zc = V + R * np.vstack([t[200:], near]); rb = np.abs(mat(Zb) @ x - bc(Zb, 1)).max(0); rc = np.abs(mat(Zc) @ x).max(0)
    f = x[:3 * Hb.shape[1]].reshape(-1, 3, 6); m0 = Hb.sum(0); F = np.einsum('k,kij->ij', m0, f); y = Yb - cen; m1 = Hb.T @ y; T = np.einsum('ka,kbj->abj', m1, f) / L
    D = np.vstack([F, [T[1, 2] - T[2, 1], T[2, 0] - T[0, 2], T[0, 1] - T[1, 0]]])
    return D, dict(nb=nb, nc=nc, nq=nq, wall=float(max(rb.max(), rc.max())), body=float(rb.max()), vessel=float(rc.max()), asym=float(np.abs(D - D.T).max() / np.abs(D).max()), unknowns=int(k.sum()))


if __name__ == '__main__':
    os.makedirs(sys.argv[1], exist_ok=True); P = json.load(open('poses.json')); lv = [int(v) for v in sys.argv[3:]] or [6, 14, 9, 22, 11, 30]
    for nm in sys.argv[2].split('+'):
        r = []; t = time.time()
        for a in range(0, len(lv), 2):
            D, i = solve(P[nm], lv[a], lv[a + 1]); D = (D + D.T) / 2; r.append(dict(i, D=D.tolist())); s = np.sqrt(np.diag(D)); ch = float(np.abs((D - np.array(r[-2]['D'])) / np.outer(s, s)).max()) if a else None
            r[-1]['change'] = ch; print(nm, i, 'change', ch, 'diag', np.round(np.diag(D), 5).tolist(), '%.0f s' % (time.time() - t), flush=True)
        json.dump(r, open('%s/own_%s.json' % (sys.argv[1], nm), 'w'))
