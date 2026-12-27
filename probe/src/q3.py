"""Slow flow in space = curl of (rigid lifts + chi x quadratic splines, three parts a point + film number phi x slope of H, phi on a lattice fixed to the body). Direct solve.
Scenes: 'ball' in a concentric round room (exact values), level box over the floor of a cubic room. python q3.py OUT scene=.. n=.. fac=cut|room|long phi=0|1 ..."""
import sys, json, time, itertools, resource, numpy as np, numba as nb, scipy.linalg as sl
import geo2 as geo
from geo2 import mul, fun, bsp, rowsof, lift, film
nj = nb.njit
@nj
def shares(d1, d2, D, fac):
    """jets of the distance to the room (sum of its inverse parts already taken) and to the body -> factor of the splines, H of the body"""
    W = []; den = np.zeros(10); den[0] = 0. if fac == 1 else 1 / D
    a = np.zeros(10); b = np.zeros(10)
    for i in range(len(d1)):
        t = d1[i, 0]
        if t < D: a += fun(d1[i], (1 - t / D)**2 / t, -1 / t**2 + 1 / D**2, 2 / t**3)
    t = d2[0]
    if t < D: b += fun(d2, (1 - t / D)**2 / t, -1 / t**2 + 1 / D**2, 2 / t**3)
    den += a + b; v = 1 / den[0]; inv = fun(den, v, -v**2, 2 * v**3); chi = np.zeros(10); chi[0] = 1.; h = lambda s: fun(s, s[0]**2 * (3 - 2 * s[0]), 6 * s[0] * (1 - s[0]), 6 - 12 * s[0])
    H1 = h(mul(a, inv)); H2 = h(mul(b, inv))
    if fac == 1: return mul(inv, inv), H2
    return (chi - H1 - H2) * (D if D > 60 else 1.), H2
@nj
def dists(x, sc, g):
    """g: ball: a, R; box: lo(3), hi(3), side"""
    if sc == 0:
        r = np.sqrt(x @ x); d = np.zeros(10); d[0] = r - g[0]; e = np.zeros((1, 10)); n = x / r; d[1:4] = n
        for q in range(6): i, j = geo.PA[q], geo.PB[q]; d[4 + q] = ((1. if i == j else 0.) - n[i] * n[j]) / r
        e[0] = -d; e[0, 0] = g[1] - r; return e, d
    e = np.zeros((6, 10))
    for k in range(3): e[2 * k, 0] = x[k]; e[2 * k, 1 + k] = 1; e[2 * k + 1, 0] = g[6] - x[k]; e[2 * k + 1, 1 + k] = -1
    v = np.zeros(3); s = 0.; d = np.zeros(10)
    for k in range(3):
        if x[k] < g[k]: v[k] = x[k] - g[k]
        elif x[k] > g[3 + k]: v[k] = x[k] - g[3 + k]
        s += v[k]**2
    r = np.sqrt(s); d[0] = r; d[1:4] = v / r
    for q in range(6): i, j = geo.PA[q], geo.PB[q]; d[4 + q] = ((1. if i == j and v[i] != 0 else 0.) - v[i] * v[j] / s) / r
    return e, d
@nj
def tensor(A, B, C, i, j, k, h):
    f = np.empty(10); f[0] = A[0, i] * B[0, j] * C[0, k]; f[1] = A[1, i] * B[0, j] * C[0, k] / h; f[2] = A[0, i] * B[1, j] * C[0, k] / h; f[3] = A[0, i] * B[0, j] * C[1, k] / h
    f[4] = A[2, i] * B[0, j] * C[0, k]; f[5] = A[0, i] * B[2, j] * C[0, k]; f[6] = A[0, i] * B[0, j] * C[2, k]; f[7] = A[1, i] * B[1, j] * C[0, k]; f[8] = A[1, i] * B[0, j] * C[1, k]; f[9] = A[0, i] * B[1, j] * C[1, k]; f[4:] /= h * h; return f
@nj
def cell(X, w, h, off, sc, g, cen, D, fac, ph0, phn, hp, mass):
    """curl rows of one cell's functions: 6 lifts, all film functions, 81 splines"""
    nf = phn[0] * phn[1] * phn[2]; M = len(X); m3 = 6 if mass > 0 else 3; Z = np.zeros((6 + nf + 81, m3 * M)); r = np.empty(3); u = np.empty(3); sm = np.sqrt(mass)
    for m in range(M):
        x = X[m]; sw = np.sqrt(w[m]); e, d = dists(x, sc, g); c, H = shares(e, d, D, fac)
        for j in range(6):
            uu, rr = lift(H, x - cen, j)
            for i in range(3):
                Z[j, m3 * m + i] = rr[i] * sw
                if mass > 0: Z[j, m3 * m + 3 + i] = uu[i] * sw * sm
        if nf:
            t = (x - ph0) / hp; I = np.floor(t).astype(np.int64); A = [bsp(t[q] - I[q], 3) for q in range(3)]
            for i in range(4):
                for j in range(4):
                    for k in range(4):
                        a, b, c_ = I[0] + i, I[1] + j, I[2] + k                                        # function a starts at ph0 + (a - 3) hp
                        if 0 <= a < phn[0] and 0 <= b < phn[1] and 0 <= c_ < phn[2]:
                            uu, rr = film(H, tensor(A[0], A[1], A[2], i, j, k, hp)); q = 6 + (a * phn[1] + b) * phn[2] + c_
                            for l in range(3):
                                Z[q, m3 * m + l] = rr[l] * sw
                                if mass > 0: Z[q, m3 * m + 3 + l] = uu[l] * sw * sm
        t = (x - off) / h; T = t - np.floor(t); A = [bsp(T[q], 2) for q in range(3)]
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    f = mul(c, tensor(A[0], A[1], A[2], i, j, k, h))
                    for q in range(3):
                        rowsof(f, q, r, u); p = 6 + nf + 3 * (9 * i + 3 * j + k) + q
                        for l in range(3):
                            Z[p, m3 * m + l] = r[l] * sw
                            if mass > 0: Z[p, m3 * m + 3 + l] = u[l] * sw * sm
    return Z
def graded(a, b, br, small, q=.3):
    """cuts between a and b at br (walls first), graded towards the walls"""
    walls, pl = br; P = sorted({p for p in walls if a <= p <= b} | {a, b}); o = set(P) | {p for p in pl if a < p < b}
    for l, r in zip(P[:-1], P[1:]):
        s = (r - l) / 2; o.add(l + s)
        while s > small: s *= q; o.add(l + s); o.add(r - s)
    o = np.array(sorted(o)); return o[np.r_[True, np.diff(o) > 1e-9]]
def points(sc, g, h, off, m, small):
    G, W = np.polynomial.legendre.leggauss(m); G = (G + 1) / 2; W = W / 2; mk = lambda c: ((c[:-1, None] + np.diff(c)[:, None] * G).ravel(), (np.diff(c)[:, None] * W).ravel())
    if sc == 'ball':                                                                                  # shells times a product rule on the sphere; the splines' second slopes jump at lattice planes: many points
        a, R = g[:2]; r, wr = mk(np.linspace(a, R, max(4, int(np.ceil(2 * (R - a) / h))) + 1)); nt = small; c, wc = np.polynomial.legendre.leggauss(nt); p = 2 * np.pi * (np.arange(2 * nt) + .5) / (2 * nt)
        r, c, p_ = [z.ravel() for z in np.meshgrid(r, c, p, indexing='ij')]; w = (np.repeat(wr, len(wc) * len(p)) * np.tile(np.repeat(wc, len(p)), len(wr)) * np.pi / nt) * r**2; s = np.sqrt(1 - c * c); return np.stack([r * s * np.cos(p_), r * s * np.sin(p_), r * c], 1), w
    L = g[6]; pl = [off[k] + h * np.arange(np.floor(-off[k] / h), np.ceil((L - off[k]) / h) + 1) for k in range(3)]; q = [mk(graded(0., L, ([g[k], g[3 + k]], pl[k]), small)) for k in range(3)]
    X = np.stack([z.ravel() for z in np.meshgrid(*[a[0] for a in q], indexing='ij')], 1); w = np.einsum('i,j,k->ijk', *[a[1] for a in q]).ravel(); k = np.any((X < g[:3]) | (X > g[3:6]), 1); return X[k], w[k]
def run(scene='ball', cx=0., n=8, L=8., o=(.137, .29, .41), fac='long', phi=1, m=4, small=0, reach=2., mass=0., gap=.1, R=3., body=None, hp=1.):
    t0 = time.time(); h = L / n if scene != 'ball' else 2 * R / n; off = np.array(o) * h
    if scene == 'ball': g = np.array([1., R]); sc = 0; cen = np.zeros(3); lo, hi = np.full(3, -1.), np.full(3, 1.); a0, a1 = -R, R; small = small or 40
    else:
        s = np.array(body or [2., 2., .5]); cx_ = cx or L / 2; c = np.array([cx_, cx_, gap + s[2] / 2]); lo, hi = c - s / 2, c + s / 2; g = np.r_[lo, hi, L]; sc = 1; cen = c; a0, a1 = 0., L; small = small or .5 * min(gap, h)
    X, w = points(scene, g, h, off, m, small); C = np.floor((X - off) / h).astype(int); l0 = C.min(0); C = C - l0; sh = C.max(0) + 3; key = (C[:, 0] * sh[1] + C[:, 1]) * sh[2] + C[:, 2]; od = np.argsort(key, kind='stable'); bd = np.r_[0, np.flatnonzero(np.diff(key[od])) + 1, len(od)]
    D = dict(cut=reach * h, room=1e9, long=1e3)[fac]; H = hp * h; k = np.ceil((hi - lo) / H - 1e-9).astype(int) + 2 if phi else np.zeros(3, int); ph0 = (lo + hi) / 2 - k * H / 2; phn = k + 3 if phi else np.zeros(3, int); nf = int(np.prod(phn)); N = 6 + nf + 3 * int(np.prod(sh)); K = np.zeros((N, N))
    e = np.array(list(itertools.product(range(3), repeat=3)))
    for u, v in zip(bd[:-1], bd[1:]):
        c = C[od[u]]; f = 6 + nf + 3 * (((c[0] + e[:, 0]) * sh[1] + c[1] + e[:, 1]) * sh[2] + c[2] + e[:, 2]); idx = np.r_[np.arange(6 + nf), (f[:, None] + np.arange(3)).ravel()]; B = 0
        for s in range(u, v, 2000):
            i = od[s:min(v, s + 2000)]; Z = cell(X[i], w[i], h, off, sc, g, cen, D, int(fac == 'room'), ph0, phn, H, mass); B = B + Z @ Z.T
        K[np.ix_(idx, idx)] += B
    d = np.diag(K); i = np.flatnonzero(d > 1e-22 * d[6 + nf:].max()); i = np.r_[np.arange(6), i[i >= 6]]; q = 1 / np.sqrt(d[i]); K = K[np.ix_(i, i)]; K *= q; K *= q[:, None]; b = K[6:, :6].copy(); A = K[6:, 6:]; K0 = K[:6, :6].copy(); r = {}
    for rid in (1e-10, 1e-12):
        S = np.array(A, order='F'); S[np.diag_indices_from(S)] += rid; f = sl.cho_factor(S, lower=True, overwrite_a=True, check_finite=False); y = sl.cho_solve(f, b, check_finite=False); del f, S; r[rid] = (K0 - b.T @ y - y.T @ b + y.T @ (A @ y)) / q[:6] / q[:6, None]
    V = 4 * np.pi / 3 if scene == 'ball' else float(np.prod(hi - lo)); fix = np.r_[0, 0, 0, 4 * V * np.ones(3)] if not mass else 0 * np.ones(6); o1, o2 = [np.diag(r[z]) + fix for z in (1e-12, 1e-10)]
    return dict(scene=scene, n=n, h=h, o=list(o), fac=fac, phi=phi, hp=hp, gap=gap if scene != 'ball' else R - 1, body=body, m=m, small=small, mass=mass, unknowns=len(i) - 6, nphi=nf, pts=len(w), vol=float(w.sum()), R=o1.tolist(), ridge=float(abs(o2 / o1 - 1).max()), sym=float(abs(r[1e-12] - r[1e-12].T).max()), gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2), t=round(time.time() - t0))
def exact(R):
    l = 1 / R; return 6 * np.pi * 4 * (1 - l**5) / (4 - 9 * l + 10 * l**3 - 9 * l**5 + 4 * l**6), 8 * np.pi / (1 - l**3)
if __name__ == '__main__':
    kw = {}
    for s in sys.argv[2:]:
        k, v = s.split('=', 1)
        try: kw[k] = json.loads(v)
        except Exception: kw[k] = v
    lists = [k for k in kw if k in ('n', 'fac', 'phi', 'gap', 'o') and isinstance(kw[k], (list, str)) and (k != 'o' or isinstance(kw[k][0], list))]; V = [kw[k].split(',') if isinstance(kw[k], str) else kw[k] for k in lists]
    for z in itertools.product(*V):
        r = run(**dict(kw, **dict(zip(lists, z))))
        if r['scene'] == 'ball' and not r['mass']: e = exact(kw.get('R', 3.)); r['err'] = [100 * (r['R'][0] / e[0] - 1), 100 * (r['R'][3] / e[1] - 1)]
        elif not r['mass']:
            ref = {('[2.0, 2.0, 0.5]', .1): [79.0974, 79.0974, 8807.8, 1138.11, 1138.11, 69.4493], ('[2.0, 2.0, 0.5]', .01): [462.544, 462.544, 6.9229e6, 771859, 771859, 332.086], ('[1.0, 1.0, 1.0]', .5): [22.1, 22.1]}.get((str([float(q) for q in (r['body'] or [2, 2, .5])]), r['gap']))
            if ref: r['err'] = [100 * (a / b - 1) for a, b in zip(r['R'], ref)]
        open(sys.argv[1], 'a').write(json.dumps(r) + '\n'); print(r['scene'], r['n'], r['fac'], 'phi', r['phi'], r['nphi'], 'gap', r['gap'], 'N', r['unknowns'], 'pts', r['pts'], 'R', np.round(r['R'], 4), 'err %', np.round(r.get('err', []), 2), 'ridge %.0e' % r['ridge'], r['gb'], 'GB', r['t'], 's', flush=True)
