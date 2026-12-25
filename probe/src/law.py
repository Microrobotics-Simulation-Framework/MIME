"""Closing-gap law between the edges of a triangle mesh and flat walls, a graded disc mesh, and the equilibrium of the mesh alone.
Energy W(g) = -p0 s ln(1 - exp(-g/s)) per REFERENCE length of edge; g: distance of a point of the straight edge to the wall's line, linear in the node places."""
import numpy as np, scipy.sparse as sp
from scipy.spatial import Delaunay
_t, _w = np.polynomial.legendre.leggauss(6); TQ, WQ = .5 * (_t + 1), .5 * _w
def pressure(z): return np.where(z < 700, 1 / np.expm1(np.minimum(z, 700.)), 0.)
def slope(z):                                             # -dp/dz
    z = np.minimum(z, 700.); return .25 / np.sinh(.5 * z) ** 2
def stored(z):                                            # two formulas, equal to rounding where they meet (z = ln 2)
    return np.where(z < .6931471805599453, -np.log(-np.expm1(-np.minimum(z, 1.))), -np.log1p(-np.exp(-np.maximum(z, .5))))
class Law:
    """edges (Nb, 2) node numbers; X: rest places; walls: list of (point, inward unit normal).  mode: 'law', 'off', or a planted fault 'cap'/'floor' with its size"""
    def __init__(l, X, edges, walls, p0, s, nq=6, mode='law', size=1e-10, at=.7):
        l.t, w = np.polynomial.legendre.leggauss(nq); l.t = .5 * (l.t + 1); w = .5 * w; l.e, l.walls, l.p0, l.s, l.mode, l.size, l.at = edges, walls, p0, s, mode, size, at; L = np.hypot(*(X[edges[:, 1]] - X[edges[:, 0]]).T); nb, n = len(edges), len(X); l.w = (L[:, None] * w).ravel()
        r = np.repeat(np.arange(nb * nq), 2); c = np.repeat(edges, nq, 0).ravel(); v = np.stack([np.tile(1 - l.t, nb), np.tile(l.t, nb)], 1).ravel(); l.N = sp.csr_matrix((v, (r, c)), (nb * nq, n))
        l.S = [sp.hstack([l.N * m[0], l.N * m[1]], format='csr') for _, m in walls]; l.c = [float(np.dot(p, m)) for p, m in walls]          # gap = S x - c, x = (all x, all y)
    def gaps(l, x): q = x.T.ravel(); return [S @ q - c for S, c in zip(l.S, l.c)]
    def _f(l, z):
        W, p, k = stored(z), pressure(z), slope(z)
        if l.mode == 'cap': p = np.where(z < l.at, p * (1 - l.size), p); W = np.where(z < l.at, W * (1 - l.size), W)
        if l.mode == 'floor': c = np.where(z < l.at, 1 - l.size, 1.); z = np.where(z < l.at, l.at + c * (z - l.at), z); W, p, k = stored(z), pressure(z), slope(z) * c
        return W, p, k
    def energy(l, x):
        if l.mode == 'off': return 0.
        r = 0.
        for g in l.gaps(x):
            if not g.min() > 0: return np.inf
            r += l.p0 * l.s * float(l.w @ l._f(g / l.s)[0])
        return r
    def deriv(l, x):
        """gradient to (all x, all y); rows R with Hessian R'R"""
        n = l.N.shape[1]; G = np.zeros(2 * n); R = []
        if l.mode == 'off': return G, None
        for S, g in zip(l.S, l.gaps(x)): _, p, k = l._f(g / l.s); G -= S.T @ (l.p0 * l.w * p); R.append(sp.diags(np.sqrt(l.p0 / l.s * l.w * k)) @ S)
        return G, sp.vstack(R).tocsr()
    def dual(l, x, p):
        """the same law with its pressure (in units of p0) as a second unknown, g = s ln(1 + 1/p): gradient at p's own correction, rows, and the map from a move of the nodes to the new p (positive: never under a tenth of the old)"""
        G = np.zeros(2 * l.N.shape[1]); R = []; mk = []
        for S, g, q in zip(l.S, l.gaps(x), p): k = q * (q + 1); c = (g / l.s - np.log1p(1 / q)) * k; G -= S.T @ (l.p0 * l.w * (q - c)); R.append(sp.diags(np.sqrt(l.p0 / l.s * l.w * k)) @ S); mk.append((S, k, c, q))
        return G, sp.vstack(R).tocsr(), lambda d: [np.maximum(q - c - k * (S @ d) / l.s, .1 * q) for S, k, c, q in mk]
    def reach(l, x, d):
        """largest step along d that uses 0.9 of the way to a closed gap at any point (at most 1)"""
        st = 1.
        if l.mode == 'off': return st
        for g, q in zip(l.gaps(x), [S @ d.T.ravel() for S in l.S]):
            m = q < 0
            if m.any(): st = min(st, .9 * float((-g[m] / q[m]).min()))
        return st
def graded_disc(R, Hc, half, grow, Hmax, both=False):
    """disc centre (0, R), lowest point (0, 0).  size H(d) = min(Hmax, Hc + grow d), d: distance to the segment |x| <= half at the bottom.  Boundary points by that size, inner points from a quadtree of that size; Delaunay"""
    D = lambda P: np.hypot(np.maximum(np.abs(P[:, 0]) - half, 0.), P[:, 1]); H = lambda P: np.minimum(Hmax, Hc + grow * D(P))
    # boundary: march the angle from the bottom to the top
    th = np.linspace(0, np.pi, 400001); P = np.stack([R * np.sin(th), R - R * np.cos(th)], 1); f = R / H(P); I = np.r_[0, np.cumsum(.5 * (f[1:] + f[:-1]) * np.diff(th))]; n = int(np.ceil(I[-1])); q = np.interp(np.arange(n + 1) * I[-1] / n, I, th); a = np.r_[q, -q[1:-1][::-1]]; B = np.stack([R * np.sin(a), R - R * np.cos(a)], 1)
    C = [np.array([[-R * 1.0001, -R * .0001]])]; S = 2.0002 * R; keep = []; c = C[0]
    while len(c):
        m = c + S / 2; big = S > np.minimum(Hmax, Hc + grow * np.maximum(D(m) - S * .7071, 0)) * 1.0; big &= np.hypot(m[:, 0], m[:, 1] - R) < R + S; keep.append(np.c_[m[~big], np.full((~big).sum(), S)]); c = np.concatenate([c[big] + [i * S / 2, j * S / 2] for i in (0, 1) for j in (0, 1)]); S /= 2
    K = np.concatenate(keep); r = np.hypot(K[:, 0], K[:, 1] - R); K = K[r < R - .55 * H(K[:, :2])]
    X = np.concatenate([B, K[:, :2]]); T = Delaunay(X).simplices; A = lambda t: .5 * ((t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 1, 1] - t[:, 0, 1]) * (t[:, 2, 0] - t[:, 0, 0])); ar = A(X[T]); T[ar < 0] = T[ar < 0][:, ::-1]; ar = abs(ar); T = T[ar > 1e-9 * (np.hypot(*(X[T][:, 0] - X[T][:, 1]).T)) ** 2]; nb = len(B)
    e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); u, k = np.unique(e, axis=0, return_counts=True); be = u[k == 1]; assert len(be) == nb and be.max() < nb, (len(be), nb, be.max())
    return X, T, np.arange(nb), np.stack([np.arange(nb), np.r_[np.arange(1, nb), 0]], 1)
def stats(X, x, law, P, b, pm):
    """contact numbers from the pressure on the edge points: load, width from the second moment, half-height width, peak (mean of the points within 0.03 b by an even parabola fit), centre gap"""
    g = law.gaps(x)[0]; xq = law.N @ x[:, 0]; p = law.p0 * pressure(g / law.s); w = law.w; F = float(w @ p)
    if F < 1e-200 * P: return dict(load=-1., beff=float('nan'), bhalf=float('nan'), peak=-1., gc=float('nan'), gmin=float(g.min()) / law.s, xc=float('nan'))      # out of the law's reach
    xc = float(w @ (p * xq)) / F; M = float(w @ (p * (xq - xc) ** 2)); m = abs(xq - xc) < .3 * b; near = m & (law.N @ x[:, 1] < .5 * law.N @ x[:, 1].max() + 0) if False else m & (p > .05 * p.max()); c = np.polyfit(((xq[near] - xc) / b) ** 2, p[near], 3, w=np.sqrt(w[near])); pk = float(c[-1]); cg = np.polyfit(((xq[near] - xc) / b) ** 2, g[near], 3, w=np.sqrt(w[near])); r = abs(xq - xc); k = p > .5 * pk; o = np.argsort(r); pr, rr = p[o], r[o]; j = np.flatnonzero(pr > .5 * pk).max(); bh = rr[j] + (rr[j + 1] - rr[j]) * (pr[j] - .5 * pk) / max(pr[j] - pr[j + 1], 1e-300)
    return dict(load=F / P - 1, beff=2 * np.sqrt(M / F) / b - 1, bhalf=bh / (np.sqrt(.75) * b) - 1, peak=pk / pm - 1, gc=float(cg[-1]) / law.s, gmin=float(g.min()) / law.s, xc=xc)
