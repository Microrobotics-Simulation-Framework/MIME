"""for one body with a star-shaped outline of many edges: inside / outside, signed distance, and the nested cells its film to flat walls asks for"""
import numpy as np
from scipy.spatial import cKDTree
def outline(g, cv, s):
    """replaces g.mat (body 0 inside the polygon, -2 outside the container, else -1); returns the signed distance to the polygon (positive outside)"""
    P = cv[:, 2:4]; Q = cv[:, 4:6]; c = .5 * (P.min(0) + P.max(0)); a = np.arctan2(*(P - c).T[::-1]); k0 = int(np.argmin(a)); a = np.roll(a, -k0); assert (np.diff(a) > 0).all(), 'outline not star-shaped'; P, Q = np.roll(P, -k0, 0), np.roll(Q, -k0, 0); box = s.box[0][0]; tree = cKDTree(np.concatenate([P, .5 * (P + Q)])); n = len(P)
    def inside(X): i = (np.searchsorted(a, np.arctan2(X[:, 1] - c[1], X[:, 0] - c[0]), side='right') - 1) % n; e = Q[i] - P[i]; w = X - P[i]; return e[:, 0] * w[:, 1] - e[:, 1] * w[:, 0] > 0
    def mat(X):
        o = np.where(inside(X), 0, -1)
        for q in box: e = q[4:6] - q[2:4]; w = X - q[2:4]; o[e[0] * w[:, 1] - e[1] * w[:, 0] > 0] = -2           # container: the solid lies on the left of each of its sides
        return o
    def sd(X):
        X = np.asarray(X); _, j = tree.query(X, k=2); d = np.full(len(X), np.inf)
        for r in range(2):
            for o in (-1, 0, 1): i = (j[:, r] % n + o) % n; e = Q[i] - P[i]; w = X - P[i]; t = np.clip((w * e).sum(1) / (e * e).sum(1), 0, 1); d = np.minimum(d, np.hypot(*(w - t[:, None] * e).T))
        return np.where(inside(X), -d, d)
    g.mat = mat; return sd
def film_cells(lo, hi, h, Y, f, pair, opt):
    """a cell is halved while its size is over gap / fgam + (distance to that place of the wall) / fgrad for some place of a wall; gap: the outline's distance to the wall there, to K_film halvings at most"""
    I = np.stack(np.meshgrid(*[np.arange(int(np.floor(a / h - 1e-9)), int(np.ceil(b / h + 1e-9))) for a, b in zip(lo, hi)], indexing='ij'), -1).reshape(-1, 2); C = [I]; S, G = [], []
    for p, m in pair['walls']:
        p, m = f.X(p), f.v(m); d = (Y - p) @ m; tau = np.array([-m[1], m[0]]); u = (Y - p) @ tau; w = d < 2 * opt['fgam'] * h; S.append(p + u[w, None] * tau); G.append(d[w]); q = .5 * (u[w][1:] + u[w][:-1]); S.append(p + q[:, None] * tau); G.append(.5 * (d[w][1:] + d[w][:-1]))
    S, G = np.concatenate(S), np.concatenate(G); T = cKDTree(S)
    for k in range(1, int(opt['K_film']) + 1):
        H = h / 2 ** (k - 1); c = C[-1]; m = (c + .5) * H; z = G / opt['fgam'] < H; keep = np.zeros(len(c), bool)
        if z.any():
            for lev in np.unique(np.floor(np.log2(G[z]))):                       # by classes of gap: nearest place of each class
                q = z & (np.floor(np.log2(G)) == lev); d, i = cKDTree(S[q]).query(m, k=min(4, int(q.sum()))); d, i = np.reshape(d, (len(m), -1)), np.reshape(i, (len(m), -1)); r = np.maximum(np.abs(m[:, None] - S[q][i]) - H / 2, 0).max(2); keep |= (G[q][i] / opt['fgam'] + r / opt['fgrad'] < H * (1 - 1e-9)).any(1)
        if not keep.any(): break
        c = c[keep]; C.append((2 * c[:, None] + np.array([(0, 0), (0, 1), (1, 0), (1, 1)])[None]).reshape(-1, 2))
    return C
def leak(s, tr, g, x, loop, u, a, pair, f):
    """over the edges that face a wall closer than their distance to the lowest gap allows (gap under 4 times the least + 8 s): the lattice velocity's flux through the edges minus the flux of the edges' own (linear, nodal) motion, and the size of the latter.  Not zero: fluid passes through the face between nodes"""
    p, m = pair['walls'][0]; p, m = f.X(p), f.v(m); A, B = loop, np.roll(loop, -1); d = (x - p) @ m; lo = d[loop].min(); w = np.maximum(d[A], d[B]) < 4 * lo + 8 * pair['s']; A, B = A[w], B[w]; e = x[B] - x[A]; n = np.stack([e[:, 1], -e[:, 0]], 1); t, q = np.polynomial.legendre.leggauss(5); t, q = .5 * (t + 1), .5 * q
    X = (x[A][:, None] + t[None, :, None] * e[:, None]).reshape(-1, 2); o = s.ops(tr, g, X, mat=np.full(len(X), -1)); v = np.empty((len(X), 2)); v[o.order] = o.val(a); v = v.reshape(len(A), len(t), 2); lat = np.einsum('ekc,k,ec->e', v, q, n); nod = np.einsum('ec,ec->e', .5 * (u[A] + u[B]), n); return [float((lat - nod).sum()), float(np.abs(nod).sum())]
