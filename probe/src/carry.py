"""One body mesh, its node places the only stored state of the solid.  Lattice inertia with density rho0 / J_e on the pieces (element in leaf cell), the mesh's own elastic energy, and dt^2 mu int |sym(grad u - G_e(u))|^2 on the pieces.
The lattice space, fluid quadrature, transport and sparse solve are the copied modules space, model, motion, solve, geo, place, soft."""
import numpy as np, scipy.sparse as sp, time, gc, json
from scipy.spatial import Delaunay
import geo as G, space as Sp, model as M, motion as Mo, soft as So
from space import SH, find
from geo import jit
from solve import System
OPT = dict(Mo.OPT, ridge=1, kinks=1, H=.5, nit=100, ntol=1e-13, Q=1, K_max=0, patch=0, null=0, group=None, noends=0, plain=0, wide=2., ctl=0, gp=5, diag=1, pt=0, pm=4., dm=0., snap=.4, k0=1, Hr=0, own=0)   # ctl, gp, diag: declared controls, default = unchanged.  pt=2: the mesh's own nodal velocity; pt=1: the solid's inertia at points fixed in the mesh (pm: sub-divisions of an element a lattice cell of its size), dm: planted relative error of one point's mass between read and solve, own=1: fluid that stands where the solid was takes the mesh's own velocity there, not the lattice field's, Hr: element size at the body's edge (0: H), k0=0: no transport in the first step, in which the body has not moved yet
R2 = np.sqrt(.5)
class Points:
    """points fixed in the mesh: element, barycentric place, mass (density at rest x share of the rest area)"""
    def __init__(p, B, h, H, pm, seed=0):
        m = p.m = max(1, int(np.ceil(pm * H / h - 1e-9))); q = []
        for i in range(m):
            for j in range(m - i):
                for a, b in ((1 / 6, 1 / 6), (2 / 3, 1 / 6), (1 / 6, 2 / 3)):
                    q.append(((i + a) / m, (j + b) / m))
                    if j < m - i - 1: q.append(((i + 1 - a) / m, (j + 1 - b) / m))
        q = np.array(q); Ne = len(B.T); p.B = B; p.l = np.tile(np.c_[1 - q.sum(1), q], (Ne, 1)); p.e = np.repeat(np.arange(Ne), len(q)); p.w = np.repeat(B.rho0 * B.A0 / len(q), len(q)); p.g = len(q); p.W = sp.diags(p.w)
    def q(p, a, b): return float(.5 * sum(a[:, i] @ (p.W @ b[:, i]) for i in (0, 1)))
    def at(p, x): return np.einsum('qa,qad->qd', p.l, p.B.tri(x)[p.e])
    def rows(p, s, tr, g, x): X = p.at(x); o = s.ops(tr, g, X, mat=np.zeros(len(X), int)); iv = np.argsort(o.order); V, _ = Mo.sparse(o, False); return [v[iv] for v in V]
    dbg = 0
    def fit(p, V, c, ws=None):
        """the transport alone: the lattice field nearest to c at the points (least change of energy, no stress): energy lost, momentum changed"""
        ws = p.W if ws is None else ws; A = sum(v.T @ ws @ v for v in V).tocsr(); b = sum(v.T @ (p.W @ c[:, i]) for i, v in enumerate(V)); d = A.diagonal(); k = np.flatnonzero(d > 0); sc = 1 / np.sqrt(d[k]); D = sp.diags(sc); Z = (D @ A[k][:, k] @ D).tocsc(); from scipy.sparse.linalg import splu; f = splu(Z + 1e-12 * sp.identity(len(k), format='csc')); y = np.zeros(len(k)); r0 = sc * b[k]
        for _ in range(20): y = y + f.solve(r0 - Z @ y)
        a = np.zeros(A.shape[0]); a[k] = sc * y
        if p.dbg: print('eig least', np.sort(np.linalg.eigvalsh(Z.toarray()))[[0, 1, 5, 20, 50, -1]], 'normal residual', np.abs(b[k] - A[k][:, k] @ a[k]).max(), 'scaled', np.abs(r0 - Z @ y).max(), 'tiny d', np.sort(d[k])[:4] / d.max())
        u = np.stack([v @ a for v in V], 1); return p.q(u, u) - p.q(c, c), (p.W @ (u - c)).sum(0).tolist(), p.q(u - c, u - c)
class Nodes(Points):
    """the mesh keeps its own velocity: the lattice field is read at the mesh nodes only, inertia = the mesh's constant consistent mass matrix"""
    def __init__(p, B):
        p.B = B; m = B.rho0 * B.A0; T = B.T; i, j, v = [], [], []
        for a in range(3):
            for b in range(3): i.append(T[:, a]); j.append(T[:, b]); v.append(m / (6 if a == b else 12))
        p.W = sp.csr_matrix((np.concatenate(v), (np.concatenate(i), np.concatenate(j))), (len(B.X),) * 2); p.w = np.asarray(p.W.sum(1)).ravel()
    def at(p, x): return x
# ------------------------------------------------------------------ meshes: X (Nn, 2), T (Ne, 3), loop of edge nodes (counter-clockwise), shift (Ne, 3): periods to add to a corner's x
def disc_mesh(c, R, H):
    """rings H apart, the outermost on the circle, Delaunay (as in the paper check of this carrier)"""
    P = [np.zeros((1, 2))]; nr = int(round(R / H))
    for k in range(1, nr + 1): r = R * k / nr; n = max(6, int(round(2 * np.pi * r / H))); th = 2 * np.pi * (np.arange(n) + .37 * k) / n; P.append(r * np.stack([np.cos(th), np.sin(th)], 1))
    X = np.concatenate(P); T = Delaunay(X).simplices; a = area(X[T]); T[a < 0] = T[a < 0][:, ::-1]; return X + c, T, [np.arange(len(X) - n, len(X))], np.zeros(T.shape)
def rim_mesh(c, R, H, Hr):
    """as disc_mesh, with elements of size Hr at the edge growing by 1.5 a ring to H inside"""
    r, z, s = [R], [Hr], Hr
    while r[-1] - s > .6 * s: r.append(r[-1] - s); s = min(1.5 * s, H); z.append(s)
    P = [np.zeros((1, 2))]
    for k, (a, h) in enumerate(zip(r[::-1], z[::-1])): n = max(6, int(round(2 * np.pi * a / h))); th = 2 * np.pi * (np.arange(n) + .37 * k) / n; P.append(a * np.stack([np.cos(th), np.sin(th)], 1))
    X = np.concatenate(P); T = Delaunay(X).simplices; a = area(X[T]); T = T[np.abs(a) > 1e-9 * H * H]; a = area(X[T]); T[a < 0] = T[a < 0][:, ::-1]; return X + c, T, [np.arange(len(X) - n, len(X))], np.zeros(T.shape)
def layer_mesh(L, y0, y1, H):
    nx, ny = int(round(L / H)), int(round((y1 - y0) / H)); X = np.array([(i * L / nx, y0 + (y1 - y0) * j / ny) for j in range(ny + 1) for i in range(nx)]); T, S = [], []
    for j in range(ny):
        for i in range(nx):
            q = [(j * nx + i, 0), (j * nx + (i + 1) % nx, (i + 1) // nx), ((j + 1) * nx + (i + 1) % nx, (i + 1) // nx), ((j + 1) * nx + i, 0)]
            for t in ((0, 1, 2), (0, 2, 3)) if (i + j) % 2 else ((0, 1, 3), (1, 2, 3)): T.append([q[k][0] for k in t]); S.append([q[k][1] for k in t])
    return X, np.array(T), [np.arange(nx), ny * nx + np.arange(nx)], np.array(S, float)
def area(t): return .5 * ((t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 1, 1] - t[:, 0, 1]) * (t[:, 2, 0] - t[:, 0, 0]))
def grads(t):
    """constant gradients of the three corner functions of each triangle (Ne, 3, 2)"""
    a = 2 * area(t); return np.stack([np.stack([t[:, (k + 1) % 3, 1] - t[:, (k + 2) % 3, 1], t[:, (k + 2) % 3, 0] - t[:, (k + 1) % 3, 0]], 1) / a[:, None] for k in range(3)], 1)
# ------------------------------------------------------------------ the pieces and their Gauss points
@jit
def _clip(p, n, ax, s, b, q):
    m = 0
    for i in range(n):
        j = (i + 1) % n; d, e = s * p[i, ax] - b, s * p[j, ax] - b
        if d >= 0: q[m] = p[i]; m += 1
        if (d >= 0) != (e >= 0):
            t = d / (d - e); q[m] = p[i] + t * (p[j] - p[i]); q[m, ax] = s * b; m += 1
    return m
@jit
def _I(S, h, i, j, x, y):
    s, t = x / h - i, y / h - j; A = ((1 - s) * (1 - 2 * s), 4 * s * (1 - s), s * (2 * s - 1)); B = ((1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)); r = 0.
    for k in range(9): r += A[k // 3] * B[k % 3] * S[k]
    return r
@jit
def _root(S, h, i, j, a, b, fa, fb):
    lo, hi = 0., 1.
    for _ in range(50):
        m = .5 * (lo + hi); f = _I(S, h, i, j, a[0] + m * (b[0] - a[0]), a[1] + m * (b[1] - a[1]))
        if (f > 0) == (fa > 0): lo = m
        else: hi = m
    return a + .5 * (lo + hi) * (b - a)
@jit
def pieces(tri, h, code, off, ij, leaf, ridge, sdn, lo, hi, t1, w1, skip):
    """every element cut to every leaf cell it meets (inside the box lo..hi), in a cell with ridge functions also cut where the interpolated distance changes sign; fans of triangles, collapsed Gauss"""
    ng = len(t1); cap = 4096 * ng * ng; X = np.empty((cap, 2)); W = np.empty(cap); L = np.empty(cap, np.int64); E = np.empty(cap, np.int64); n = 0; npc = 0; st = np.empty(4096, np.int64); K = len(off) - 1; ch = np.full((len(leaf), 4), -1)
    for c in range(len(leaf)):
        if leaf[c]: continue
        k = 0
        while not (off[k] <= c < off[k + 1]): k += 1
        for a in range(2):
            for b in range(2): ch[c, 2 * a + b] = find(code, off[k + 1], off[k + 2], (2 * ij[c, 0] + a + (SH >> 1)) * SH + 2 * ij[c, 1] + b + (SH >> 1))
    lev = np.empty(len(leaf), np.int64)
    for k in range(K): lev[off[k]:off[k + 1]] = k
    p, q = np.empty((16, 2)), np.empty((16, 2)); T = np.empty((8, 3, 2))
    for e in range(len(tri)):
        t = tri[e]; x0, x1, y0, y1 = t[:, 0].min(), t[:, 0].max(), t[:, 1].min(), t[:, 1].max(); ns = 0
        if x1 <= lo[0] or x0 >= hi[0] or y1 <= lo[1] or y0 >= hi[1]: continue
        for i in range(int(np.floor(x0 / h)), int(np.floor(x1 / h)) + 1):
            for j in range(int(np.floor(y0 / h)), int(np.floor(y1 / h)) + 1):
                c = find(code, off[0], off[1], (i + (SH >> 1)) * SH + j + (SH >> 1))
                if c >= 0: st[ns] = c; ns += 1
        while ns:
            ns -= 1; c = st[ns]; H = h / 2. ** lev[c]; a0, b0 = ij[c, 0] * H, ij[c, 1] * H
            if a0 >= x1 or a0 + H <= x0 or b0 >= y1 or b0 + H <= y0: continue
            if not leaf[c]:
                for k in range(4): st[ns] = ch[c, k]; ns += 1
                continue
            p[:3] = t; m = 3
            for ax, s, b in ((0, 1., max(a0, lo[0])), (0, -1., -min(a0 + H, hi[0])), (1, 1., max(b0, lo[1])), (1, -1., -min(b0 + H, hi[1]))):
                m = _clip(p, m, ax, s, b, q); p, q = q, p
                if m < 3: break
            if m < 3: continue
            npc += 1; kk = False
            for k in range(9): kk |= ridge[c, k] >= 0
            for f in range(1, m - 1):
                T[0, 0] = p[0]; T[0, 1] = p[f]; T[0, 2] = p[f + 1]; nt = 1
                if kk:
                    S = sdn[c]; v = np.array([_I(S, H, ij[c, 0], ij[c, 1], T[0, k, 0], T[0, k, 1]) for k in range(3)]); pos = (v > 0).sum()
                    if pos == 1 or pos == 2:
                        o = 0
                        for k in range(3):
                            if (v[k] > 0) == (pos == 1): o = k
                        A, B, C = T[0, o].copy(), T[0, (o + 1) % 3].copy(), T[0, (o + 2) % 3].copy(); D = _root(S, H, ij[c, 0], ij[c, 1], A, B, v[o], v[(o + 1) % 3]); F = _root(S, H, ij[c, 0], ij[c, 1], A, C, v[o], v[(o + 2) % 3])
                        T[0, 0] = A; T[0, 1] = D; T[0, 2] = F; T[1, 0] = D; T[1, 1] = B; T[1, 2] = C; T[2, 0] = D; T[2, 1] = C; T[2, 2] = F; nt = 3
                for r in range(nt):
                    A, B, C = T[r, 0], T[r, 1], T[r, 2]; ar = (B[0] - A[0]) * (C[1] - A[1]) - (B[1] - A[1]) * (C[0] - A[0])
                    if n + ng * ng > len(W):
                        z = 2 * len(W); X2 = np.empty((z, 2)); X2[:n] = X[:n]; W2 = np.empty(z); W2[:n] = W[:n]; L2 = np.empty(z, np.int64); L2[:n] = L[:n]; E2 = np.empty(z, np.int64); E2[:n] = E[:n]; X, W, L, E = X2, W2, L2, E2
                    for i in range(ng):
                        for j in range(ng): s, u = t1[i], (1 - t1[i]) * t1[j]; X[n, 0] = A[0] + s * (B[0] - A[0]) + u * (C[0] - A[0]); X[n, 1] = A[1] + s * (B[1] - A[1]) + u * (C[1] - A[1]); W[n] = w1[i] * w1[j] * (1 - s) * ar; L[n] = c; E[n] = e; n += 1
    return X[:n], W[:n], L[:n], E[:n], npc
_t, _w = np.polynomial.legendre.leggauss(5); GT, GW = .5 * (_t + 1), .5 * _w
# ------------------------------------------------------------------ the mesh's law
D2J = np.zeros((4, 4)); D2J[0, 3] = D2J[3, 0] = 1; D2J[1, 2] = D2J[2, 1] = -1
class Body:
    """X, T, loops: the mesh at rest; grp (Ne): the material patch whose area the volume part reads (None: each element's own)"""
    def __init__(b, X, T, loops, shift, Gs, lam, rho0, grp, L):
        b.X, b.T, b.loops, b.sh, b.L = X, T, loops, np.stack([shift * L, 0 * shift], 2), L; b.G, b.lam, b.rho0 = Gs, lam, rho0; b.A0 = area(b.tri(X)); b.g0 = grads(b.tri(X)); b.grp = grp; b.A0p = np.bincount(grp, b.A0) if grp is not None else None; n = len(T); b.I = np.repeat(np.arange(n), 3), T.ravel()
        b.D0 = [sp.csr_matrix((b.g0[:, :, d].ravel(), b.I), (n, len(X))) for d in (0, 1)]
    def tri(b, x): return x[b.T] + b.sh
    def F(b, x): return np.einsum('eai,eaj->eij', b.tri(x), b.g0).reshape(-1, 4)
    def Dn(b, x): g = grads(b.tri(x)); return [sp.csr_matrix((g[:, :, d].ravel(), b.I), (len(b.T), len(b.X))) for d in (0, 1)]
    def energy(b, f):
        J = f[:, 0] * f[:, 3] - f[:, 1] * f[:, 2]
        if not J.min() > 0: return np.inf
        s = J if b.grp is None else (np.bincount(b.grp, b.A0 * J) / b.A0p)[b.grp]; ls = np.log(s); return float((b.A0 * (b.G / 2 * ((f * f).sum(1) * (s / J) - 2 - 2 * ls) + b.lam / 2 * ls * ls)).sum())
    def deriv(b, f, hess=True):
        """first derivative to f (Ne, 4) (with the patch part in it) and, element by element, the matrix on (f, patch area ratio) made positive: rows R with R'R"""
        J = f[:, 0] * f[:, 3] - f[:, 1] * f[:, 2]; c = np.stack([f[:, 3], -f[:, 2], -f[:, 1], f[:, 0]], 1); s = J if b.grp is None else (np.bincount(b.grp, b.A0 * J) / b.A0p)[b.grp]; ls = np.log(s); G_, lam = b.G, b.lam; n2 = (f * f).sum(1)
        pf = G_ * (s / J)[:, None] * f - (G_ / 2 * n2 * s / J ** 2)[:, None] * c; ps = G_ / 2 * (n2 / J - 2 / s) + lam * ls / s; P = ps if b.grp is None else (np.bincount(b.grp, b.A0 * ps) / b.A0p)[b.grp]; g = pf + P[:, None] * c
        if not hess: return g, None
        o = lambda a, d: a[:, :, None] * d[:, None, :]; m = lambda z: z[:, None, None]; H = m(G_ * s / J) * np.eye(4) - m(G_ * s / J ** 2) * (o(f, c) + o(c, f)) + m(G_ * n2 * s / J ** 3) * o(c, c) + m(P - G_ / 2 * n2 * s / J ** 2) * D2J; hf = (G_ / J)[:, None] * f - (G_ / 2 * n2 / J ** 2)[:, None] * c; hs = G_ / s ** 2 + lam * (1 - ls) / s ** 2
        if b.grp is None: H = H + o(hf, c) + o(c, hf) + m(hs) * o(c, c)
        else: H5 = np.zeros((len(f), 5, 5)); H5[:, :4, :4] = H; H5[:, :4, 4] = H5[:, 4, :4] = hf; H5[:, 4, 4] = hs; H = H5
        e, V = np.linalg.eigh(H); b.least = float(e.min()); return g, np.sqrt(np.maximum(e, 0))[:, :, None] * V.transpose(0, 2, 1)
def patches(X, T, sh, wide):
    """material patches about `wide` across: seeds on a square grid from the body's centre, those inside the body; each element to its nearest seed"""
    q = X[T].mean(1); lo, hi = q.min(0), q.max(0); c = .5 * (lo + hi); n = np.ceil((hi - lo) / wide / 2).astype(int); S = np.array([c + wide * (np.array([i, j]) + .5) for i in range(-n[0] - 1, n[0] + 1) for j in range(-n[1] - 1, n[1] + 1)]); d = ((q[:, None] - S[None]) ** 2).sum(2); keep = d.min(0) < (.5 * wide / 2) ** 2; g = np.argmin(d[:, keep], 1); return np.unique(g, return_inverse=True)[1]
# ------------------------------------------------------------------ the run
class Samples:
    """velocity and place at fixed material places (rings inside the body) and the velocity on a fixed grid in the box"""
    def __init__(z, B, f, X):
        c = X.mean(0) if B.L else X[0]; R = np.hypot(*(X - c).T).max(); q = np.concatenate([[(0., 0.)]] + [r * R * np.stack([np.cos(t), np.sin(t)], 1) for r in (.2, .4, .6, .8, .92) for t in [np.arange(24) * np.pi / 12 + r]]); z.e, z.l = [], []; t = B.tri(X); z.f = f
        for p in q @ np.array([[f.v((1., 0.))[0], f.v((1., 0.))[1]], [f.v((0., 1.))[0], f.v((0., 1.))[1]]]) + c:
            l = np.linalg.solve(np.concatenate([t.transpose(0, 2, 1), np.ones((len(t), 1, 3))], 1), np.tile(np.r_[p, 1.][None, :, None], (len(t), 1, 1)))[:, :, 0]; k = np.argmax(l.min(1)); z.e.append(k); z.l.append(l[k])
        z.B, z.l = B, np.array(z.l)
    def read(z, s, tr, g, a, x, xn):
        m = np.einsum('qa,qad->qd', z.l, z.B.tri(x)[z.e]); o = s.ops(tr, g, m, mat=np.zeros(len(m), int)); u = np.empty((len(m), 2)); u[o.order] = o.val(a); lo, hi = z.f.x(s.box[0][0][:, 2:4]).min(0), z.f.x(s.box[0][0][:, 2:4]).max(0); G_ = np.stack(np.meshgrid(*[p + (np.arange(24) + .5) / 24 * (q - p) for p, q in zip(lo, hi)], indexing='ij'), -1).reshape(-1, 2); o = s.ops(tr, g, z.f.X(G_)); w = np.empty((len(G_), 2)); w[o.order] = o.val(a)
        R = np.array([z.f.v((1., 0.)), z.f.v((0., 1.))]); r = lambda q: np.round(q, 8).tolist(); return dict(u=r(u @ R.T), x=r(z.f.x(np.einsum('qa,qad->qd', z.l, z.B.tri(xn)[z.e]))), w=r(w @ R.T))
class Layer:
    """periodic along x with period L (whole cells); bottom and top walls are two owners with their own speed along x"""
    def __init__(p, L): p.L = L
def periodic(tr, L):
    """nodes a period apart are one node"""
    X = tr.nxy[0]; H = tr.h / 2; k = np.round(X / H).astype(int); per = int(round(L / H)); assert tr.K == 0; key = {(a, b): i for i, (a, b) in enumerate(k)}; m = np.arange(len(X))
    for i, (a, b) in enumerate(k):
        while (a - per, b) in key: a -= per
        m[i] = key[(a, b)]
    nid = tr.nid[0]; num = np.full(len(X), -1); num[nid.ravel()] = tr.node.ravel(); rid = np.full(len(X), -1); w = tr.ridge >= 0; rid[nid[w]] = tr.ridge[w]; tr.node = num[m][nid]; tr.ridge = np.where(w, rid[m][nid], -1); assert (tr.ridge[w] >= 0).all()
class Scene(Mo.Moving):
    lay = None
    def geom(s, **k):
        g = super().geom(**k)
        if s.lay:
            e = 1e7; q = s.box[0][0]; y0, y1 = q[:, 3].min(), q[:, 3].max(); g.N = np.array([[0, 0, e, y0, -e, y0, 0, 0], [0, 1, -e, y1, e, y1, 0, 0]], float); g.nown = 2; g.bodyof = np.array([-9, -9]); x0, x1 = q[:, 2].min(), q[:, 2].max(); g.mat = lambda X: np.where((X[:, 0] < x0) | (X[:, 0] > x1), -2, Sp.Geom.mat(g, X))   # the body's outline runs on past the period
        return g
    def lift(s, X, F, body=None, vw=None):
        if not s.lay: return super().lift(X, F, body, vw)
        N = len(X); T, dT = np.zeros((N, 2, 2)), np.zeros((N, 2, 2, 2)); T[:, 0, 0], T[:, 0, 1] = F[2][:, 0], F[2][:, 1]; dT[:, 0, :, 0], dT[:, 0, :, 1] = F[3][:, 0], F[3][:, 1]; return T, dT
def run(case, pose, **kw):
    opt = {**OPT, **kw}; Mo.threads(int(opt['threads'])); t0 = time.time(); dt = float(opt['dt'] or case['dt']); steps = int(opt['steps'] or round(case['T'] / dt)); s = Scene(case, pose, opt); f = s.f; rho = float(case.get('rho', 1.)); mu = opt['mu']; lay = s.lay = case.get('layer'); nU = 2 if lay else 1; h = opt['h']
    if lay: s.open = []
    wall = (lambda t: np.array(lay['walls'](t), float)) if lay else (lambda t: np.ones(1)); Vb = f.v(case.get('drift', (0., 0.))) if case.get('box_moves') else np.zeros(2); T = dt * steps; lo = np.minimum(s.lo, s.lo + Vb * T); hi = np.maximum(s.hi, s.hi + Vb * T); box0 = s.box; solid = not opt['plain']
    if solid:
        rho0, Gs, lam = So.laws(case, case['bodies'][0]); L = lay['L'] if lay else 0.
        if lay: X, Tr, loops, sh = layer_mesh(L, *lay['y'], opt['H'])
        else: c_ = case['bodies'][0]['curves'][0]; X, Tr, loops, sh = disc_mesh(np.zeros(2), case['bodies'][0]['R'], opt['H']) if not opt['Hr'] else rim_mesh(np.zeros(2), case['bodies'][0]['R'], opt['H'], opt['Hr']); X = X + case['bodies'][0]['c']
        X = f.X(X); grp = patches(X, Tr, sh, opt['wide'] * h) if opt['group'] else None; B = Body(X, Tr, loops, sh, Gs, lam, rho0, grp, L); M0 = rho0 * B.A0.sum(); x = X.copy()
        pts = f.X(np.asarray(case['points'], float)) if 'points' in case else np.zeros((0, 2)); bar = []
        for p in pts: e = int(np.argmin(((B.tri(X).mean(1) - p) ** 2).sum(1))); l = np.linalg.solve(np.vstack([X[Tr[e]].T, np.ones(3)]), np.r_[p, 1]); bar.append((e, l))
        wn = np.bincount(Tr.ravel(), np.repeat(B.A0 / 3, 3), len(X)); Jp = np.ones(len(X))
    else: s.body = []; x = np.zeros((0, 2))
    per = lambda x: np.floor((x[:, 0].min() - s.lo[0]) / L)
    poly = lambda x: [np.array([[0, 0, *p, *q, 0, 0] for p, q in zip(z, np.roll(z, -1, 0))]) for z in ([x[l] for l in B.loops] if not lay else [np.concatenate([np.concatenate([x[B.loops[0]] + [(k - per(x)) * L, 0] for k in (-3, -2, -1, 0, 1, 2, 3)]), np.concatenate([x[B.loops[1]] + [(k - per(x)) * L, 0] for k in (-3, -2, -1, 0, 1, 2, 3)])[::-1]])])]
    shifts = lambda x: [k * L for k in range(int(np.floor((s.lo[0] - x[:, 0].max()) / L)) - 1, int(np.ceil((s.hi[0] - x[:, 0].min()) / L)) + 2)] if lay else [0.]
    wrap = lambda x: np.stack([s.lo[0] + np.mod(x[:, 0] - s.lo[0], L), x[:, 1]], 1) if lay else x
    Pc = None; _t, _w = np.polynomial.legendre.leggauss(int(opt['gp'])); GTl, GWl = .5 * (_t + 1), .5 * _w; DG = {q: [] for q in 'Tcay Tquad Tdens F1 Ts Tf Ksb Atot Pb Praw Pa hand proj pmom pres halfs edge eun swept'.split()}   # counter-control gp; diagnostics
    if opt['patch']:
        c = f.X(np.asarray(case.get('patch', (5., 2.5)), float)); i0 = np.round(c / h - opt['patch'] / 2).astype(int); Pc = np.stack(np.meshgrid(*[np.arange(int(opt['patch'])) + i for i in i0], indexing='ij'), -1).reshape(-1, 2)
    kids = lambda c: (2 * c[:, None] + np.array([(0, 0), (0, 1), (1, 0), (1, 1)])[None]).reshape(-1, 2); uq = lambda *c: np.unique(np.concatenate(c), axis=0); info = {}
    def space(x, t, told=None, gold=None, first=False):
        d = Vb * t; s.box = [(np.concatenate([G.move(q[k:k + 1], np.zeros(2), d, 0.) for k in range(len(q))]), v) for q, v in box0]; e = np.array([G.ends(p) for p in s.box[0][0]]); s.lo, s.hi = e[:, :2].min(0), e[:, :2].max(0); cv = poly(x) if solid else []
        if solid: s.body = [dict(s.body[0], curves=cv)]
        g = s.geom(); smooth = [dict(s.body[0], curves=[np.asarray(G.from_points(x[l])) for l in B.loops])] if solid and not lay and opt['K_max'] > 0 else s.body; C = s.cells(body=smooth, ext=(lo, hi)) if opt['K_max'] > 0 or not solid else [np.stack(np.meshgrid(*[np.arange(int(np.floor(a / h - 1e-9)), int(np.ceil(b / h + 1e-9))) for a, b in zip(lo, hi)], indexing='ij'), -1).reshape(-1, 2)]
        C = [c for c in C if len(c)]
        if Pc is not None: C = C + [np.zeros((0, 2), int)] * (3 - len(C)); k1 = kids(Pc); C[1] = uq(C[1], k1); C[2] = uq(C[2], kids(k1))
        tr = Sp.Tree(C, h)
        if opt['ridge'] and solid: tr.add_ridge(So.soft_sd(cv))
        both = tr if told is None else Sp.union(tr, told)
        if lay: periodic(tr, L)
        K_ = tuple(So.Kinks(z) for z in (tr, told) if z is not None and z.nr and opt['kinks']); Z = Sp.quadrature(both, g, opt['qtol'], int(opt['ng']), extra=(() if gold is None else (gold,)) + K_, inside=True); w = Z[3] == -1; Xq, Wq, mt = Z[0][w], Z[1][w], Z[3][w]; lf = tr.locate(Xq); eq = np.full(len(Xq), -1); npc = 0
        if solid:
            tri = B.tri(x); off = tr.off; P = [pieces(tri + [k, 0.], h, tr.code, off, tr.ij, tr.leaf, tr.ridge, tr.sdn, s.lo, s.hi, GTl, GWl, 0) for k in shifts(x)]; npc = sum(p[4] for p in P); Xs, Ws, ls, es = (np.concatenate([p[k] for p in P]) for k in range(4)); Xq, Wq, mt, lf, eq = np.r_[Xq, Xs], np.r_[Wq, Ws], np.r_[mt, np.zeros(len(Ws), int)], np.r_[lf, ls], np.r_[eq, es]
        od = np.argsort(lf, kind='stable'); Xq, Wq, mt, lf, eq = Xq[od], Wq[od], mt[od], lf[od], eq[od]; o = s.ops(tr, g, Xq, Wq, lf, mt); o.el = eq; o.npc = npc; return g, tr, o
    def ends(tr, g):
        out = []
        for n, p, q in s.open: t, w = np.polynomial.legendre.leggauss(6); L_ = np.hypot(*(q - p)); z = np.linspace(0, 1, 8 * int(np.ceil(L_)) + 1); y = (z[:-1, None] + np.diff(z)[:, None] * (t + 1) / 2).ravel(); u = (q - p) / L_; e = s.ops(tr, g, p + y[:, None] * (q - p), (np.diff(z)[:, None] * w / 2).ravel() * L_, mat=np.full(len(y), -1)); out.append((e, np.array([-u[1], u[0]])))
        return out
    def dens(o, x): r = np.full(len(o.W), rho); m = o.el >= 0; r[m] = (rho0 * B.A0 / area(B.tri(x)))[o.el[m]] if solid else rho; return r
    def nodes(tr, g, x):
        o = s.ops(tr, g, wrap(x)); iv = np.argsort(o.order); V, Gd = Mo.sparse(o); return [v[iv] for v in V], [[z[iv] for z in q] for q in Gd]
    Kf_ = lambda o, a, r: float(.5 * (o.W * r) @ (o.val(a) ** 2).sum(1)); pt = bool(opt['pt']) and solid; Pt = (Nodes(B) if opt['pt'] == 2 else Points(B, h, opt['H'], opt['pm'])) if pt else None; fo = lambda o, r: np.where(o.el >= 0, 0., r) if pt else r; PV = None; kq = lambda V, a: np.stack([v @ a for v in V], 1)
    K = lambda o, a, r: Kf_(o, a, fo(o, r)) + (Pt.q(kq(PV, a), kq(PV, a)) if pt else 0.); zero = lambda o: np.zeros((len(o.W), 4, 4)); g, tr, o = space(x, 0.); n = 2 * tr.n + nU; a = np.zeros(n); a[-nU:] = wall(0.); fr = np.ones(n, bool); fr[-nU:] = False; rq = dens(o, x)
    if 'V0' in case or 'start' in case:
        u0 = np.asarray(case['start'](f.x(o.X))) if 'start' in case else f.v(__import__('cases25').start_velocity(case, f.x(o.X))); Bf, mf = o.rows(np.where(o.mat == -1, 0, 1)); S = System(o.matrix(rq, zero(o)), Bf, mf, None, free=fr); a, p = S.direct(o.tval(rq[:, None] * u0), np.zeros(len(mf)), a); S.free()
    if solid and 'moved' in case: x = np.asarray(case['moved'](X)); g, tr, o2 = space(x, 0.); o = o2; rq = dens(o, x); u0 = np.asarray(case['start'](f.x(o.X))); Bf, mf = o.rows(np.where(o.mat == -1, 0, 1)); S = System(o.matrix(rq, zero(o)), Bf, mf, None, free=fr); a, p = S.direct(o.tval(rq[:, None] * u0), np.zeros(len(mf)), a); S.free()
    if pt: PV = Pt.rows(s, tr, g, x)
    sm = Samples(B, f, X) if solid and opt['snap'] else None; SN = []
    if opt.get('dump0'): np.savez(opt['dump0'], a=a, st=np.zeros((0, 3)), stp=np.zeros((0, 3)), meta=json.dumps(dict(n=0, dt=dt, pose=list(map(float, pose)), te=0., tep=0., info={}, out=dict(E=[K(o, a, rq)]), lev=[0], nun=[], its=[], ok=True, least=1., res=0., cap=0)))
    Eel = B.energy(B.F(x)) if solid else 0.; R = {k: [] for k in 'E Ek Ee Kstar W diss Q2 half ccon ledger mass Jmin Jmax fold parea mprod gmax its its8 nun lev npc nel npt nullv nbody least x c gap res hneg secs tp stall'.split()}; R['E'].append(K(o, a, rq) + Eel); R['Ek'].append(K(o, a, rq)); R['Ee'].append(Eel); stop = 'end'
    if solid: Ap = lambda x: float(sum(.5 * np.sum(q[:, 2] * q[:, 5] - q[:, 4] * q[:, 3]) for q in poly(x))) if not lay else float(area(B.tri(x)).sum()); A00 = Ap(x)
    if solid: R['x0'] = f.x(x).tolist() if lay else None
    for k in range(steps):
        gc.collect(); ts = time.time(); t = (k + 1) * dt; ap = a if not k and not opt['k0'] else Mo.transport(s, tr, g, o, a, rho, dt, np.arange(n - nU, n), opt, info, () if opt['noends'] or not s.open else ends(tr, g)); ttr = time.time() - ts
        o0, rq0 = o, rq
        if solid: d_old = (o.W.copy(), rq.copy(), o.el.copy(), o.val(a), o.val(ap)); xold = x.copy()   # diagnostics
        if k and solid: x = xnew
        go, tro = g, tr; g, tr, on = space(x, t, tro, go); mt = np.where(go.mat(on.X) == -2, -9, go.mat(on.X)); o_ = s.ops(tro, go, on.X, mat=mt); up = np.empty((len(on.X), 2)); up[o_.order] = o_.val(ap); o = on; n = 2 * tr.n + nU; fr = np.ones(n, bool); fr[-nU:] = False; rq = dens(o, x); fl = o.mat == -1
        if solid and k and not lay:   # fluid points of the new pieces that the old outline had inside the solid; largest value read against the largest old speed
            i_ = np.flatnonzero(fl); tx = xold[B.T]; bx, by = tx.min(1), tx.max(1); hit = np.full(len(i_), -1); lb = np.zeros((len(i_), 3))
            for e_ in range(len(B.T)):
                j_ = np.flatnonzero((o.X[i_] >= bx[e_]).all(1) & (o.X[i_] <= by[e_]).all(1))
                if len(j_): q_ = np.linalg.solve(np.stack([tx[e_, 1] - tx[e_, 0], tx[e_, 2] - tx[e_, 0]], 1), (o.X[i_[j_]] - tx[e_, 0]).T).T; l_ = np.c_[1 - q_.sum(1), q_]; m_ = l_.min(1) >= 0; hit[j_[m_]] = e_; lb[j_[m_]] = l_[m_]
            m_ = hit >= 0; w_ = np.einsum('qa,qad->qd', lb[m_], (x - xold)[B.T[hit[m_]]] / dt); W_ = o.W[i_[m_]]; ul = up[i_[m_]]
            DG['swept'].append([float(W_.sum()), float(.5 * rho * W_ @ (ul ** 2).sum(1)), float(.5 * rho * W_ @ (w_ ** 2).sum(1)), float(np.sqrt((up ** 2).sum(1).max() / (d_old[4] ** 2).sum(1).max()))])
            if opt['own']: up[i_[m_]] = w_
        if solid and opt['diag']:   # the exact split T = Tcay + Tquad + Tdens, the formula F1, momentum; then the declared controls
            Wo, ro, eo, vo, vso = d_old; so = eo >= 0; sn = o.el >= 0; Jo = area(B.tri(xold)) / B.A0; Jn_ = area(B.tri(x)) / B.A0; u2o = (vo ** 2).sum(1); us2o = (vso ** 2).sum(1); u2n = (up ** 2).sum(1)
            DG['Tcay'].append(float(.5 * rho * (Wo @ us2o - Wo @ u2o))); DG['Tquad'].append(float(.5 * rho * (o.W @ u2n - Wo @ us2o))); DG['Tdens'].append(float(.5 * ((o.W * (rq - rho) * u2n)[sn].sum() - (Wo * (ro - rho) * u2o)[so].sum())))
            DG['F1'].append(float(.5 * np.bincount(eo[so], (Wo * ro * u2o)[so], len(B.T)) @ (Jo / Jn_ - 1))); DG['Atot'].append(float(o.W.sum())); DG['Pb'].append(((Wo * ro) @ vo).tolist()); DG['Praw'].append(((o.W * rq) @ up).tolist())
            DG['Tf'].append(float(.5 * rho * (o.W[~sn] @ u2n[~sn] - Wo[~so] @ u2o[~so]))); DG['Ksb'].append(float(.5 * (Wo * ro)[so] @ u2o[so]))
            if opt['ctl'] == 'sq': up[sn] *= np.sqrt(Jn_ / Jo)[o.el[sn], None]
            if opt['ctl'] == 'mat' and k:
                tn = B.tri(x)[o.el[sn]]; to = B.tri(xold)[o.el[sn]]; l = np.linalg.solve(np.stack([tn[:, 1] - tn[:, 0], tn[:, 2] - tn[:, 0]], 2), (o.X[sn] - tn[:, 0])[:, :, None])[:, :, 0]; Xp = to[:, 0] + l[:, :1] * (to[:, 1] - to[:, 0]) + l[:, 1:] * (to[:, 2] - to[:, 0])
                op_ = s.ops(tro, go, Xp, mat=np.zeros(len(Xp), int)); w_ = np.empty((len(Xp), 2)); w_[op_.order] = op_.val(a); up[sn] = w_
            DG['Pa'].append(((o.W * rq) @ up).tolist()); DG['Ts'].append(float(.5 * ((o.W * rq)[sn] @ (up[sn] ** 2).sum(1) - (Wo * ro)[so] @ u2o[so])))
        if solid and not lay:   # kinetic energy that crosses the moving edge because the lattice field and the straight edge do not move alike: dt int rho/2 |u|^2 (u - w).n
            i = B.loops[0]; A_, B_ = xold[i], np.roll(xold[i], -1, 0); wA = (x - xold)[i] / dt; wB = np.roll(wA, -1, 0); q_, qw = np.polynomial.legendre.leggauss(4); m_ = max(1, int(np.ceil(4 * (opt['Hr'] or opt['H']) / h))); z_ = ((np.arange(m_)[:, None] + (q_ + 1) / 2) / m_).ravel(); zw = np.tile(qw / 2 / m_, m_); Xe = (A_[:, None] + z_[:, None] * (B_ - A_)[:, None]).reshape(-1, 2); We = (wA[:, None] + z_[:, None] * (wB - wA)[:, None]).reshape(-1, 2); d_ = B_ - A_; Ne_ = np.repeat(np.stack([d_[:, 1], -d_[:, 0]], 1), len(z_), 0) * np.tile(zw, len(d_))[:, None]
            oe = s.ops(tro, go, Xe, mat=np.zeros(len(Xe), int)); ue = np.empty((len(Xe), 2)); ue[oe.order] = oe.val(a); un = ((ue - We) * Ne_).sum(1); DG['edge'].append(float(dt * rho / 2 * ((ue ** 2).sum(1) @ un))); DG['eun'].append(float(np.sqrt((un ** 2 / np.hypot(*Ne_.T)).sum() / (((ue * Ne_).sum(1)) ** 2 / np.hypot(*Ne_.T)).sum())))
        if pt:
            c_ = kq(PV, a); Ko = Pt.q(c_, c_); PV = Pt.rows(s, tr, g, x); ws = Pt.W
            if opt['dm']: ws = Pt.w.copy(); ws[np.random.default_rng(k).integers(len(ws))] *= 1 + opt['dm']; ws = sp.diags(ws)
            z_ = Pt.fit(PV, c_, ws); DG['proj'].append(z_[0]); DG['pmom'].append(z_[1]); DG['pres'].append(z_[2]); DG['hand'].append(Ko - (R['Ek'][-1] - Kf_(o0, a, fo(o0, rq0))))
        Bf, mf = o.rows(np.where(fl, 0, -1)); Av = o.matrix(np.zeros(len(o.W)), M.dev(np.where(fl, mu, 0.))); rqi = fo(o, rq); Mm = o.matrix(rqi, zero(o)) + (sum(v.T @ ws @ v for v in PV) if pt else 0); A0 = Mm / dt + Av; g0 = o.tval(rqi[:, None] / dt * up) + (sum(v.T @ (Pt.W @ c_[:, i]) for i, v in enumerate(PV)) / dt if pt else 0); el = s.endload(tr, g); Pv = {}
        for name, v in el.items(): pv = case.get('P_' + name, 0.); Pv[name] = pv(t) if callable(pv) else pv; g0 = g0 - Pv[name] * v
        a1 = np.zeros(n); a1[-nU:] = wall(t); Aq = sp.csr_matrix((n, n)); e8 = None
        if solid:
            V, Gd = nodes(tr, g, x); Ex0 = B.energy(B.F(x)); f0 = B.F(x); Bx = [B.D0[j] @ V[i] for i in (0, 1) for j in (0, 1)]; Dn = B.Dn(x); m = np.flatnonzero(~fl); Ne = len(B.T)
            if opt['Q'] or opt['null']:
                _, Go = Mo.sparse(o); Ig = sp.csr_matrix((o.W[m], (o.el[m], m)), (Ne, len(o.W))); Ci = [[Ig @ Go[i][j] for j in (0, 1)] for i in (0, 1)]; Gi = [[Dn[j] @ V[i] for j in (0, 1)] for i in (0, 1)]; sy = lambda Z: [Z[0][0], Z[1][1], R2 * (Z[0][1] + Z[1][0])]; Ae = sp.diags(np.asarray(Ig.sum(1)).ravel()); Aq = o.matrix(np.zeros(len(o.W)), M.dev(np.where(fl, 0., B.G * dt)))
                for C_, G_ in zip(sy(Ci), sy(Gi)): X_ = C_.T @ G_; Aq = Aq + 2 * dt * B.G * (G_.T @ (Ae @ G_) - X_ - X_.T)
                del Go
            if opt['Q']: A0 = A0 + Aq
            fe = lambda a: f0 + dt * np.stack([z @ a for z in Bx], 1); BT = sp.vstack(Bx).tocsr() * dt; dsp = lambda c: sp.csr_matrix((B.A0 / B.A0p[B.grp], (B.grp, np.arange(Ne))), (len(B.A0p), Ne)) @ sum(sp.diags(c[:, j]) @ Bx[j] for j in range(4)) * dt
            def en(a):
                q = fe(a); e = B.energy(q); return .5 * a @ (A0 @ a) - g0 @ a + e / dt, e
            def hessian(R_, q):
                H = sp.csr_matrix((n, n)); w = np.sqrt(B.A0 / dt); ds = dsp(np.stack([q[:, 3], -q[:, 2], -q[:, 1], q[:, 0]], 1))[B.grp] if B.grp is not None else None
                for r in range(R_.shape[1]): Z = sum(sp.diags(w * R_[:, r, j] * dt) @ Bx[j] for j in range(4)); Z = Z if ds is None else Z + sp.diags(w * R_[:, r, 4]) @ ds; H = H + Z.T @ Z
                return H
            q = fe(a1); e, _ = en(a1); res = 0.; hneg = 0.
            if not np.isfinite(e): stop = 'start of step %d has no finite energy' % k; break
            for it in range(int(opt['nit'])):
                gq, R_ = B.deriv(q); hneg = min(hneg, B.least); Hm = hessian(R_, q); grad = A0 @ a1 - g0 + BT.T @ (B.A0[:, None] * gq).T.ravel() / dt; S = System(A0 + Hm, Bf, mf, None, free=fr); da, p = S.direct(-grad, -(Bf @ a1), np.zeros(n)); nun = len(S.i); S.free(); res = max(res, S.res); dec = da @ ((A0 + Hm) @ da); scale = abs(e); rnd = 1e-15 * B.G * B.A0.sum() / dt; st = 1.
                if e8 is None and dec < 1e-8 * scale: e8 = it + 1
                while st > 1e-9:
                    e1, _ = en(a1 + st * da)
                    if e1 <= e - 1e-4 * st * dec + 1e-13 * scale + rnd: break
                    st /= 2
                if st <= 1e-9:
                    if dec < 1e-8 * scale: R['stall'].append([k, dec / scale]); break                      # below the frozen code's own stop, and only the solve's rounding is left
                    stop = 'no descent at step %d' % k; break
                a1 = a1 + st * da; e = e1; q = fe(a1)
                if st == 1 and dec < opt['ntol'] * scale + rnd: break
            if stop.startswith('no'): break
            u_ = np.stack([V[i] @ a1 for i in (0, 1)], 1); xnew = x + dt * u_; fn = q; Enew = B.energy(fn); dEd = float((B.A0[:, None] * B.deriv(fn, False)[0] * (fn - f0)).sum()); tri = B.tri(x); J = area(tri) / B.A0; Jn = area(B.tri(xnew)) / B.A0; gn = np.stack([np.stack([Gd[i][j] @ a1 for j in (0, 1)], 1) for i in (0, 1)], 1); Jp = Jp * np.linalg.det(np.eye(2) + dt * gn)
        else:
            S = System(A0, Bf, mf, None, free=fr); a1, p = S.direct(g0, np.zeros(len(mf)), a1); nun = len(S.i); res = S.res; S.free(); it = 0; Enew = Ex0 = dEd = 0.
        a = a1; v = o.val(a); Kn = K(o, a, rq); Ks = float(.5 * (o.W * rqi) @ (up ** 2).sum(1)) + (Ko if pt else 0.); wk = float(-dt * sum(Pv[q] * (z @ a) for q, z in el.items())); ds = float(dt * a @ (Av @ a)); q2 = float(dt * a @ (Aq @ a)) if opt['Q'] and solid else 0.; hf = float(.5 * (o.W * rqi) @ ((v - up) ** 2).sum(1)) + (Pt.q(kq(PV, a) - c_, kq(PV, a) - c_) if pt else 0.); cc = Enew - Ex0 - dEd
        ap_ = lambda k_, v_: R[k_].append(v_); [ap_(*z) for z in dict(E=Kn + Enew, Ek=Kn, Ee=Enew, Kstar=Ks, W=wk, diss=ds, Q2=q2, half=hf, ccon=cc, ledger=Kn + Enew - Ks - Ex0 + ds + q2 + hf - cc - wk, its=it + 1, its8=e8 or it + 1, nun=nun, lev=tr.K, npc=o.npc, npt=len(o.W), res=res, least=info.get('tres', 0), secs=round(time.time() - ts, 2), tp=round(ttr, 2)).items()]
        if solid:
            [ap_(*z) for z in dict(mass=float((o.W * rq)[m].sum() / M0 - 1), Jmin=float(Jn.min()), Jmax=float(Jn.max()), fold=int((Jn <= 0).sum() + (J <= 0).sum()), parea=Ap(xnew) / A00 - 1, mprod=float(((Ap(xnew) - (wn * Jp).sum()) * rho) / M0), gmax=float(dt * np.sqrt((o.grad(a) ** 2).sum((1, 2)).max())), nel=Ne, hneg=hneg, c=f.x(rho0 * B.A0 @ B.tri(xnew).mean(1) / M0).tolist(), gap=float((xnew[:, 1] if f.a == 0 else f.x(xnew)[:, 1]).min())).items()]
            if len(pts): ap_('x', f.x(np.array([l @ B.tri(xnew)[e] for e, l in bar])).tolist())
            if lay: ap_('x', [float((xnew - X)[l, 0].mean()) for l in B.loops])
            if opt['null'] and k % int(opt['null']) == 0:
                bad = np.zeros(tr.n, bool); touch = np.zeros(tr.n, bool)
                for z in range(len(o.gl)): d = o.D[o.dp[z]:o.dp[z + 1]]; (bad if fl[o.gp[z]:o.gp[z + 1]].any() else touch)[d] = True
                j = np.flatnonzero(touch & ~bad); j = np.r_[j, j + tr.n]; Kd = hessian(R_, fn)[j][:, j].toarray(); Qd = Aq.tocsr()[j][:, j].toarray(); d = 1 / np.sqrt(np.diag(Kd + Qd)); e2 = np.linalg.eigvalsh((Kd + Qd) * np.outer(d, d)); e1 = np.linalg.eigvalsh(Kd * np.outer(d, d)); ap_('nullv', [len(j), int((e1 <= 1e-10 * e2[-1]).sum()), int((e2 <= 1e-10 * e2[-1]).sum()), float(e2[0] / e2[-1])])
        if sm and abs(t / opt['snap'] - round(t / opt['snap'])) < 1e-6: SN.append(dict(t=t, **sm.read(s, tr, g, a, x, xnew)))
        if opt.get('log') and k % int(opt['log']) == 0: print(k, 'E %.6f dE %.1e dE(solve) %.1e' % (R['E'][-1], R['E'][-1] - R['E'][-2], Kn + Enew - Ks - Ex0 - wk), 'led %.0e' % R['ledger'][-1], *(['mass %.0e J %.2f %.2f area %.1e prod %.1e' % (R['mass'][-1], Jn.min(), Jn.max(), R['parea'][-1], R['mprod'][-1])] if solid else []), 'its', it + 1, e8, 'n', nun, 'npc', o.npc, 'pts', len(o.W), R['nullv'][-1:], 'res %.0e' % res, R['secs'][-1], flush=True)
        if opt['budget'] and time.time() - t0 > opt['budget']: stop = 'time'; break
    import resource
    if opt.get('save'): np.savez(opt['save'], a=a, x=x if not solid else xnew)
    keep = {k: v for k, v in opt.items() if isinstance(v, (int, float, str))}; return dict(opt=keep, pose=list(map(float, pose)), dt=dt, stop=stop, steps=len(R['E']) - 1, points=len(x), seconds=round(time.time() - t0, 1), peak_GB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2), **{k: v for k, v in R.items() if v}, **{k: v for k, v in DG.items() if v}, **(dict(npt_s=len(Pt.w)) if pt else {}), snaps=SN)
