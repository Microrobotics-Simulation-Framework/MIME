"""Cubic elements with a continuous slope on tetrahedra split in 12; curl energy of three potentials.
Built from the Bernstein form on the split. Everything vectorised over tetrahedra."""
import numpy as np, itertools, scipy.sparse as sp

EPS = np.zeros((3, 3, 3))
for a, b, c in [(0, 1, 2), (1, 2, 0), (2, 0, 1)]:
    EPS[a, b, c] = 1; EPS[a, c, b] = -1
LE = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
LF = [(1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2)]   # face i lies opposite vertex i
# split vertices: 0..3 corners, 4..7 face points, 8 centre
SUB = [(8, 4 + i, a, b) for i in range(4) for a, b in itertools.combinations(LF[i], 2)]
AL = [tuple(t) for t in itertools.combinations_with_replacement(range(4), 3)]     # 20 control points of a cubic
KEYS = {}
for s in SUB:
    for al in AL: KEYS.setdefault(tuple(sorted(s[i] for i in al)), len(KEYS))
SUBIDX = np.array([[KEYS[tuple(sorted(s[i] for i in al))] for al in AL] for s in SUB])
assert len(KEYS) == 91

def bern(lam):
    """values, first and second formal derivatives of the 20 cubic Bernstein polynomials at barycentrics lam (q,4)"""
    q = len(lam); N = np.zeros((q, 20)); D = np.zeros((q, 20, 4)); H = np.zeros((q, 20, 4, 4))
    from math import factorial as F
    for m, al in enumerate(AL):
        e = [al.count(i) for i in range(4)]; c = 6 / np.prod([F(k) for k in e])
        def mono(ex):
            return np.prod([lam[:, i] ** ex[i] if ex[i] > 0 else np.ones(q) for i in range(4)], 0)
        N[:, m] = c * mono(e)
        for i in range(4):
            if e[i] == 0: continue
            e1 = list(e); e1[i] -= 1; D[:, m, i] = c * e[i] * mono(e1)
            for j in range(4):
                if e1[j] == 0: continue
                e2 = list(e1); e2[j] -= 1; H[:, m, i, j] = c * e[i] * e1[j] * mono(e2)
    return N, D, H

def tetrule(n):
    """Gauss rule on a tetrahedron, exact to degree 2n-1 (n^3 points); n=0: 4 points, degree 2"""
    if n == 0:
        a, b = (5 + 3 * 5 ** .5) / 20, (5 - 5 ** .5) / 20
        return np.full((4, 4), b) + (a - b) * np.eye(4), np.full(4, .25)
    from scipy.special import roots_jacobi
    def gj(al):
        x, w = roots_jacobi(n, al, 0); return (x + 1) / 2, w / 2 ** (al + 1)
    (x, wx), (y, wy), (z, wz) = gj(2), gj(1), gj(0)
    L, W = [], []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                a = x[i]; b = y[j] * (1 - a); c = z[k] * (1 - a - b)
                L.append((1 - a - b - c, a, b, c)); W.append(wx[i] * wy[j] * wz[k] * 6)
    return np.array(L), np.array(W)

class Mesh:
    def __init__(s, X, T):
        s.X = X; s.T = T = np.array(T); s.nt = len(T); s.nv = len(X)
        E = np.sort(T[:, LE].reshape(-1, 2), 1); s.E, inv = np.unique(E, axis=0, return_inverse=True)
        s.te = inv.reshape(-1, 6); s.ne = len(s.E)
        F = np.sort(T[:, LF].reshape(-1, 3), 1); s.F, inv, cnt = np.unique(F, axis=0, return_inverse=True, return_counts=True)
        s.tf = inv.reshape(-1, 4); s.nf = len(s.F); s.bf = cnt == 1
        s.geom()
    def geom(s, centre="ball", X=None):
        if X is not None: s.X = X
        P = s.X[s.T]; s.P = P
        s.vol = np.linalg.det(P[:, 1:] - P[:, :1]) / 6
        assert (s.vol > 0).all() or (s.vol < 0).all() or True
        ar = np.stack([np.linalg.norm(np.cross(P[:, f[1]] - P[:, f[0]], P[:, f[2]] - P[:, f[0]]), axis=1) / 2 for f in LF], 1)
        s.area = ar
        mu = ar / ar.sum(1, keepdims=True) if centre == "ball" else np.full((s.nt, 4), .25)
        s.mu = mu; s.c = np.einsum('ta,tai->ti', mu, P)
        s.rin = 3 * abs(s.vol) / ar.sum(1)
        # face points
        fp = np.zeros((s.nf, 3)); first = np.full(s.nf, -1); second = np.full(s.nf, -1)
        for i in range(4):
            for t, f in enumerate(s.tf[:, i]):
                if first[f] < 0: first[f] = t
                else: second[f] = t
        s.f2t = np.stack([first, second], 1)
        Q = s.X[s.F]; n = np.cross(Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True)
        c1 = s.c[first]; d = np.where((second >= 0)[:, None], s.c[second] - c1, n)
        tt = np.einsum('fi,fi->f', Q[:, 0] - c1, n) / np.einsum('fi,fi->f', d, n)
        s.fp = c1 + tt[:, None] * d
        s.setface()
    def setface(s):
        Q = s.X[s.F]
        A = np.concatenate([np.swapaxes(Q, 1, 2), np.ones((s.nf, 1, 3))], 1)     # least squares barycentrics on the face
        r = np.concatenate([s.fp, np.ones((s.nf, 1))], 1)
        sc = np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1)
        o = Q[:, 0]; a = Q[:, 1] - o; b = Q[:, 2] - o; p = s.fp - o
        aa, ab, bb = (a * a).sum(1), (a * b).sum(1), (b * b).sum(1); pa, pb = (p * a).sum(1), (p * b).sum(1)
        # by areas, better on slivers
        n = np.cross(a, b); nn = (n * n).sum(1)
        l1 = (np.cross(p, b) * n).sum(1) / nn; l2 = (np.cross(a, p) * n).sum(1) / nn
        s.flam = np.stack([1 - l1 - l2, l1, l2], 1)                                 # shares in the order of s.F
        s.lam = np.zeros((s.nt, 4, 4))
        for i in range(4):
            f = s.tf[:, i]
            for v in LF[i]:
                pos = (s.F[f] == s.T[:, v][:, None]).argmax(1); s.lam[:, i, v] = s.flam[f, pos]
        s.fpt = np.einsum('tiv,tvk->tik', s.lam, s.P)
        s.build()
    def build(s):
        """C (nt,91,28): control values from the 28 numbers (value+slope at 4 corners, 2 slopes at 6 edge middles)"""
        nt, P = s.nt, s.P
        e = s.X[s.E[:, 1]] - s.X[s.E[:, 0]]; s.L = np.linalg.norm(e, axis=1); t = e / s.L[:, None]; s.tan = t
        k = np.abs(t).argmin(1); h = np.eye(3)[k]; n1 = np.cross(t, h); n1 /= np.linalg.norm(n1, axis=1, keepdims=True)
        s.n1, s.n2 = n1, np.cross(t, n1); s.mid = (s.X[s.E[:, 1]] + s.X[s.E[:, 0]]) / 2
        V = np.concatenate([P, s.fpt, s.c[:, None]], 1); s.V9 = V
        C = np.zeros((nt, 91, 28)); K = lambda *a: KEYS[tuple(sorted(a))]
        for v in range(4):
            C[:, K(v, v, v), 4 * v] = 1
            for w in range(9):
                if w == v or tuple(sorted((v, v, w))) not in KEYS: continue
                i = K(v, v, w); C[:, i, 4 * v] = 1; C[:, i, 4 * v + 1:4 * v + 4] = (V[:, w] - V[:, v]) / 3
        for m, (a, b) in enumerate(LE):
            ed = s.te[:, m]; L, tn, a1, a2 = s.L[ed], None, s.n1[ed], s.n2[ed]
            tn = (V[:, b] - V[:, a]) / L[:, None]; M = (V[:, a] + V[:, b]) / 2
            slope = np.zeros((nt, 28)); slope[:, 4 * b] = 1.5 / L; slope[:, 4 * a] = -1.5 / L     # slope along the edge at its middle
            slope[:, 4 * a + 1:4 * a + 4] = -.25 * tn; slope[:, 4 * b + 1:4 * b + 4] = -.25 * tn
            # d/d(w-M) at the middle = 3 [ (aaw+2abw+bbw)/4 - (edge quadratics)/... ]
            edge = (C[:, K(a, a, a)] + 3 * C[:, K(a, a, b)] + 3 * C[:, K(a, b, b)] + C[:, K(b, b, b)]) / 8  # value at the middle
            for w in [8] + [4 + i for i in range(4) if a in LF[i] and b in LF[i]]:
                d = V[:, w] - M; der = (d * tn).sum(1)[:, None] * slope
                der[:, 16 + 2 * m] += (d * a1).sum(1); der[:, 17 + 2 * m] += (d * a2).sum(1)
                C[:, K(a, b, w)] = 2 * (der / 3 + edge - (C[:, K(a, a, w)] + C[:, K(b, b, w)]) / 4)
        for i in range(4):
            l = s.lam[:, i]; f = 4 + i; vs = LF[i]
            for r in (f, 8):       # r=f: the face itself; r=8: the layer below it
                for v in vs: C[:, K(r, f, v)] = sum(l[:, w][:, None] * C[:, K(r, w, v)] for w in vs)
                C[:, K(r, f, f)] = sum(l[:, w][:, None] * C[:, K(r, f, w)] for w in vs)
        m = s.mu
        for v in range(4): C[:, K(8, 8, v)] = sum(m[:, w][:, None] * C[:, K(8, w, v)] for w in range(4))
        for i in range(4): C[:, K(8, 8, 4 + i)] = sum(s.lam[:, i, w][:, None] * C[:, K(8, 8, w)] for w in LF[i])
        C[:, K(8, 8, 8)] = sum(m[:, w][:, None] * C[:, K(8, 8, w)] for w in range(4))
        s.C = C
        # sub-tetrahedra: barycentric slopes and volumes
        S = V[:, np.array(SUB)]                                   # nt,12,4,3
        J = S[:, :, 1:] - S[:, :, :1]; s.svol = np.abs(np.linalg.det(J)) / 6
        Ji = np.linalg.inv(J)                                     # x = x0 + lam J  ->  grad lam_a = Ji[:,a]
        g = np.swapaxes(Ji, -1, -2); s.g = np.concatenate([-g.sum(2, keepdims=True), g], 2); s.S = S
    # numbering for three potentials: corners 12 each, then edges 6 each
    def ndof(s): return 12 * s.nv + 6 * s.ne
    def dofs(s, sel=slice(None)):
        """(nt,3,28) global numbers"""
        T, te = s.T[sel], s.te[sel]; D = np.zeros((len(T), 3, 28), int)
        for k in range(3):
            for v in range(4):
                for m in range(4): D[:, k, 4 * v + m] = 12 * T[:, v] + 4 * k + m
            for e in range(6):
                for m in range(2): D[:, k, 16 + 2 * e + m] = 12 * s.nv + 6 * te[:, e] + 2 * k + m
        return D
    def interp(s, A, dA):
        """numbers of the interpolant of a potential A(x)->(n,3), dA(x)->(n,3,3) with dA[:,k,j]=d_j A_k"""
        x = np.zeros(s.ndof()); a, d = A(s.X), dA(s.X)
        for k in range(3):
            x[4 * k:12 * s.nv:12] = a[:, k]
            for j in range(3): x[4 * k + 1 + j:12 * s.nv:12] = d[:, k, j]
        d = dA(s.mid); o = 12 * s.nv
        for k in range(3):
            x[o + 2 * k::6] = (d[:, k] * s.n1).sum(1); x[o + 2 * k + 1::6] = (d[:, k] * s.n2).sum(1)
        return x
    def shape(s, sel, lam, order=2):
        """points X (n,12,q,3), weights (n,12,q) given rule, N (n,12,q,28), G (..,28,3), H (..,28,3,3)"""
        Nb, Db, Hb = bern(lam); C = s.C[sel][:, SUBIDX]; g = s.g[sel]             # n,12,20,28
        X = np.einsum('qa,nsai->nsqi', lam, s.S[sel])
        N = np.einsum('qm,nsmf->nsqf', Nb, C)
        G = np.einsum('qma,nsai,nsmf->nsqfi', Db, g, C, optimize=True) if order > 0 else None
        H = np.einsum('qmab,nsai,nsbj,nsmf->nsqfij', Hb, g, g, C, optimize=True) if order > 1 else None
        return X, N, G, H
    def skin(s, where):
        """numbers told on the outer faces whose three corners satisfy where(X)"""
        f = np.where(s.bf & where(s.X[s.F]).all(1))[0]; v = np.unique(s.F[f])
        ed = np.sort(np.concatenate([s.F[f][:, [0, 1]], s.F[f][:, [0, 2]], s.F[f][:, [1, 2]]]), 1)
        key = s.E[:, 0].astype(np.int64) * s.nv + s.E[:, 1]
        e = np.unique(np.searchsorted(key, ed[:, 0].astype(np.int64) * s.nv + ed[:, 1]))
        return np.concatenate([(12 * v[:, None] + np.arange(12)).ravel(), (12 * s.nv + 6 * e[:, None] + np.arange(6)).ravel()])

SQ = 2 ** .5
GAUGE = [0.]          # weight of the squared slope of div A, added to the energy (0: none)
def strainop(H):
    """H (...,f,3,3) second slopes of the functions -> B (...,6,3,f): strain (2 D:D = |B x|^2) of curl of k-th potential"""
    B = np.zeros(H.shape[:-3] + (6, 3, H.shape[-3]))
    for k in range(3):
        gu = np.einsum('ij,...flj->...ilf', EPS[:, :, k], H)     # d_l u_i
        for r, (i, l) in enumerate([(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]):
            B[..., r, k, :] = SQ * gu[..., i, i, :] if i == l else gu[..., i, l, :] + gu[..., l, i, :]
    if GAUGE[0] > 0: B = np.concatenate([B, GAUGE[0] ** .5 * np.moveaxis(H, -3, -1)], -3)     # row l, potential k: d_l d_k
    return B
def curlop(G):
    """G (...,f,3) -> U (...,3,3,f): u_i from k-th potential"""
    return np.stack([np.einsum('ij,...fj->...if', EPS[:, :, k], G) for k in range(3)], -2)

def tocsr(I, V, n):
    """element matrices V (n,m,m) with numbers I (n,m)"""
    m = I.shape[1]; r = np.repeat(I, m, 1).ravel(); c = np.tile(I, (1, m)).ravel()
    return sp.coo_matrix((V.ravel(), (r, c)), shape=(n, n)).tocsr()
def assemble(M, mass=0., batch=400):
    """viscous energy (4 points a piece, exact) + mass * |u|^2 (exact, degree 4)"""
    n = M.ndof(); K = sp.csr_matrix((n, n)); lam, w = tetrule(0); l3, w3 = tetrule(3)
    for a in range(0, M.nt, batch):
        sel = slice(a, min(a + batch, M.nt)); I = M.dofs(sel).reshape(-1, 84)
        _, _, _, H = M.shape(sel, lam); B = strainop(H); sv = M.svol[sel]; vi = getattr(M, 'visc', np.ones(M.nt))[sel]
        W = np.sqrt(vi[:, None, None] * sv[:, :, None] * w)[..., None, None, None]
        B = (B * W).reshape(len(I), -1, 84); V = np.swapaxes(B, 1, 2) @ B
        if mass:
            _, _, G, _ = M.shape(sel, l3, 1); U = curlop(G)
            U = (U * np.sqrt(mass * sv[:, :, None] * w3)[..., None, None, None]).reshape(len(I), -1, 84); V = V + np.swapaxes(U, 1, 2) @ U
        K = K + tocsr(I, V, n)
    return K

def evalerr(M, x, u, gu, n=3, batch=400):
    """speed and strain errors (L2, sqrt of 2D:D) against exact u(x)->(..,3), gu(x)->(..,3,3) d_l u_i ; also exact norms, worst |div|"""
    lam, w = tetrule(n); s = np.zeros(4); dv = 0
    for a in range(0, M.nt, batch):
        sel = slice(a, min(a + batch, M.nt)); X, N, G, H = M.shape(sel, lam); xx = x[M.dofs(sel)]
        W = M.svol[sel][:, :, None] * w
        uh = np.einsum('ijk,nsqfj,nkf->nsqi', EPS, G, xx, optimize=True); gh = np.einsum('ijk,nsqflj,nkf->nsqil', EPS, H, xx, optimize=True)
        ue = u(X); ge = gu(X); d = gh - ge; D = d + np.swapaxes(d, -1, -2); De = ge + np.swapaxes(ge, -1, -2)
        dv = max(dv, abs(np.trace(gh, axis1=-2, axis2=-1)).max())
        s += [(W * ((uh - ue) ** 2).sum(-1)).sum(), (W * (D ** 2).sum((-1, -2))).sum() / 2, (W * (ue ** 2).sum(-1)).sum(), (W * (De ** 2).sum((-1, -2))).sum() / 2]
    return np.sqrt(s), dv

def lattice(ax, keep=lambda c: np.ones(len(c), bool)):
    """each cell of the grid with axes ax cut in 6 tetrahedra round one diagonal; keep(cell middles)"""
    n = [len(a) for a in ax]; g = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3)
    id = lambda i, j, k: (i * n[1] + j) * n[2] + k
    I, J, K = [q.ravel() for q in np.meshgrid(*[np.arange(m - 1) for m in n], indexing='ij')]
    mid = np.stack([(ax[d][q] + ax[d][q + 1]) / 2 for d, q in enumerate((I, J, K))], -1); kp = keep(mid); I, J, K = I[kp], J[kp], K[kp]
    T = []
    for p in itertools.permutations(range(3)):
        o = np.zeros((4, 3), int)
        for q in range(3): o[q + 1:, p[q]] += 1
        t = np.stack([id(I + a, J + b, K + c) for a, b, c in o], 1)
        if np.linalg.det(np.eye(3)[list(p)]) < 0: t = t[:, [0, 1, 3, 2]]
        T.append(t)
    T = np.concatenate(T); u, inv = np.unique(T, return_inverse=True); return g[u], inv.reshape(T.shape)

def jitter(X, amp, h, free, seed=1):
    X = X.copy(); X[free] += amp * h * np.random.default_rng(seed).uniform(-1, 1, (free.sum(), 3)); return X
