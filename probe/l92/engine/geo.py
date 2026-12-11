"""tl81 geometry: duct M, reshaped R (bilinear rim faces, triangulated), exact clipping (tets, polygons), positive rules,
Q2 polynomial moment tables. No engine forms here; the engine supplies R's Block and the Q2 shape functions."""
import numpy as np
import numpy.polynomial.legendre as npl

GL3x, GL3w = npl.leggauss(3)


def gl01(n):
    x, w = npl.leggauss(n); return (x + 1) / 2, w / 2


def tet_rule(n=8):
    """positive Duffy-collapsed Gauss rule on the unit tet (weights sum 1/6); exact to total degree 2n - 3 at least"""
    u, wu = gl01(n)
    U, V, W = np.meshgrid(u, u, u, indexing='ij'); WU, WV, WW = np.meshgrid(wu, wu, wu, indexing='ij')
    U, V, W = U.ravel(), V.ravel(), W.ravel()
    P = np.stack([U, V * (1 - U), W * (1 - U) * (1 - V)], 1)
    w = (WU * WV * WW).ravel() * (1 - U) ** 2 * (1 - V)
    return P, w


def tri_rule(n=5):
    """positive Duffy rule on the unit triangle (weights sum 1/2); exact to degree 2n - 2 at least"""
    u, wu = gl01(n); U, V = np.meshgrid(u, u, indexing='ij'); WU, WV = np.meshgrid(wu, wu, indexing='ij')
    U, V = U.ravel(), V.ravel()
    return np.stack([U, V * (1 - U)], 1), (WU * WV).ravel() * (1 - U)


TETP, TETW = tet_rule(8)
TRIP, TRIW = tri_rule(5)
_NUMPY_TABLES = (TETP, TETW, TRIP, TRIW)


def set_quad(kind='ext'):
    """eng83 (F0, 10 Dec): the Duffy tables. 'ext' (the build): computed in 40 digits and rounded once (quad_tables.json; numpy's
    leggauss(8) weights are up to 58 ulp off, the tet table 202 ulp). 'numpy': the round-1 tables, the arm the records reproduce
    under. tets_rule and poly_rule read the tables at call time."""
    global TETP, TETW, TRIP, TRIW
    if kind == 'numpy':
        TETP, TETW, TRIP, TRIW = _NUMPY_TABLES
    else:
        import json as _j, os as _o
        T = _j.load(open(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)), 'quad_tables.json')))
        TETP, TETW, TRIP, TRIW = (np.array(T[k], float) for k in ('TETP', 'TETW', 'TRIP', 'TRIW'))
    return kind


QUAD = set_quad('ext')
KUHN = [(0, 1, 3, 7), (0, 1, 5, 7), (0, 2, 3, 7), (0, 2, 6, 7), (0, 4, 5, 7), (0, 4, 6, 7)]   # box corners by bits (x 1, y 2, z 4)


def box_tets(lo, hi):
    C = np.array([[lo[0] if not (b & 1) else hi[0], lo[1] if not (b & 2) else hi[1], lo[2] if not (b & 4) else hi[2]] for b in range(8)])
    return [C[list(t)] for t in KUHN]


def clip_tets(tets, n, h, side=None):
    """keep n.x <= h of each tet; exact case split (1 / 3 tets). side(T, n, h): the vertices' signed values (r2t: the tetrahedral
    M passes mtet.side, one elementwise expression per point; None keeps T @ n - h)"""
    out = []
    for T in tets:
        s = (T @ n - h) if side is None else side(T, n, h); ins = s <= 0; k = int(ins.sum())
        if k == 4:
            out.append(T); continue
        if k == 0:
            continue
        I = np.nonzero(ins)[0]; O = np.nonzero(~ins)[0]
        X = lambda a, b: T[a] + (s[a] / (s[a] - s[b])) * (T[b] - T[a])
        if k == 1:
            a = I[0]; out.append(np.array([T[a], X(a, O[0]), X(a, O[1]), X(a, O[2])]))
        elif k == 3:
            o = O[0]; a, b, c = I; A = (T[a], T[b], T[c]); B = (X(a, o), X(b, o), X(c, o))
            out += [np.array([A[0], A[1], A[2], B[2]]), np.array([A[0], A[1], B[1], B[2]]), np.array([A[0], B[0], B[1], B[2]])]
        else:
            a, b = I; c, d = O; A = (T[a], X(a, c), X(a, d)); B = (T[b], X(b, c), X(b, d))
            out += [np.array([A[0], A[1], A[2], B[2]]), np.array([A[0], A[1], B[1], B[2]]), np.array([A[0], B[0], B[1], B[2]])]
    return out


def clip_poly(P, n, h):
    """Sutherland-Hodgman: keep n.x <= h of a planar convex polygon (k, 3)"""
    if len(P) == 0:
        return P
    s = P @ n - h; out = []
    for a in range(len(P)):
        b = (a + 1) % len(P)
        if s[a] <= 0:
            out.append(P[a])
        if (s[a] < 0 < s[b]) or (s[b] < 0 < s[a]):
            out.append(P[a] + (s[a] / (s[a] - s[b])) * (P[b] - P[a]))
    return np.array(out) if len(out) >= 3 else np.zeros((0, 3))


def poly_rule(P):
    """points and area weights on a planar convex polygon (fan of positive Duffy triangles)"""
    X, W = [], []
    for k in range(1, len(P) - 1):
        e1, e2 = P[k] - P[0], P[k + 1] - P[0]; A2 = np.linalg.norm(np.cross(e1, e2))
        if A2 <= 0:
            continue
        X.append(P[0] + TRIP[:, :1] * e1 + TRIP[:, 1:] * e2); W.append(TRIW * A2)
    if not X:
        return np.zeros((0, 3)), np.zeros(0)
    return np.vstack(X), np.concatenate(W)


def tets_rule(tets):
    if not tets:
        return np.zeros((0, 3)), np.zeros(0)
    T = np.array(tets); J = T[:, 1:] - T[:, :1]                      # (t, 3, 3) rows = edges
    det = np.abs(np.linalg.det(J))
    X = T[:, None, 0] + np.einsum('pk,tkd->tpd', TETP, J)
    return X.reshape(-1, 3), (det[:, None] * TETW[None]).ravel()


# ---------------------------------------------------------------- Q2 / Q1 1-D families as power coefficients (t^0..t^2)
V1 = np.array([[0, -0.5, 0.5], [1, 0, -1], [0, 0.5, 0.5]], float)
D1 = np.array([[-0.5, 1, 0], [0, -2, 0], [0.5, 1, 0]], float)
L1 = np.array([[0.5, -0.5, 0], [0.5, 0.5, 0]], float)
ONE = np.array([[1.0, 0, 0]])


def ptab(F, G):
    """(nf, ng, 5): power coefficients of F_i G_j"""
    return np.array([[np.convolve(f, g)[:5] for g in G] for f in F])


def tens(TA, TB, mu):
    """sum_{abc} prod over axes of pair tables against moments mu (5,5,5): result (na, nb) in shape27-style tensor order"""
    tx, ty, tz = TA
    R = np.einsum('ijx,kly,mnz,xyz->ikmjln', tx, ty, tz, mu)
    na = tx.shape[0] * ty.shape[0] * tz.shape[0]; nb = tx.shape[1] * ty.shape[1] * tz.shape[1]
    return R.reshape(na, nb)


def fam(k, which):
    return [(D1 if ax == k else V1) for ax in range(3)] if which == 'grad' else [V1, V1, V1]


def cell_tables(mu, h):
    """exact integrals over a region with reference moments mu (5,5,5) in a box cell of sizes h:
    I[k][l] (27x27) = int d_k N_a d_l N_b; Mm (27x27) = int N_a N_b; g (27, 3) = int d_k N_a; BQ (8, 27, 3) = int L_j d_k N_a"""
    s = 2.0 / np.asarray(h, float)
    I = [[None] * 3 for _ in range(3)]
    for k in range(3):
        for l in range(3):
            I[k][l] = tens([ptab(fam(k, 'grad')[ax], fam(l, 'grad')[ax]) for ax in range(3)], None, mu) * s[k] * s[l]
    Mm = tens([ptab(V1, V1)] * 3, None, mu)
    g = np.stack([tens([ptab(fam(k, 'grad')[ax], ONE) for ax in range(3)], None, mu)[:, 0] * s[k] for k in range(3)], 1)
    BQ = np.stack([tens([ptab(L1, fam(k, 'grad')[ax]) for ax in range(3)], None, mu) * s[k] for k in range(3)], 2)
    return I, Mm, g, BQ


def tens_fix(TA, _, mu):
    return tens(TA, None, mu)


MOMENTS = ['pairwise']


def set_moments(kind='pairwise'):
    """eng84 (F0, 10 Dec): how Geo contracts a cut cell's exact moments (80 % of a build by the profile). 'pairwise' (the build):
    the powers by repeated products, w Px Py by broadcasting, then one matmul against Pz. 'einsum' (the record's path): powers by
    np.power, one four-operand einsum. Same sums in a different order: they differ at rounding. The repro drivers select 'einsum'."""
    if kind not in ('pairwise', 'einsum'):
        raise ValueError('moments %r: pairwise or einsum' % (kind,))
    MOMENTS[0] = kind; return kind


def mono(xi):
    """(n, 3) reference coords -> powers (n, 3, 5)"""
    if MOMENTS[0] == 'einsum':
        return xi[:, :, None] ** np.arange(5)[None, None, :]
    P = np.empty(xi.shape + (5,)); P[..., 0] = 1.0; P[..., 1] = xi; P[..., 2] = xi * xi; P[..., 3] = P[..., 2] * xi; P[..., 4] = P[..., 2] * P[..., 2]
    return P


def moments(X, w, lo, h):
    xi = 2 * (X - lo) / h - 1; P = mono(xi)
    if MOMENTS[0] == 'einsum':
        return np.einsum('p,pa,pb,pc->abc', w, P[:, 0], P[:, 1], P[:, 2])
    A = (w[:, None] * P[:, 0])[:, :, None] * P[:, 1][:, None, :]
    return (A.reshape(len(w), 25).T @ P[:, 2]).reshape(5, 5, 5)


def box_moments(h):
    m = np.array([2.0, 0, 2 / 3, 0, 2 / 5])
    return np.einsum('a,b,c->abc', m, m, m) * np.prod(h) / 8


class Duct:
    """M: Cartesian Q2 on [xe] x [-a, a]^2 (ny cells a side), closed walls; shape27 node order 9a + 3b + c (x, y, z)"""

    def __init__(self, xe, a=2.5, ny=8):
        self.xe = np.asarray(xe, float); self.ye = np.linspace(-a, a, ny + 1); self.ze = self.ye.copy()
        mids = lambda e: np.r_[np.ravel(np.c_[e[:-1], 0.5 * (e[:-1] + e[1:])]), e[-1]]
        self.xn, self.yn, self.zn = mids(self.xe), mids(self.ye), mids(self.ze)
        nx, ny_, nz = len(self.xn), len(self.yn), len(self.zn); self.dims = (nx, ny_, nz)
        I, J, K = np.meshgrid(np.arange(nx), np.arange(ny_), np.arange(nz), indexing='ij')
        self.X = np.stack([self.xn[I], self.yn[J], self.zn[K]], -1).reshape(-1, 3)
        nid = lambda i, j, k: (i * ny_ + j) * nz + k
        self.nc = (len(self.xe) - 1, ny, ny)
        cx, cy, cz = np.meshgrid(*[np.arange(n) for n in self.nc], indexing='ij'); cx, cy, cz = cx.ravel(), cy.ravel(), cz.ravel()
        A, B, C = np.meshgrid(np.arange(3), np.arange(3), np.arange(3), indexing='ij')
        self.vn = nid(2 * cx[:, None] + A.ravel()[None], 2 * cy[:, None] + B.ravel()[None], 2 * cz[:, None] + C.ravel()[None])
        self.lo = np.stack([self.xe[cx], self.ye[cy], self.ze[cz]], 1); self.hi = np.stack([self.xe[cx + 1], self.ye[cy + 1], self.ze[cz + 1]], 1)
        self.wall = ((I == 0) | (I == nx - 1) | (J == 0) | (J == ny_ - 1) | (K == 0) | (K == nz - 1)).ravel()
        self.cidx = lambda i, j, k: (i * ny + j) * ny + k
        corner = self.vn[:, [0, 2, 6, 8, 18, 20, 24, 26]]
        self.qn, inv = np.unique(corner, return_inverse=True); self.pn = inv.reshape(corner.shape); self.npv = len(self.qn)
        self.ne = len(self.vn); self.nn = len(self.X)

    def locate(self, P):
        ci = [np.clip(np.searchsorted(e, P[:, d], 'right') - 1, 0, len(e) - 2) for d, e in enumerate((self.xe, self.ye, self.ze))]
        cell = self.cidx(ci[0], ci[1], ci[2])
        xi = 2 * (P - self.lo[cell]) / (self.hi[cell] - self.lo[cell]) - 1
        return cell, xi


def reshape_R(B, Kf):
    """R's free layers with bilinear rim faces: rim mid-edge nodes at chord midpoints, centre nodes at the corners' mean, blended
    radially to the sphere at the skin (beta = (r - 1) / (rI - 1)). Returns positions for every R node with lay <= 2 Kf."""
    c = B.cen; gb = B.gb; nl = 2 * Kf
    Xr0 = B.X[gb[:, nl]]; rI = np.linalg.norm(Xr0 - c, axis=1)
    Xbil = Xr0.copy()
    Xbil[B.mid_n] = 0.5 * (Xr0[B.mid_c[:, 0]] + Xr0[B.mid_c[:, 1]])
    Xbil[B.cen_n] = Xr0[B.cen_c].mean(1)
    Pb = (Xbil - c) / rI[:, None]
    X = B.X.copy()
    for l in range(nl + 1):
        ids = gb[:, l]; r = np.linalg.norm(B.X[ids] - c, axis=1); beta = (r - 1) / (rI - 1)
        X[ids] = c + r[:, None] * (B.bn + beta[:, None] * (Pb - B.bn))
    return X, float(np.abs(Xbil - Xr0).max())
