"""gs.py: a start and a multiplier read by one scalar solve over the leaves.
Unknowns: OWN of a leaf (support in that leaf, no entry in any mean row) and the rest (SH). d = diagonal of K. C = diag(1/d) B0' on SH, S = B0 C (one row and column a leaf).
T g: lam = S^-1 g0 (one leaf of each joined set left out, the one with the largest diagonal of S in raw rows); v = C lam; then each leaf's own functions meet its rows 1..3 with least energy.
All in the scaled rows of the system (each leaf's rows times a lower triangular 4 x 4 block; there the diagonal of S is 1 and the constant of a set has the entries 1 / M_00). No tolerance and no test anywhere."""
import numpy as np, scipy.sparse as sp, scipy.linalg as sla, scipy.sparse.csgraph as cg
from scipy.sparse.linalg import splu
from numba import njit

@njit(cache=False)
def ldl(ip, ix, v, d, X):
    """X <- (L D L')^-1 X, L unit lower by columns (the diagonal first or anywhere)"""
    n, m = X.shape
    for j in range(n):
        for k in range(ip[j], ip[j + 1]):
            i = ix[k]
            if i > j:
                for t in range(m): X[i, t] -= v[k] * X[j, t]
    for j in range(n):
        for t in range(m): X[j, t] /= d[j]
    for j in range(n - 1, -1, -1):
        for k in range(ip[j], ip[j + 1]):
            i = ix[k]
            if i > j:
                for t in range(m): X[j, t] -= v[k] * X[i, t]

class Factor:
    """sparse factor L D L' in a least-degree order, no pivoting for size. bad: a pivot that is not positive, or an order that is not symmetric"""
    def __init__(s, A):
        s.n = A.shape[0]; f = splu(A.tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0., options=dict(SymmetricMode=True, Equil=False)); s.q = np.argsort(f.perm_c); L = f.L.tocsc()
        s.d = f.U.diagonal(); s.ip, s.ix, s.v = L.indptr.astype(np.int64), L.indices.astype(np.int64), L.data.copy(); s.same = bool((f.perm_r == f.perm_c).all()); s.bad = bool(not s.same or not (s.d > 0).all()); s.nnz = int(L.nnz); s.least = float(s.d.min()); s.nnzA = int((A.nnz + s.n) // 2)
        g = np.random.default_rng(1).standard_normal((s.n, 1)); x = g
        for _ in range(8): x = s.solve(x / np.linalg.norm(x))
        lo = np.linalg.norm(x); y = g
        for _ in range(30): y = A @ (y / np.linalg.norm(y))
        s.cond = float(lo * np.linalg.norm(y))
    def solve(s, b):
        x = np.ascontiguousarray(b[s.q]); ldl(s.ip, s.ix, s.v, s.d, x); y = np.empty_like(x); y[s.q] = x; return y

class Graph:
    def __init__(s, Lf, S, D0, perm, rowd, edge, mask=None, anchor='largest', planted=None):
        """D0: rows of the root of K, columns permuted by perm and rows by rowd. edge: pairs of leaves with a wet common face. mask: SH unknowns that may carry (a control). planted: (leaf, eps), an error in the carrier's mean row (a control)"""
        B = Lf.B.tocsr(); n = B.shape[1]; s.nl = nl = B.shape[0] // 4; own = np.zeros(n, bool)
        for u in Lf.ownu: own[u] = True
        s.own = own; s.B, s.Bt = B, Lf.Bt; B0 = B[::4]; s.own_in_mean = float(abs(B0[:, own]).max()) if own.any() else 0.
        one = S.one[::4].copy(); s.nset, s.lab = cg.connected_components(sp.csr_matrix((np.ones(len(edge)), (edge[:, 0], edge[:, 1])), (nl, nl)), directed=False)
        # the diagonal of S in raw rows is 1 / M_00^2, the square of the constant's entry (up to one common factor)
        o = np.argsort(-abs(one), kind='stable'); s.anchor = o[np.unique(s.lab[o], return_index=True)[1]]
        if anchor == 'first': s.anchor = np.unique(s.lab, return_index=True)[1]
        if anchor == 'least': o = o[::-1]; s.anchor = o[np.unique(s.lab[o], return_index=True)[1]]
        s.one = one; w = np.where(own, 0., 1.) if mask is None else np.where(own | ~mask, 0., 1.)
        s.C = (sp.diags(w / Lf.kdiag) @ B0.T).tocsr(); s.C.eliminate_zeros(); C = s.C
        if planted: e = np.ones(nl); e[planted[0]] += planted[1]; B0 = sp.diags(e) @ B0; C = s.C = (s.C @ sp.diags(e)).tocsr()
        A = (B0 @ C).tocsr(); A = (A + A.T) / 2; s.dia = A.diagonal(); s.keep = np.setdiff1d(np.arange(nl), s.anchor); s.S = A[s.keep][:, s.keep].tocsc(); s.S.sort_indices(); s.fail = None
        try: s.F = Factor(s.S)
        except RuntimeError as e: s.fail = str(e); s.F = None
        # each leaf's own map: Q = K_oo^-1 R' (R K_oo^-1 R')^-1, from the root's own columns, nothing cut
        ip = np.empty(n, np.int64); ip[perm] = np.arange(n); at = np.empty(len(rowd), np.int64); at[rowd] = np.arange(len(rowd)); r, c, v = [], [], []; s.kc = np.ones(nl); s.small = np.ones(nl); s.nown = np.zeros(nl, np.int64)
        D0 = D0.tocsc(); Bc = B.tocsr()
        for i in range(nl):
            u = Lf.ownu[i]; k = len(u); s.nown[i] = k; j = ip[u]; A = np.zeros((81, k)); a0 = at[81 * i]
            for t, q in enumerate(j): z = slice(D0.indptr[q], D0.indptr[q + 1]); A[D0.indices[z] - a0, t] = D0.data[z]
            sc = 1 / np.linalg.norm(A, axis=0); Rt = np.linalg.qr(A * sc, mode='r'); R = np.zeros((3, k)); pos = {int(x): t for t, x in enumerate(u)}
            for q in range(3):
                for z in range(Bc.indptr[4 * i + 1 + q], Bc.indptr[4 * i + 2 + q]):
                    t = pos.get(int(Bc.indices[z]))
                    if t is not None: R[q, t] = Bc.data[z]
            W = sla.solve_triangular(Rt, (R * sc).T, trans='T'); cw = np.linalg.norm(W, axis=0); Qw, Rw = np.linalg.qr(W / cw); X = sla.solve_triangular(Rw, np.diag(1 / cw), trans='T'); Q = sc[:, None] * sla.solve_triangular(Rt, Qw @ X)
            g = np.linalg.svd(Rt, compute_uv=False); s.kc[i] = (g[0] / g[-1])**2; g = np.linalg.svd(Rw * cw, compute_uv=False); s.small[i] = g[-1]          # least own strength in rows 1..3 against 1 for the whole row
            a, b = np.meshgrid(u, 4 * i + 1 + np.arange(3), indexing='ij'); r.append(a.ravel()); c.append(b.ravel()); v.append(Q.ravel())
        s.Q = sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), (n, 4 * nl)); s.Qt = s.Q.T.tocsr(); s.Ct = s.C.T.tocsr(); s.lam = 0.; s.n = n
    def pj(s, g):
        """one constant a set taken out of the data and of the multiplier"""
        q = np.zeros((s.nset, g.shape[1])); np.add.at(q, s.lab, s.one[:, None] * g[::4]); w = np.bincount(s.lab, s.one**2, s.nset); h = g.copy(); h[::4] -= s.one[:, None] * (q / w[:, None])[s.lab]; return h
    def sinv(s, g0): x = np.zeros_like(g0); x[s.keep] = s.F.solve(g0[s.keep]); return x
    def T(s, g):
        lam = s.sinv(g[::4]); s.lam = max(s.lam, float(abs(lam).max(initial=0) / max(abs(g).max(initial=0), 1e-300))); v = s.C @ lam; return v + s.Q @ (g - s.B @ v)
    def Tt(s, f): p = s.Qt @ f; q = s.Ct @ (f - s.Bt @ p); p[::4] = s.sinv(q); return p
    def start(s, g, passes=2):
        g = s.pj(g); u = s.T(g); h = [s.left(u, g)]
        for _ in range(passes - 1): u = u + s.T(g - s.pj(s.B @ u)); h.append(s.left(u, g))
        s.rows = h; return u
    def left(s, u, g): return float((np.linalg.norm(s.pj(s.B @ u) - g, axis=0) / np.maximum(np.linalg.norm(g, axis=0), 1e-300)).max())
    def read(s, f): p = s.pj(s.Tt(f)); q = s.pj(s.Tt(f - s.Bt @ p)); s.second = float((np.linalg.norm(q, axis=0) / np.maximum(np.linalg.norm(p, axis=0), 1e-300)).max()); return p + q
    def meet(s, u, g): return u + s.T(s.pj(g - s.B @ u))
    def bytes(s): return dict(S_entries=s.F.nnzA, factor_entries=s.F.nnz, factor=16 * s.F.nnz + 8 * s.nl, Q=int(8 * s.Q.nnz), Q_entries=int(s.Q.nnz), C_entries=int(s.C.nnz))

def checks(s, Lf, eps=1e-10, chunk=128, real=6, seed=5):
    """unit data on every row, one pass; the planted error at every leaf (its map is T with the datum of that leaf divided by 1 + eps: exact algebra; at some leaves also made for real); transpose; T'B'p = p"""
    o = {}; nr = np.linalg.norm; nl = s.nl; a = s.anchor[s.lab]; worst = np.zeros(nl); wl = np.zeros(nl); seen = np.zeros(nl)
    for q in np.array_split(np.arange(nl), max(1, nl // chunk)):
        m = len(q); g = np.zeros((4 * nl, m)); g[4 * q, np.arange(m)] = 1.; g[4 * a[q], np.arange(m)] -= s.one[q] / s.one[a[q]]; r = s.B @ s.T(g) - g; no = nr(g, axis=0); no[no == 0] = 1.; worst[q] = abs(r).max(0) / no; wl[q] = nr(r, axis=0) / no
        g1 = g.copy(); g1[4 * q, np.arange(m)] /= 1 + eps; r1 = s.B @ s.T(g1) - g; seen[q] = abs(r1).max(0) / no
    f = np.setdiff1d(np.arange(nl), s.anchor); o['unit_mean'] = [float(worst.max()), float(np.median(worst)), float(wl.max())]; o['planted_seen'] = [int((seen[f] > 5e-11).sum()), len(f), float(seen[f].min()), int((worst[f] > 5e-11).sum())]
    g = np.zeros((4 * nl, 3)); [g.__setitem__((slice(1 + q, None, 4), q), 1.) for q in range(3)]; r = s.B @ s.T(g) - g; o['unit_123'] = float(abs(r).max())
    R = np.random.default_rng(seed); g = s.pj(R.standard_normal((4 * nl, 3))); f_ = R.standard_normal((s.n, 3)) * np.sqrt(Lf.kdiag)[:, None]; u = s.T(g); t = s.pj(s.Tt(f_)); x, y = (u * f_).sum(0), (g * t).sum(0); o['transpose'] = float((abs(x - y) / (abs(u * f_).sum(0) + abs(g * t).sum(0))).max())
    p = s.pj(R.standard_normal((4 * nl, 3))); q = s.pj(s.Tt(s.Bt @ p)); o['read_back'] = float((nr(q - p, axis=0) / nr(p, axis=0)).max()); r = s.pj(s.B @ u) - g; o['white_1'] = float((nr(r, axis=0) / nr(g, axis=0)).max())
    return o

def geometry(S, Lf, face_quad, gauss):
    """asserts of the parts: neighbours' levels, wet faces with a leaf on one side only, mean rows that do not sum to zero"""
    gx, gw = gauss(8); P = np.empty((60000, 3)); W = np.empty(60000); at = {(k,) + tuple(map(int, x)): i for i, (k, x) in enumerate(S.leaf)}; jump = 0; single = []; parts = []
    kmax = S.L
    for i, (k, x) in enumerate(S.leaf):
        hh = S.h0 / 2.**k
        for a in range(3):
            for sd in (0, 1):
                y = np.array(x, np.int64); y[a] += 1 if sd else -1; j = None
                for q in range(k, -1, -1):
                    j = at.get((q,) + tuple((y >> k - q).tolist()))
                    if j is not None: break
                if j is not None:
                    if k - q > 1: jump += 1
                    if q == k and not sd: continue
                elif Lf.arg[19][i, 2 * a + sd]: continue                                    # refined on the other side: seen from there
                z = S.org + hh * np.array(x); pl = z[a] + (hh if sd else 0.); n = face_quad(a, pl, z[(a + 1) % 3], z[(a + 2) % 3], hh, S.C, S.R, 0, gx, gw, P, W); w = W[:n].sum() / hh**2 if n else 0.
                if w > 0:
                    if j is None: single.append(float(w))
                    else: parts.append(w)
    B0 = Lf.B.tocsr()[::4]; o = S.one[::4]; X = sp.diags(o) @ B0; net = np.abs(np.asarray(X.sum(0)).ravel()); big = np.abs(X).max(0).toarray().ravel(); g = big > 0
    return dict(jumps=jump, one_sided=[len(single), max(single, default=0.)], parts=len(parts), least_part=float(min(parts)), net_flux=float((net[g] / big[g]).max()), net_flux_all=float(net.max() / big.max()))

def middle(S, Lf, M):
    """mask for a control: carriers = the normal component at each face's middle node only (at a refined face, of all its 9 nodes)"""
    pts = M.lev[0].M.pts; NB = 1 << 20; key = lambda k, A: (lambda B: (B[:, 0] * NB + B[:, 1]) * NB + B[:, 2])(A * 2**(S.L - k)); look = {}; act = M.lev[0].act; pos = np.full(3 * len(pts), -1, np.int64); pos[act] = M.perm; m = np.zeros(Lf.n, bool)
    O = np.array([[i, j, k] for i in range(3) for j in range(3) for k in range(3)])
    for i, (k, x) in enumerate(S.leaf):
        for a in range(3):
            for sd in (0, 1):
                f = O[O[:, a] == 2 * sd]
                if not Lf.arg[19][i, 2 * a + sd]: f = f[np.delete(f, a, 1).sum(1) == 2]; f = f[(np.delete(f, a, 1) == 1).all(1)]
                q = key(int(k), 2 * np.array(x)[None] + f); t = np.searchsorted(pts, q); t = np.minimum(t, len(pts) - 1); t = t[pts[t] == q]; j = pos[3 * t + a]; m[j[j >= 0]] = True
    return m
