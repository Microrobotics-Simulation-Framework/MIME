"""lf.py (S3E): the LEAF system of S3D's span, and S3D's cycle carried into it by interpolation.
The space is the rig's (fd.Rig, one weight, every level-k Q2 function strictly inside region k). The leaf basis of that span: one function a node of the leaf mesh
that is no hanging node (the node's own Q2 function on every leaf cell around it, times w); a NEW node on a region's surface is no unknown and takes the coarser
cell's interpolated value. Nothing dropped but a function that is exactly zero (no fluid in its support). No threshold.
Assembly: each leaf cell's OWN 27 functions only (fd.asm called with the leaf as a level-0 cell of size h_K: same quadrature, same rows, same code), then the
hanging-node gather Gm. No subtraction of functions anywhere.
T (leaf unknowns x generating columns): a level-k function's values at the leaf nodes (chained Q2 interpolation); a surface psi is its node's leaf function.
So S3D's generating system is D_leaf T in exact arithmetic, and S3D's cycle C (same patch index sets, built on D_leaf T) gives the leaf cycle T C T'.
The outer iteration (MINRES, true residual every step) runs on the leaf saddle system, which has no exact dependence."""
import numpy as np, scipy.sparse as sp, scipy.linalg as sla, time, json, argparse, types, sys
import fd, dev, dev2, dv, poses, refs
from core import gauss
from solve import cg
from sp import minres_true, first
O3 = fd.O3
W1 = {1: (0.375, 0.75, -0.125), 3: (-0.125, 0.75, 0.375)}

def build(pose, L, m=2., r=100., doff=(0, 0, 0), h=2., ecc=3.9, two=True):
    """dv.build, returning the direction too (the leaf assembly needs it); two = False: only the rig (no auxiliary rig with the surface nodes)"""
    O, Dd = poses.poses(); off, d = O[pose] + h * np.array(doff, float), Dd[pose]; mid = O[pose] + (ecc + 3 + (4 - ecc) / 2) * d
    reg = [(mid, m * h / 2**k) for k in range(1, L + 1)]; lk = [h] * (L + 1)
    S = fd.Rig(3, 7, ecc, off, d, h, reg, lk, r, 1); S2 = fd.Rig(3, 7, ecc, off, d, h, reg, lk, r, 1, bnd=1) if two else None
    return S, S2, d

def nid(S, k, A):
    """node id of the level-k node with absolute level-k half-cell coordinates A (n x 3): the rig's padded slot / 3"""
    return S.sz[k] // 3 + np.ravel_multi_index(tuple(A[:, q] - 2 * S.o[k][q] + 1 for q in range(3)), S.sh[k])
def canon(S, K, A):
    """the same point at the COARSEST level where it is a node: (id, level, coordinates)"""
    A = A.copy(); k = np.full(len(A), K)
    for j in range(K, 0, -1):
        ev = (k == j) & (A % 2 == 0).all(1); A[ev] //= 2; k[ev] -= 1
    ids = np.empty(len(A), np.int64)
    for j in range(K + 1):
        q = k == j
        if q.any(): ids[q] = nid(S, j, A[q])
    return ids, k, A
def surf(S, k, A):
    """on the TRUE surface of region k (a face on the box boundary is none)"""
    if k == 0: return np.zeros(len(A), bool)
    nn = A - 2 * S.o[k]; n = S.n[k]; tlo = S.o[k] != 0; thi = S.o[k] + n != S.n[0] * 2**k
    return (((nn == 0) & tlo) | ((nn == 2 * n) & thi)).any(1)

def minres_gap(A, M, b, tol, maxit, own_stop=0., gap=0.):
    """sp.minres_true's recurrence (true residual every step, stop when it is under tol), with two ways to hand back for a restart:
    own_stop (S3D's rule: the own residual is under own_stop and the true one is not done) or gap (the own residual is under gap x the true one: the two have parted)."""
    add = lambda a, x, c, y: [a * u + c * v for u, v in zip(x, y)]; ip = lambda x, y: sum(float(u @ v) for u, v in zip(x, y)); nb = np.sqrt(ip(b, b))
    x = [np.zeros_like(u) for u in b]; v0 = [np.zeros_like(u) for u in b]; w0 = v0; w1 = v0
    v1 = b; z = M(v1); g = np.sqrt(ip(z, v1)); g0 = g; eta = g; s0 = s1 = 0.0; c0 = c1 = 1.0; gold = 1.0; hist = []; tr = []
    for k in range(maxit):
        z = [u / g for u in z]; Az = A(z); d = ip(Az, z)
        v2 = add(1, Az, -d / g, v1); v2 = add(1, v2, -g / gold, v0)
        z2 = M(v2); g2 = np.sqrt(max(ip(z2, v2), 0))
        a0 = c1 * d - c0 * s1 * g; a1 = np.hypot(a0, g2); a2 = s1 * d + c0 * c1 * g; a3 = s0 * g
        c2 = a0 / a1; s2 = g2 / a1
        w2 = [(p - a3 * q - a2 * t) / a1 for p, q, t in zip(z, w0, w1)]
        x = add(1, x, c2 * eta, w2); eta = -s2 * eta; hist.append(abs(eta) / g0)
        q = A(x); res = [u - v for u, v in zip(b, q)]; tr.append(np.sqrt(ip(res, res)) / nb)
        if tr[-1] < tol or not np.isfinite(tr[-1]) or hist[-1] < own_stop or (gap and k >= 3 and hist[-1] < gap * tr[-1]): break
        v0, v1, z = v1, v2, z2; gold, g = g, g2; w0, w1 = w1, w2; c0, c1, s0, s1 = c1, c2, s1, s2
    return x, np.array(hist), np.array(tr)

class Leaf:
    def __init__(s, S, d, phi=0, ng=4):
        t0 = time.time(); s.S = S; L = S.L; s.r = S.r; lv = np.array([K for K, x in S.leaf]); X = np.array([x for K, x in S.leaf], np.int64); assert (np.diff(lv) >= 0).all()
        gx, gw = gauss(ng); fx, fw = gauss(4); nl = len(lv); Re = np.empty((nl, 81, 81)); Be = np.empty((nl, 4, 81)); fe = np.empty((nl, 81)); s.vol = np.empty(nl)
        rows, cols, vals = [], [], []; bl = np.zeros((nl, 81))
        for K in range(L + 1):
            q = np.flatnonzero(lv == K); nc = len(q)
            if nc == 0: continue
            I = X[q]; o = [np.empty((nc, 81, 81)), np.empty((nc, 4, 81)), np.empty((nc, 81)), np.empty((nc, 4)), np.empty((nc, 4)), np.empty(nc), np.empty(nc, np.int64), np.empty((nc, 3))]
            fd.asm(I, 0, S.h0 / 2**K, S.org, S.C, S.R, np.asarray(d, float).copy(), np.array([S.lk[0]]), gx, gw, fx, fw, np.ones((nc, 1, 27)), phi, *o); assert (o[6] > 0).all()
            Re[q] = fd.strain_root(o[0]); Be[q] = o[1]; fe[q] = o[2]; bl[q] = [np.linalg.lstsq((R_ / c_).T, f_ / c_, rcond=1e-14)[0] for R_, f_, c_ in ((R_, f_, np.maximum(np.linalg.norm(R_, axis=0), 1e-300)) for R_, f_ in zip(Re[q], fe[q]))]; s.vol[q] = o[7][:, 0]
            A = (2 * I[:, None, :] + O3[None]).reshape(-1, 3); loc = np.repeat(q, 27) * 27 + np.tile(np.arange(27), nc)          # local node index: 27 * leaf + a
            hang = surf(S, K, A) & (A % 2 != 0).any(1)
            ids, _, _ = canon(S, K, A[~hang]); rows.append(loc[~hang]); cols.append(ids); vals.append(np.ones(len(ids)))
            for i in np.flatnonzero(hang):                                    # a new node on the region's surface: the coarser cell's interpolated value
                opt = []
                for c in A[i]:
                    if c % 2 == 0: opt.append([(c // 2, 1.)])
                    else: b = c // 4; opt.append([(2 * b + j, W1[c - 4 * b][j]) for j in range(3)])
                P = np.array([[x[0], y[0], z[0]] for x in opt[0] for y in opt[1] for z in opt[2]], np.int64); w = np.array([x[1] * y[1] * z[1] for x in opt[0] for y in opt[1] for z in opt[2]])
                assert not (surf(S, K - 1, P) & (P % 2 != 0).any(1)).any(), 'a hanging node whose parent hangs (coincident surfaces): not handled'
                ids, _, _ = canon(S, K - 1, P); rows.append(np.full(len(ids), loc[i])); cols.append(ids); vals.append(w)
        rows, cols, vals = map(np.concatenate, (rows, cols, vals)); pts, ci = np.unique(cols, return_inverse=True); npt = len(pts)
        Gn_ = sp.csr_matrix((vals, (rows, ci)), (27 * nl, npt)); Gm = sp.kron(Gn_, sp.identity(3)).tocsr()                           # (leaf, node, component) -> (point, component)
        Rb = sp.bsr_matrix((Re, np.arange(nl), np.arange(nl + 1)), shape=(81 * nl, 81 * nl)); Bb = sp.bsr_matrix((Be, np.arange(nl), np.arange(nl + 1)), shape=(4 * nl, 81 * nl))
        K_ = (Rb @ Gm).tocsc(); B_ = (Bb @ Gm).tocsc(); cn = np.asarray(K_.multiply(K_).sum(0)).ravel(); act = np.flatnonzero(cn > 0)                # an exactly zero function is no unknown
        s.pts = pts; s.act = act; s.n = len(act); s.npt = npt; s.nhang = int((np.abs(vals) != 1).sum()); s.nzero = 3 * npt - len(act)
        K_ = K_[:, act]; B_ = B_[:, act].tocsr(); s.B = B_; s.Bt = B_.T.tocsr(); s.gather = Gm[:, act]; s.f = (Gm.T @ fe.ravel())[act]
        s.D = sp.vstack([K_, np.sqrt(s.r) * B_]).tocsc(); s.D.sort_indices(); s.Dt = s.D.T; s.nk = K_.shape[0]; s.diag = np.asarray(s.D.multiply(s.D).sum(0)).ravel(); s.kdiag = cn[act]
        s.bload = bl.ravel(); s.lv = lv; s.t_asm = time.time() - t0
    def H(s, x): return s.Dt @ (s.D @ x)
    def A(s, x): return [s.H(x[0]) + s.Bt @ s.S.proj(x[1]), s.S.proj(s.B @ x[0])]
    def rhs(s): return [s.f + s.r * (s.Bt @ s.S.ge), s.S.ge]
    def drag(s, x): Dx = s.D @ x; Bx = s.B @ x; return float(s.S.e0 - 2 * s.f @ x + Dx @ Dx - s.r * Bx @ Bx)
    def point_info(s):
        """for every point: finest level where it is a node of the closed region, and its node id there"""
        S = s.S; lev = np.searchsorted(S.sz // 3, s.pts, side='right') - 1; fin = np.empty(s.npt, np.int64); fid = np.empty(s.npt, np.int64)
        for k in range(S.L + 1):
            q = np.flatnonzero(lev == k)
            if len(q) == 0: continue
            A = np.array(np.unravel_index(s.pts[q] - S.sz[k] // 3, S.sh[k])).T - 1 + 2 * S.o[k]; j = np.full(len(q), k)
            for u in range(k, S.L):
                A2 = 2 * A; nn = A2 - 2 * S.o[u + 1]; go = (j == u) & ((nn >= 0) & (nn <= 2 * S.n[u + 1])).all(1); A = np.where(go[:, None], A2, A); j[go] += 1
            fin[q] = j
            for u in range(k, S.L + 1):
                g = j == u
                if g.any(): fid[q[g]] = nid(S, u, A[g])
        return fin, fid
    def T(s, inv, ngen):
        """leaf unknowns x generating columns (inv: the rig's padded slots -> generating column, as dev.build_G's)"""
        S = s.S; L = S.L; fin, fid = s.point_info(); N3 = S.sz[-1] // 3; P = []
        def lat(k):                                                           # closed lattice of region k -> node ids
            g = np.argwhere(np.ones((2 * S.n[k] + 1,) * 3, bool)); return S.sz[k] // 3 + np.ravel_multi_index(tuple(g[:, q] + 1 for q in range(3)), S.sh[k]), g
        for k in range(L):                                                    # Q2 interpolation, closed region k -> closed region k + 1
            m = S.n[k + 1] // 2; lo = S.o[k + 1] // 2 - S.o[k]; P1 = []
            for q in range(3):
                M = np.zeros((4 * m + 1, 2 * S.n[k] + 1))
                for c in range(m): M[4 * c:4 * c + 5, 2 * (lo[q] + c):2 * (lo[q] + c) + 3] = [[1, 0, 0], W1[1], [0, 1, 0], W1[3], [0, 0, 1]]
                P1.append(sp.csr_matrix(M))
            P.append(sp.kron(sp.kron(P1[0], P1[1]), P1[2]).tocsr())
        cols = []; pos = {}; rows_all = []
        for j in range(L + 1): ids, g = lat(j); look = np.full(N3, -1, np.int64); look[ids] = np.arange(len(ids)); pos[j] = look
        Tn = sp.lil_matrix((s.npt, N3)) if False else None; blocks = []; colids = []
        for k in range(L + 1):
            ids, g = lat(k); A = g + 2 * S.o[k]; sf = surf(S, k, A); E = sp.identity(len(ids), format='csr'); V = sp.csr_matrix((s.npt, len(ids)))
            for j in range(k, L + 1):
                if j > k: E = (P[j - 1] @ E).tocsr()
                q = np.flatnonzero(fin == j)
                if len(q): Sel = sp.csr_matrix((np.ones(len(q)), (q, pos[j][fid[q]])), (s.npt, E.shape[0])); V = V + Sel @ E
            V = V.tocsc()
            if sf.any():                                                      # a node on the true surface: its generating column is the psi = the node's leaf function
                cid, _, _ = canon(S, k, A[sf]); p = np.searchsorted(s.pts, cid); ok = (p < s.npt) & (s.pts[np.minimum(p, s.npt - 1)] == cid)
                U = sp.csc_matrix((np.ones(ok.sum()), (p[ok], np.flatnonzero(sf)[ok])), (s.npt, len(ids))); keep = sp.diags((~sf).astype(float)); V = (V @ keep + U).tocsc()
            blocks.append(V); colids.append(ids)
        Tn = sp.hstack(blocks).tocsc(); colids = np.concatenate(colids); look = np.full(N3, -1, np.int64); look[colids] = np.arange(len(colids))
        slots = np.flatnonzero(inv >= 0); gcol = inv[slots]; assert len(np.unique(gcol)) == len(gcol) == ngen, 'generating columns and slots do not match one to one'
        Tn = Tn[:, look[slots // 3]].tocoo(); comp = (slots % 3)[Tn.col]
        Tf = sp.csr_matrix((Tn.data, (3 * Tn.row + comp, gcol[Tn.col])), (3 * s.npt, ngen)); return Tf[s.act].tocsr()

def setup_ordered(S, Dg, inv, kind, ex, first):
    """fd.Rig.setup's patch list and lattice hierarchy (copied), with one choice: first = 1 puts a level's extra patches (face, outside, block) BEFORE its
    cell and star patches in the sweep instead of after. Same patches, same span; the cycle stays symmetric (the way back is the reverse order)."""
    pl = []
    for k in range(S.L, -1, -1):
        if first and k in ex: pl += ex[k]
        for kd in kind.split('+'): pl += fd.lat_patches(kd, S.n[k], S.sz[k], inv)[0]
        if not first and k in ex: pl += ex[k]
    SS = [fd.SLevel(Dg, pl, np.float64, Dg.T)]; PP = []; n = S.n[0]; glob = S.act[:S.n0act]; nfine = Dg.shape[1]; Dh = Dg; nmin = 2
    while n > nmin:
        nc = n // 2; P1 = fd.P1d(n, nc); P3 = sp.kron(sp.kron(sp.kron(P1, P1), P1), sp.identity(3)).tocsr()[glob]
        if nfine > len(glob): P3 = sp.vstack([P3, sp.csr_matrix((nfine - len(glob), P3.shape[1]))]).tocsr()
        Dc = (Dh @ P3).tocsc(); cnz = np.flatnonzero(np.diff(Dc.indptr) > 0); Dc = Dc[:, cnz]; Dc.sort_indices(); P3 = P3[:, cnz].tocsr(); PP.append((P3, P3.T.tocsr()))
        inv2 = np.full(3 * (2 * nc + 3)**3, -1, np.int64); inv2[cnz] = np.arange(len(cnz))
        p = [np.arange(len(cnz))] if nc <= nmin else sum([fd.lat_patches(kd, nc, 0, inv2)[0] for kd in kind.split('+')], [])
        SS.append(fd.SLevel(Dc, p, np.float64)); Dh = Dc; glob = cnz; nfine = len(cnz); n = nc
    return SS, PP, [l.np for l in SS], [l.pmin for l in SS]

class Dev:
    """S3D's kept cycle (level-wise cell + star patches, face patches, outside cell patches O, block patches B1: the same index sets, from the same functions)
    built on Dg = D_leaf T, applied to the leaf system as T C T'. control: the level-wise patches alone (no psi column, no extra patch), also through T."""
    def __init__(s, S, Lf, inv, ngen, kind='cell+star', faces=1, outside=1, block=1, nrig=None, order=''):
        t = time.time(); s.S, s.Lf = S, Lf; s.T = Lf.T(inv, ngen); s.Tt = s.T.T.tocsr(); Dg = (Lf.D @ s.T).tocsc(); Dg.eliminate_zeros(); Dg.sort_indices(); s.Dg = Dg; s.inv = inv; s.ngen = ngen
        s.Bg = (Lf.B @ s.T).tocsr(); s.zero_cols = int((np.diff(Dg.indptr) == 0).sum())
        ex = dev.face_patches(S, inv) if faces else {k: [] for k in range(1, S.L + 1)}
        for fn, on in ((dev2.outside_patches, outside), (dev2.block_patches, block)):
            if on:
                o = fn(S, inv) if fn is dev2.outside_patches else fn(S, inv, block)
                for k in o: ex[k] = ex.get(k, []) + o[k]
        old = S.Dh, S.Dht, S.nu, S.inv
        try: S.Dh, S.Dht, S.nu, S.inv = Dg, Dg.T, Dg.shape[1], inv; S.setup(kind, extra=ex)
        finally: S.Dh, S.Dht, S.nu, S.inv = old
        s.SS, s.PP, s.npatch, s.pmin = S.S, S.P, S.npatch, S.pmin; s.t = time.time() - t
        if order: s.SS, s.PP, s.npatch, s.pmin = setup_ordered(S, Dg, inv, kind, ex, order == 'first'); s.t = time.time() - t
    def cyc_gen(s, b): s.S.S, s.S.P = s.SS, s.PP; return s.S.cycle(b)
    def cyc(s, b): return s.T @ s.cyc_gen(s.Tt @ b)
    def metric(s): return dv.metric_gen(s.S, types.SimpleNamespace(Dg=s.Dg, Bg=s.Bg, inv=s.inv), 'fine')

def metric_alive(S, Lf):
    """Leaf row metric native to the leaf system: per leaf (B Z B')^-1 with Z the inverse of H on EVERY leaf unknown that is alive on the leaf (its own nodes and
    the nodes its hanging nodes are interpolated from): the columns of the leaf's own rows of D_leaf. Fixed shape, through QRs, no threshold."""
    Kr = Lf.D[:Lf.nk].tocsr(); Bc = Lf.B.tocsr(); Rb = np.zeros((S.nrow // 4, 4, 4)); nmax = 0
    for e in range(S.nrow // 4):
        q = np.unique(Kr.indices[Kr.indptr[81 * e]:Kr.indptr[81 * e + 81]]).astype(np.int64); nmax = max(nmax, len(q)); B4 = Bc[4 * e:4 * e + 4]
        W = fd.patch_T(Lf.D, q)[0].T @ B4[:, q].toarray().T; nz = np.flatnonzero((W**2).sum(0) > 0); Rw = np.linalg.qr(W[:, nz], mode='r'); Ti = sla.solve_triangular(Rw, np.eye(len(nz)), check_finite=False); Rb[e][np.ix_(nz, nz)] = Ti @ Ti.T
    return Rb, nmax

def leaf_patches(S, Lf, which):
    """Patches native to the leaf system: for a leaf, every leaf unknown alive on it (the columns of its own rows of D_leaf). which = 'all': every leaf;
    'surf': the leaves in a region's outermost layer and those touching a finer region from outside. Fixed shape (one leaf), no threshold."""
    from sp import leafinfo
    lv, rel, edge, nextto = leafinfo(S); Kr = Lf.D[:Lf.nk].tocsr(); pl = []; ids = []
    for e in range(S.nrow // 4):
        if which == 'all' or edge[e] or nextto[e]:
            q = np.unique(Kr.indices[Kr.indptr[81 * e]:Kr.indptr[81 * e + 81]]).astype(np.int64)
            if len(q): pl.append(q); ids.append(e)
    return pl, ids

def node_patches(S, Lf):
    """Leaf-native node patches at the regions' surfaces: for every leaf unknown alive on a leaf in a region's outermost layer or touching a finer region from
    outside, the patch of ALL leaf unknowns alive on the leaves on which that unknown's function is alive (1 leaf for a centre node, 2 across a face, 4 around
    an edge, 8 around a corner on a uniform mesh; across a region's surface the leaves are of two levels). One patch per distinct set of leaves. No threshold."""
    from sp import leafinfo
    lv, rel, edge, nextto = leafinfo(S); Kr = Lf.D[:Lf.nk].tocsr(); Kc = Lf.D[:Lf.nk].tocsc(); seen = set(); pl = []
    alive = lambda e: np.unique(Kr.indices[Kr.indptr[81 * e]:Kr.indptr[81 * e + 81]]).astype(np.int64)
    al = {}
    for e in np.flatnonzero(edge | nextto):
        for u in alive(e):
            key = tuple(np.unique(Kc.indices[Kc.indptr[u]:Kc.indptr[u + 1]] // 81).tolist())
            if key in seen or len(key) == 0: continue
            seen.add(key)
            for l in key:
                if l not in al: al[l] = alive(l)
            pl.append(np.unique(np.concatenate([al[l] for l in key])))
    return pl

class Wrap:
    """leaf patches (forward), the cycle on what is left, the leaf patches again (backward): symmetric by construction"""
    def __init__(s, Lf, pl, inner): Dc = Lf.D.tocsc(); Dc.sort_indices(); s.D = Dc; s.Dt = Dc.T.tocsr(); s.SL = fd.SLevel(Dc, pl, np.float64, s.Dt); s.inner = inner
    def __call__(s, b): b = np.ascontiguousarray(b, np.float64); x = np.zeros(len(b)); y = np.zeros(s.D.shape[0]); s.SL.sweep(b, x, y, False); x += s.inner(b - s.Dt @ y); y = s.D @ x; s.SL.sweep(b, x, y, True); return x

def gram_check(Lf, Dv, Gn, seed=3):
    """the same span, the same functions: Gn's generating Gram matrix against (D_leaf T)'(D_leaf T), its rows and its load, on random vectors (relative)"""
    g = np.random.default_rng(seed); v = g.standard_normal(Gn.ngen) / np.sqrt(Gn.diag); a = Gn.H(v); b = Dv.Dg.T @ (Dv.Dg @ v)
    e = (Gn.Dg @ v); e2 = (Dv.Dg @ v); dB = Gn.Bg @ v - Dv.Bg @ v
    return dict(H=float(np.linalg.norm(a - b) / np.linalg.norm(a)), energy=float(abs(e @ e - e2 @ e2) / (e @ e)), B=float(np.linalg.norm(dB) / np.linalg.norm(Gn.Bg @ v)),
                f=float(np.linalg.norm(Dv.Tt @ Lf.f - Gn.fg) / np.linalg.norm(Gn.fg)), diag=float(np.abs(np.asarray(Dv.Dg.multiply(Dv.Dg).sum(0)).ravel() / Gn.diag - 1).max()))

def main():
    ap = argparse.ArgumentParser(); A = ap.add_argument; A('pose', type=int); A('lev', type=int); A('--doff', default='0,0,0'); A('--m', type=float, default=2.); A('--r', type=float, default=100.); A('--h', type=float, default=2.); A('--ecc', type=float, default=3.9)
    A('--do', default='check,control,cond,sad'); A('--maxit', type=int, default=400); A('--carry', type=int, default=0); A('--restart', type=int, default=8); A('--rowmetric', default='fine'); A('--order', default=''); A('--leafpatch', default=''); A('--metrics', default='kept,rI'); A('--gen', type=int, default=0); A('--out', default=''); a = ap.parse_args()
    res = dict(vars(a)); t0 = time.time(); out = a.out or 'out/lf_p%d_L%d.json' % (a.pose, a.lev); do = a.do.split(',')
    def save(): res['wall'] = time.time() - t0; json.dump(res, open(out, 'w'), indent=0)
    S, S2, d = build(a.pose, a.lev, a.m, a.r, [float(v) for v in a.doff.split(',')], a.h, a.ecc, two='check' in do or a.gen); F0 = refs.drag(3, 7, a.ecc); Lf = Leaf(S, d)
    res.update(n_leaf=Lf.n, npt=Lf.npt, nzero=Lf.nzero, nhang=Lf.nhang, nu_rig=S.nu, nleaf=S.nleaf, t_rig=time.time() - t0, t_leaf=Lf.t_asm, piece_min_rel=float((S.piv[:, 0] / np.array([(S.h0 / 2**K)**3 for K, x in S.leaf])).min()))
    if 'check' in do or a.gen:
        Gn = dev2.Gen3(S, S2, outside=1, block=1); inv, ngen = Gn.inv, Gn.ngen
    else:
        G_, inv, added = dev.build_G(S, 0, 0, closed=2); ngen = G_.shape[1]; Gn = None                     # the same slots; a psi with no fluid is then a zero column of D_leaf T: dropped below
    Dv = Dev(S, Lf, inv, ngen, order=a.order) if Gn is not None else None
    if Gn is None:                                                            # without the auxiliary rig: drop the generating columns that are exactly zero, as dev2.Gen3 does
        Tm = Lf.T(inv, ngen); Dz = (Lf.D @ Tm).tocsc(); Dz.eliminate_zeros(); nz = np.diff(Dz.indptr) > 0; del Dz; new = np.full(ngen, -1, np.int64); new[nz] = np.arange(nz.sum()); inv = np.where(inv >= 0, new[np.maximum(inv, 0)], -1); ngen = int(nz.sum()); Dv = Dev(S, Lf, inv, ngen, order=a.order)
    if a.leafpatch: pl_ = node_patches(S, Lf) if a.leafpatch == 'node' else leaf_patches(S, Lf, a.leafpatch)[0]; Dv.cyc = Wrap(Lf, pl_, Dv.cyc); res.update(leafpatches=len(pl_), leafpatch_max=max(len(p) for p in pl_), leafpatch_mean=float(np.mean([len(p) for p in pl_])), leafpatch_store_GB=float(sum(len(p)**2 for p in pl_) * 8 / 2**30), leafpatch_pmin=Dv.cyc.SL.pmin)
    res.update(ngen=ngen, npatch=Dv.npatch, zero_cols=Dv.zero_cols, t_dev=Dv.t); print({k: v for k, v in res.items()}, flush=True); save()
    if 'check' in do: res['check'] = gram_check(Lf, Dv, Gn); print('check', res['check'], flush=True); save()
    rng = poses.load_rng(a.pose); xi = np.zeros(Lf.D.shape[0]); xi[:Lf.nk] = rng.standard_normal(Lf.nk); br = Lf.Dt @ xi
    def cond(Aop, M, b):
        try: x, it, kap, hist = cg(Aop, M, b, maxit=40); return dict(it=it, cond=float(kap) if np.isfinite(kap) and kap > 0 else None, last=float(hist[-1]))
        except Exception as e: return 'failed: ' + type(e).__name__
    if 'control' in do:                                                       # level-wise patches only, carried into the leaf system the same way
        G0, inv0, _ = dev.build_G(S, 0, 0, closed=2); inv0 = S.inv.copy(); C0 = Dev(S, Lf, inv0, S.nu, faces=0, outside=0, block=0); res['control'] = cond(Lf.H, C0.cyc, br); res['control_zero_cols'] = C0.zero_cols; print('control', res['control'], flush=True); save(); del C0
    if 'cond' in do: res['cond'] = cond(Lf.H, Dv.cyc, br); print('cond', res['cond'], flush=True); save()
    S.Rb = Dv.metric()
    if a.rowmetric == 'alive': S.Rb, res['alive_max'] = metric_alive(S, Lf)
    rhs = Lf.rhs(); Mop = lambda v: [Dv.cyc(v[0]), S.rowP(v[1])]
    if 'sad' in do:
        t = time.time()
        try:
            x, hist, tr, trs, dr = minres_true(Lf.A, Mop, rhs, 0. if a.carry else 1e-8, a.carry or a.maxit, None, 1, Lf.drag); i = int(np.nanargmin(tr))
            z = dict(steps_true=first(tr, 1e-8), steps_own=first(hist, 1e-8), run=len(hist), min_true=float(tr[i]), min_at=i + 1, last_true=float(tr[-1]), last_own=float(hist[-1]), drag_err_pct=float(100 * (dr[-1] / F0 - 1)),
                     drag_at_min=float(100 * (dr[i] / F0 - 1)), true=[float(v) for v in tr], own=[float(v) for v in hist], t=time.time() - t)
        except Exception as e: z = 'failed: ' + type(e).__name__ + ' ' + str(e)[:200]
        res['sad'] = z; print('sad', {k: v for k, v in z.items() if k not in ('true', 'own')} if isinstance(z, dict) else z, flush=True); save()
    if 'gensad' in do and Gn is not None:                                     # S3D's own device beside it, same machine, same stop
        t = time.time(); S.Rb = dv.metric_gen(S, Gn, 'fine'); x, hist, tr, trs, dr = minres_true(Gn.A, lambda v: [Gn.cyc(v[0]), S.rowP(v[1])], Gn.rhs(), 0. if a.carry else 1e-8, a.carry or a.maxit, None, 1, Gn.drag); i = int(np.nanargmin(tr))
        res['gensad'] = dict(steps_true=first(tr, 1e-8), run=len(hist), min_true=float(tr[i]), min_at=i + 1, last_true=float(tr[-1]), drag_err_pct=float(100 * (dr[-1] / F0 - 1)), drag_at_min=float(100 * (dr[i] / F0 - 1)), t=time.time() - t); print('gensad', res['gensad'], flush=True); save()
    if 'rs' in do:                                                            # the same solve restarted on the TRUE residual (iterative refinement): S3D's rule, then the gap rule
        nb = np.sqrt(sum(u @ u for u in rhs))
        for rule in ('s3d', 'gap'):
            try:
                x = [np.zeros_like(u) for u in rhs]; rr = rhs; seg = []; tot = 0; tru = 1.0; t = time.time()
                for it in range(a.restart + 1):
                    ts = min(1e-8 / tru, 0.5); dx, hh, tr_ = minres_gap(Lf.A, Mop, rr, ts, a.maxit - tot, 0.1 * ts if rule == 's3d' else 0., 0.1 if rule == 'gap' else 0.); tot += len(hh); x = [u + v for u, v in zip(x, dx)]
                    rr = [u - v for u, v in zip(rhs, Lf.A(x))]; tru = float(np.sqrt(sum(u @ u for u in rr)) / nb); seg.append((len(hh), tru))
                    if tru < 1e-8 or tot >= a.maxit or not np.isfinite(tru): break
                z = dict(steps_true=tot if tru < 1e-8 else None, run=tot, segments=seg, restarts=len(seg) - 1, last_true=tru, drag_err_pct=float(100 * (Lf.drag(x[0]) / F0 - 1)), t=time.time() - t)
            except Exception as e: z = 'failed: ' + type(e).__name__ + ' ' + str(e)[:200]
            res['rs_' + rule] = z; print('rs', rule, z, flush=True); save()
    if 'mode' in do:                                                          # the cycle's slowest mode on the leaf system: where it lives
        from sp import pcg_lanczos, leafinfo
        x, m_, hist, Tm, Rv, Zv = pcg_lanczos(Lf.H, Dv.cyc, br, 1e-12, 60); ev, V = np.linalg.eigh(Tm); lvv, rel, edge, nextto = leafinfo(S); fin, fid = Lf.point_info(); q = dict(ev_min=float(ev[0]), ev_top=[float(v) for v in ev[-4:]], steps=m_)
        for nm, j in (('low', 0), ('low2', 1), ('top', m_ - 1)):
            v = V[:, j] @ Zv; e = (Lf.D @ v)**2; el = e[:Lf.nk].reshape(-1, 81).sum(1) + e[Lf.nk:].reshape(-1, 4).sum(1); el /= el.sum(); o = np.argsort(-el)[:4]; c2 = v**2 * Lf.diag; c2 /= c2.sum(); pf = fin[Lf.act // 3]
            q[nm] = dict(ev=float(ev[j]), rq=float(np.sum((Lf.D @ v)**2) / (v @ Dv.cyc(Lf.H(v)))) if False else None, by_leaf_level=[float(el[lvv == k].sum()) for k in range(S.L + 1)], small=float(el[rel < 1e-3].sum()), edge=float(el[edge].sum()), nextto=float(el[nextto].sum()),
                         leaves_for_half=int(np.searchsorted(np.cumsum(np.sort(el)[::-1]), .5) + 1), coef_by_point_level=[float(c2[pf == k].sum()) for k in range(S.L + 1)], coef_for_90=int(np.searchsorted(np.cumsum(np.sort(c2)[::-1]), .9) + 1),
                         top=[dict(share=float(el[i]), level=int(lvv[i]), piece=float(rel[i]), edge=bool(edge[i]), nextto=bool(nextto[i])) for i in o])
        res['mode'] = q; print('mode', q, flush=True); save()
    if 'rows' in do:                                                          # the rows by themselves: the velocity block solved to 1e-12 inside every step (inner CG with the cycle)
        from sp import pcg_lanczos, leafinfo
        nin = [0, 0]; Rkept = S.Rb.copy(); lvv, rel, edge, nextto = leafinfo(S)
        def inner(b):
            x, it, kap, hist = cg(Lf.H, Dv.cyc, b, tol=1e-12, maxit=300); nin[0] += it; nin[1] += 1; return x
        mets = dict(kept=lambda p: S.proj(np.einsum('cij,cj->ci', Rkept, S.proj(p).reshape(-1, 4)).ravel()), rI=lambda p: a.r * S.proj(p))
        for nm in a.metrics.split(','):
            mp = mets[nm]; q = res['rows_' + nm] = {}
            try:
                t = time.time(); nin[:] = [0, 0]; x, hist, tr, trs, dr = minres_true(Lf.A, lambda v: [inner(v[0]), mp(v[1])], rhs, 1e-8, 150, None, 1, Lf.drag)
                q['c'] = dict(steps_true=first(tr, 1e-8), run=len(hist), last_true=float(tr[-1]), inner_mean=nin[0] / max(nin[1], 1), drag_err_pct=float(100 * (dr[-1] / F0 - 1)), t=time.time() - t); print('rows', nm, 'c', q['c'], flush=True); save()
            except Exception as e: q['c'] = 'failed: ' + type(e).__name__ + ' ' + str(e)[:200]
            if nm != 'kept':
                try:
                    t = time.time(); x, hist, tr, trs, dr = minres_true(Lf.A, lambda v: [Dv.cyc(v[0]), mp(v[1])], rhs, 1e-8, a.maxit, None, 1, Lf.drag); i = int(np.nanargmin(tr))
                    q['a'] = dict(steps_true=first(tr, 1e-8), run=len(hist), min_true=float(tr[i]), min_at=i + 1, drag_err_pct=float(100 * (dr[i] / F0 - 1)), t=time.time() - t); print('rows', nm, 'a', q['a'], flush=True); save()
                except Exception as e: q['a'] = 'failed: ' + type(e).__name__ + ' ' + str(e)[:200]
            try:
                t = time.time(); nin[:] = [0, 0]; u0 = inner(rhs[0]); bS = S.proj(Lf.B @ u0) - rhs[1]; p, m_, hist, Tm, Rv, Zv = pcg_lanczos(lambda p: S.proj(Lf.B @ inner(Lf.Bt @ S.proj(p))), mp, bS, 1e-8, 150); ev, V = np.linalg.eigh(Tm)
                z = dict(steps=m_, last=float(hist[-1]), ev_min=float(ev[0]), ev_max=float(ev[-1]), cond=float(ev[-1] / ev[0]), ev=[float(v) for v in ev], inner_mean=nin[0] / max(nin[1], 1), t=time.time() - t)
                for tg, j in (('low', 0), ('low2', 1), ('high', m_ - 1), ('high2', m_ - 2)):
                    if j < 0 or j >= m_: continue
                    v = V[:, j] @ Zv; rho = V[:, j] @ Rv; sh = (v * rho).reshape(-1, 4).sum(1); sh /= sh.sum(); top = np.argsort(-sh)[:3]
                    z[tg] = dict(ev=float(ev[j]), by_level=[float(sh[lvv == k].sum()) for k in range(S.L + 1)], small=float(sh[rel < 1e-3].sum()), edge=float(sh[edge].sum()), nextto=float(sh[nextto].sum()), row0=float((v * rho).reshape(-1, 4)[:, 0].sum() / (v * rho).sum()),
                                 leaves_for_half=int(np.searchsorted(np.cumsum(np.sort(sh)[::-1]), .5) + 1), top=[dict(share=float(sh[e]), level=int(lvv[e]), piece=float(rel[e]), edge=bool(edge[e]), nextto=bool(nextto[e])) for e in top])
                q['b'] = z; print('rows', nm, 'b', {k: v for k, v in z.items() if k != 'ev'}, flush=True); save()
            except Exception as e: q['b'] = 'failed: ' + type(e).__name__ + ' ' + str(e)[:200]; print(q['b'])
            save()
    print('done %.0f s' % (time.time() - t0))
if __name__ == '__main__': main()
