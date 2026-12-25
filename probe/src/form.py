"""form.py: the level mesh and the assembly on cut leaves, for leaves that are cells (split 0) or connected bits of cells (split 1).
Element: quadratic functions times one weight 1 / (1 + h0 phi); a leaf's own functions on its own box; four rows a leaf by faces; lift by the body's share of phi."""
import numpy as np, scipy.sparse as sp, scipy.linalg as sla, scipy.sparse.csgraph as cg
from core import W0, W1, gauss
from bx import Cell, bern
import sec
O3 = np.array([[i, j, k] for i in range(3) for j in range(3) for k in range(3)]); LW = {1: (0.375, 0.75, -0.125), 3: (-0.125, 0.75, 0.375)}

class Lattice:
    """leaves in space: every flat leaf times the layers of its level; period nz * h0"""
    def __init__(s, cu, nz=1):
        s.cu, s.nz, s.split = cu, nz, cu.split; s.L = int(cu.k.max()); s.h0 = cu.h0; s.org = np.array([*cu.org, 0.]); L, X, F = [], [], []; s.at = {}
        for e in range(cu.n):
            for z in range(nz * 2**cu.k[e]): s.at[e, z] = len(L); L.append(cu.k[e]); X.append((*cu.I[e], z)); F.append(e)
        s.lv, s.X, s.flat = np.array(L), np.array(X, np.int64), np.array(F); s.leaf = [(int(k), tuple(map(int, x))) for k, x in zip(s.lv, s.X)]; s.n = [cu.n0]; E = set()
        for d, c, l, r, e, f in cu.face:
            K = max(cu.k[e], cu.k[f])
            for z in range(nz * 2**K): E.add((s.at[e, z >> (K - cu.k[e])], s.at[f, z >> (K - cu.k[f])]))
        for e in range(cu.n):
            m = nz * 2**cu.k[e]
            for z in range(m):
                a, b = s.at[e, z], s.at[e, (z + 1) % m]
                if a != b: E.add((min(a, b), max(a, b)))
        s.edge = np.array(sorted(E)); nl = len(s.leaf); s.set = cg.connected_components(sp.csr_matrix((np.ones(len(s.edge)), s.edge.T), (nl, nl)), directed=False)[1]
        lo, hi = cu.box[s.flat, 0], cu.box[s.flat, 1]; h = s.h0 / 2.**s.lv; z0 = h * s.X[:, 2]; s.lo = np.column_stack([lo, z0]); s.hi = np.column_stack([hi, z0 + h]); s.vol = cu.area[s.flat] * h

class Mesh:
    """cells of level at most K; with split a cell is one connected set of its leaves. Points are functions: with split a point is cut into the connected parts of the cells its function lives on"""
    def __init__(s, S, K):
        s.S, s.K = S, K; k = np.minimum(S.lv, K); I = S.X >> (S.lv - k)[:, None]; nl = len(k); cell = np.unique(np.column_stack([k + 64, I]), axis=0, return_inverse=True)[1].ravel()
        if S.split:
            e = S.edge[cell[S.edge[:, 0]] == cell[S.edge[:, 1]]]; bit = cg.connected_components(sp.csr_matrix((np.ones(len(e)), e.T), (nl, nl)), directed=False)[1]
        else: bit = cell
        u, first, inv = np.unique(np.column_stack([k + 64, I, bit]), axis=0, return_index=True, return_inverse=True); s.of_leaf = inv.ravel(); s.nc = nc = len(u); s.k, s.I = u[:, 0] - 64, u[:, 1:4]
        code = lambda I: (I[:, 0] << 42) + (I[:, 1] << 21) + I[:, 2]; has = {j: np.unique(code(s.I[s.k == j])) for j in np.unique(s.k)}; NZ = S.nz
        per = lambda j: 2 * NZ * 2**j if j >= 0 else 2 * NZ                    # points along the period at level j
        A = (2 * s.I[:, None] + O3[None]).reshape(-1, 3); row = np.arange(27 * nc); lev = np.repeat(s.k, 27); w = np.ones(27 * nc); R, C, V = [], [], []
        for j in range(int(s.k.max()), int(s.k.min()) - 1, -1):
            q = lev == j; a, r, v = A[q], row[q], w[q]; touch = np.zeros(len(a), bool)
            if j - 1 in has:
                for t in O3[(O3 < 2).all(1)]:
                    B = a // 4 - t; ok = ((t == 0) | (a % 4 == 0)).all(1); B[:, 2] %= per(j - 1) // 2; ok &= (B >= 0).all(1); touch |= ok & np.isin(code(B), has[j - 1])
            z = ~touch; b = a[z].copy(); b[:, 2] %= per(j); m = 2**(S.L - j); R.append(r[z]); C.append(code(b * m)); V.append(v[z]); keep = ~q; nA, nr, nw = [], [], []
            for i in np.flatnonzero(touch):
                opt = [[(c // 2, 1.)] if c % 2 == 0 else [(2 * (c // 4) + t, LW[c % 4][t]) for t in range(3)] for c in a[i]]
                for x in opt[0]:
                    for y in opt[1]:
                        for g in opt[2]: nA.append((x[0], y[0], g[0])); nr.append(r[i]); nw.append(v[i] * x[1] * y[1] * g[1])
            A, row, lev, w = A[keep], row[keep], lev[keep], w[keep]
            if nA: A = np.vstack([A, nA]); row = np.append(row, nr); lev = np.append(lev, np.full(len(nr), j - 1)); w = np.append(w, nw)
        R, C, V = map(np.concatenate, (R, C, V)); pos, ci = np.unique(C, return_inverse=True); ci = ci.ravel(); ce = R // 27; pc = np.unique(ci * nc + ce); pp, cc = pc // nc, pc % nc; s.pos, s.pc = pos, pc
        if S.split:
            ed = s.of_leaf[S.edge]; ed = np.unique(ed[ed[:, 0] != ed[:, 1]], axis=0); o = np.argsort(cc, kind='stable'); ip = np.searchsorted(cc[o], np.arange(nc + 1)); a, b = [], []
            for e, f in ed:
                p = pp[o[ip[e]:ip[e + 1]]]; t = p * nc + f; i = np.searchsorted(pc, t); i = np.minimum(i, len(pc) - 1); g = pc[i] == t; a.append(o[ip[e]:ip[e + 1]][g]); b.append(i[g])
            a, b = (np.concatenate(a), np.concatenate(b)) if len(a) else (np.zeros(0, int),) * 2; s.copy = cg.connected_components(sp.csr_matrix((np.ones(len(a)), (a, b)), (len(pc),) * 2), directed=False)[1]
        else: s.copy = pp
        s.npt = int(s.copy.max()) + 1; s.G = sp.csr_matrix((V, (R, s.copy[np.searchsorted(pc, ci * nc + ce)])), (27 * nc, s.npt)); s.G.sum_duplicates(); s.G.eliminate_zeros()
        n = np.bincount(s.G.indices, minlength=s.npt); s.shared = np.array([True] * (27 * nc)); g = np.diff(s.G.indptr) == 1; s.shared[g] = n[s.G.indices[s.G.indptr[:-1][g]]] > 1
        lo = np.full((nc, 3), np.inf); hi = -lo; np.minimum.at(lo, s.of_leaf, S.lo); np.maximum.at(hi, s.of_leaf, S.hi); s.cells = []; h = S.h0 / 2.**s.k
        for e in range(nc): c = Cell(S.org + h[e] * s.I[e], h[e], lo[e], hi[e] - lo[e], s.shared[27 * e:27 * e + 27]); c.es = np.zeros(0); s.cells.append(c)
    def own(s, e): c = s.cells[e]; return s.G.indices[s.G.indptr[27 * e + c.own]]

def q1(c): return np.eye(3) if c is None else np.array(W0) if c == 0 else np.array(W1)
def interp(Mf, Mc):
    par = np.full(Mf.nc, -1); par[Mf.of_leaf] = Mc.of_leaf; r, c, v, W = [], [], [], {}
    for e in range(Mf.nc):
        p = par[e]; t = None if Mf.k[e] == Mc.k[p] else tuple(int(x) for x in Mf.I[e] - 2 * Mc.I[p])
        if t not in W: Q = [q1(None if t is None else t[j]) for j in range(3)]; W[t] = np.kron(np.kron(Q[0], Q[1]), Q[2])
        i, j = np.nonzero(W[t]); r.append(27 * e + i); c.append(27 * p + j); v.append(W[t][i, j])
    I = (sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), (27 * Mf.nc, 27 * Mc.nc)) @ Mc.G).tocsr(); one = np.flatnonzero(np.diff(Mf.G.indptr) == 1); pick = np.full(Mf.npt, -1); pick[Mf.G.indices[Mf.G.indptr[one]]] = one; no = np.flatnonzero(pick < 0)
    if len(no):                                                              # points seen only from finer cells: the same point, the part the coarse cell of such a finer cell belongs to
        rep = np.full(Mf.npt, -1); rep[Mf.copy] = np.arange(len(Mf.pc)); q = rep[no]; po = Mf.pos[Mf.pc[q] // Mf.nc]; e = par[Mf.pc[q] % Mf.nc]; i = np.searchsorted(Mc.pos, po); assert (Mc.pos[i] == po).all(); t = i * Mc.nc + e; j = np.searchsorted(Mc.pc, t); assert (Mc.pc[j] == t).all()
        I = sp.vstack([I, sp.csr_matrix((np.ones(len(no)), (np.arange(len(no)), Mc.copy[j])), (len(no), Mc.npt))]).tocsr(); pick[no] = 27 * Mf.nc + np.arange(len(no))
    return I[pick].tocsr(), par

def lag(t, h): return np.stack([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)], -1), np.stack([(4 * t - 3) / h, (4 - 8 * t) / h, (4 * t - 1) / h], -1)
def shapes(c, X):
    """27 scalar functions and gradients of a cell at points X: shared ones on the lattice, own ones on the own box"""
    n, D, b, db = [], [], [], []
    for d in range(3):
        a, g = lag((X[:, d] - c.x0[d]) / c.h, c.h); n.append(a); D.append(g); t = (X[:, d] - c.a[d]) / c.l[d]; l = c.l[d]; o = np.ones_like(t)
        B, dB = {2: (np.stack([(1 - t)**2, 2 * t * (1 - t), t * t], -1), np.stack([-2 * (1 - t), 2 - 4 * t, 2 * t], -1) / l), 1: (np.stack([1 - t, t], -1), np.stack([-o, o], -1) / l), 0: (o[:, None], 0 * o[:, None])}[int(c.deg[d])]; f, df = o, 0 * o
        if c.e[d, 0]: g = (X[:, d] - c.x0[d]) / c.z[d, 0]; df = df * g + f / c.z[d, 0]; f = f * g
        if c.e[d, 1]: g = (c.x0[d] + c.h - X[:, d]) / c.z[d, 1]; df = df * g - f / c.z[d, 1]; f = f * g
        b.append(B * f[:, None]); db.append(dB * f[:, None] + B * df[:, None])
    T = lambda x, y, z: np.einsum('qi,qj,qk->qijk', x, y, z).reshape(len(X), -1); S = T(*n); G = np.stack([T(D[0], n[1], n[2]), T(n[0], D[1], n[2]), T(n[0], n[1], D[2])], -1); S[:, c.own] = 0; G[:, c.own] = 0
    if len(c.own): S[:, c.own] = T(*b) @ c.N; G[:, c.own] = np.stack([T(db[0], b[1], b[2]) @ c.N, T(b[0], db[1], b[2]) @ c.N, T(b[0], b[1], db[2]) @ c.N], -1)
    return S, G

def tri(P, n):
    """points and weights on convex polygons: triangles from the first corner, collapsed Gauss"""
    g, w = gauss(n); X, W = [], []
    for p in P:
        for i in range(1, len(p) - 1):
            a, b, c = p[0], p[i], p[i + 1]; J = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if J <= 0: continue
            u, v = [x.ravel() for x in np.meshgrid(g, g, indexing='ij')]; X.append(a + u[:, None] * ((1 - v)[:, None] * (b - a) + v[:, None] * (c - a))); W.append(np.outer(w * g, w).ravel() * J)
    return np.concatenate(X), np.concatenate(W)

class Form:
    """motions: list of (body tag, kind) with kind 0 1 2 translations, 3 the spin about the third axis (centre cen). lift 'plain': body's share of phi everywhere; 'room': zero in fluid the body does not touch; 'whole': the same zero, and lk phi_b w in place of the share"""
    r = 100.
    def __init__(s, S, motions, lift='room', ng=4, nq=8, cen=(0., 0.)):
        s.S = S; cu = S.cu; fl = cu.fl; s.M = M = Mesh(S, S.L); nl = M.nc; leaf_of = np.empty(nl, int); leaf_of[M.of_leaf] = np.arange(nl); s.leaf_of = leaf_of; tags = [0] + sorted(set(fl.wt[fl.wt > 0].tolist())); tid = np.array([tags.index(t) if t > 0 else 0 for t in fl.wt]); lk = cu.lk; nm = len(motions)
        gz, wz = gauss(3); gs_, ws_ = gauss(nq); touch = {t: set(fl.room[sec_wall_rooms(fl, t)]) for t in tags[1:]}; mb = [tags.index(m[0]) for m in motions]
        def vel(X): o = np.zeros((len(X), 3, nm)); [o.__setitem__((slice(None), k, i), 1.) if k < 3 else (o.__setitem__((slice(None), 0, i), -(X[:, 1] - cen[1])), o.__setitem__((slice(None), 1, i), X[:, 0] - cen[0])) for i, (t, k) in enumerate(motions)]; return o
        dvel = np.zeros((3, 3, nm)); [dvel.__setitem__((0, 1, i), -1.) or dvel.__setitem__((1, 0, i), 1.) for i, (t, k) in enumerate(motions) if k == 3]
        sf = [[] for _ in range(cu.n)]
        for d, c, l, r, e, f in cu.face: sf[e].append((d, c, l, r, 1.)); sf[f].append((d, c, l, r, -1.))
        s.D0 = np.zeros((nm, nm)); Re = np.empty((nl, 81, 81)); Be = np.empty((nl, 4, 81)); fe = np.empty((nl, 81, nm)); ge = np.empty((nl, 4, nm)); M0 = np.empty((nl, 4, 4)); s.mt = np.empty((nl, 3)); done = {}
        def field(X2, room):
            P = np.zeros((len(X2), len(tags))); D = np.zeros((len(X2), len(tags), 2)); sec.phi(X2, fl.wall, tid, P, D); ph = P.sum(1); g = D.sum(1); w = 1 / (1 + lk * ph); th = np.zeros((len(X2), nm)); dt = np.zeros((len(X2), 3, nm))
            for i in range(nm):
                if lift != 'plain' and room not in touch[tags[mb[i]]]: continue
                if lift == 'whole': th[:, i] = lk * P[:, mb[i]] * w; dt[:, :2, i] = lk * (D[:, mb[i]] * w[:, None] - lk * P[:, mb[i], None] * w[:, None]**2 * g); continue        # lk phi_b w: with w it adds up to 1 where the body is alone
                th[:, i] = P[:, mb[i]] / ph; dt[:, :2, i] = (D[:, mb[i]] * ph[:, None] - P[:, mb[i], None] * g) / ph[:, None]**2
            return w, np.column_stack([-lk * w[:, None]**2 * g, 0 * w]), th, dt
        up = lambda X2, W2, z0, h: (np.column_stack([np.repeat(X2, 3, 0), np.tile(z0 + h * gz, len(X2))]), np.repeat(W2, 3) * np.tile(h * wz, len(W2)))
        for i in range(nl):
            e = S.flat[leaf_of[i]]; c = M.cells[i]; key = (e, tuple(M.shared[27 * i:27 * i + 27]))
            if key in done:
                j = done[key]; Re[i], Be[i], fe[i], ge[i], M0[i], s.mt[i] = Re[j], Be[j], fe[j], ge[j], M0[j], s.mt[j]; s.D0 += s.e0[key]; continue
            done[key] = i; h = c.h; z0 = c.x0[2]; X2, W2 = tri(cu.P[e], ng); w2, dw2, th2, dt2 = field(X2, cu.room[e]); X, W = up(X2, W2, z0, h); w, dw, th, dt = (np.repeat(a, 3, 0) for a in (w2, dw2, th2, dt2)); m = len(W); sw = np.sqrt(W); y = (X - c.a) / c.l; mt = W @ y / W.sum(); s.mt[i] = mt; q = np.column_stack([np.ones(m), y - mt])
            N, G = shapes(c, X); x = N[:, :, None] * dw[:, None] + w[:, None, None] * G; XX = (sw[:, None, None] * x).transpose(0, 2, 1); v = vel(X)                    # XX: point, derivative, function
            LL = np.einsum('qpn,qgn->qpgn', v, dt) + dvel[None] * th[:, None, None, :]; EE = sw[:, None, None, None] * (LL + LL.transpose(0, 2, 1, 3)); e0 = .5 * np.einsum('qpgn,qpgm->nm', EE, EE); s.D0 += e0; s.e0 = getattr(s, 'e0', {}); s.e0[key] = e0
            # strain root: rows (point, p, g) of (d_g u_p + d_p u_g) / sqrt 2, reduced by QR
            Z = np.zeros((m, 3, 3, 27, 3))
            for p in range(3): Z[:, p, :, :, p] += XX; Z[:, :, p, :, p] += XX
            Z = Z.reshape(9 * m, 81) / np.sqrt(2); Rz = np.linalg.qr(Z, mode='r'); Re[i] = 0; Re[i][:len(Rz)] = Rz; fe[i] = -Z.T @ EE.reshape(9 * m, nm) / np.sqrt(2)
            B = np.zeros((4, 27, 3)); gV = np.zeros((4, nm)); 
            for k in range(3): B[1 + k, :, k] -= (W * w) @ N / c.l[k]; gV[1 + k] -= np.einsum('q,qn,qn->n', W, v[:, k], th) / c.l[k]
            F = [(d, sg, *seg) for d, cc, l, r_, sg in sf[e] for seg in [self_seg(d, cc, l, r_, gs_, ws_)]]
            for d, sg, Q2, Y2 in F:
                a = field(Q2, cu.room[e]); Q, Y = up(Q2, Y2, z0, h); w_, th_ = np.repeat(a[0], 3), np.repeat(a[2], 3, 0); N_, _ = shapes(c, Q); N_[:, c.own] = 0; q_ = np.column_stack([np.ones(len(Q)), (Q - c.a) / c.l - mt]); B[:, :, d] += sg * (q_ * (Y * w_)[:, None]).T @ N_; gV += sg * (q_ * Y[:, None]).T @ (vel(Q)[:, d] * th_)
            for sd in (0, 1):                                                 # the two sides along the period
                Q = np.column_stack([X2, np.full(len(X2), z0 + h * sd)]); N_, _ = shapes(c, Q); N_[:, c.own] = 0; q_ = np.column_stack([np.ones(len(Q)), (Q - c.a) / c.l - mt]); sg = 2 * sd - 1; B[:, :, 2] += sg * (q_ * (W2 * w2)[:, None]).T @ N_; gV += sg * (q_ * W2[:, None]).T @ (vel(Q)[:, 2] * th2)
            for u, t_, tag in cu.wall[e]:
                if tag <= 0: continue
                L_ = np.hypot(*(t_ - u)); nn = np.array([t_[1] - u[1], u[0] - t_[0]]) / L_; Q, Y = up(u + gs_[:, None] * (t_ - u), ws_ * L_, z0, h); q_ = np.column_stack([np.ones(len(Q)), (Q - c.a) / c.l - mt]); vv = vel(Q); on = np.array([1. if motions[k][0] == tag else 0. for k in range(nm)]); gV += (q_ * Y[:, None]).T @ ((nn[0] * vv[:, 0] + nn[1] * vv[:, 1]) * on)
            Be[i] = B.reshape(4, 81); ge[i] = -gV; M0[i] = np.linalg.inv(np.linalg.qr(sw[:, None] * q, mode='r')).T
        s.net = float(abs(ge[:, 0].sum(0)).max() / max(abs(ge[:, 0]).sum(0).max(), 1e-300))
        bs = lambda A, r_: sp.bsr_matrix((A, np.arange(nl), np.arange(nl + 1)), shape=(r_ * nl, 81 * nl)) @ Gm
        Gm = sp.kron(M.G, sp.identity(3)).tocsr(); K = bs(Re, 81).tocsc(); K.eliminate_zeros(); kd = np.asarray(K.multiply(K).sum(0)).ravel(); act = np.flatnonzero(kd > 0); pos = np.full(3 * M.npt, -1); pos[act] = np.arange(len(act)); s.act, s.n = act, len(act); K = K[:, act]; kd = kd[act]; Br = bs(Be, 4).tocsr()[:, act]; s.kdiag = kd
        s.ownu = []; Mm = M0.copy()
        for i in range(nl):
            o = M.cells[i].own; u = pos[(3 * M.own(i)[:, None] + np.arange(3)).ravel()]; s.ownu.append(u); r_ = (3 * o[:, None] + np.arange(3)).ravel(); Bi = Br[4 * i:4 * i + 4]; J = np.unique(Bi.indices); Wt = Bi[:, J].toarray().T / np.sqrt(kd[J])[:, None]
            Ro = Re[i][:, r_]; sc = np.linalg.norm(Ro, axis=0); U, sv, Vt = np.linalg.svd(Ro / sc, full_matrices=False); Wt = np.vstack([Vt @ (Be[i][:, r_] / sc).T / sv[:, None], Wt[~np.isin(J, u)]]); cs = np.linalg.norm(Wt, axis=0); Mm[i] = sla.solve_triangular(np.linalg.qr(Wt / cs, mode='r'), np.diag(1 / cs), trans='T')
        s.Mm = Mm; one = np.linalg.solve(Mm.transpose(0, 2, 1), np.tile(np.eye(4)[:, :1], (nl, 1, 1)))[:, :, 0].ravel(); S.one = one / np.linalg.norm(one); s.onescale = 1 / np.linalg.norm(one)
        s.B = bs(np.einsum('cij,cjk->cik', Mm, Be), 4).tocsr()[:, act]; s.B.eliminate_zeros(); s.Bt = s.B.T.tocsr(); s.Dk = K.tocsr(); s.D = s.Dk; s.nk = 81 * nl; s.F = (Gm.T @ fe.reshape(-1, nm))[act]; s.G = np.einsum('cij,cjn->cin', Mm, ge).reshape(-1, nm); s.sets = S.set[leaf_of]; s.edge = np.sort(M.of_leaf[S.edge], 1); s.edge = np.unique(s.edge[s.edge[:, 0] != s.edge[:, 1]], axis=0) if not S.split else s.edge
        s.Dt = None
def self_seg(d, c, l, r, g, w): Q = np.empty((len(g), 2)); Q[:, d] = c; Q[:, 1 - d] = l + (r - l) * g; return Q, (r - l) * w
def sec_wall_rooms(fl, t):
    """quadrilaterals with a wall of tag t"""
    out = []
    for q, p in enumerate(fl.poly):
        for a in range(4):
            u, v = p[a], p[(a + 1) % 4]; k = np.flatnonzero((fl.wall[:, 0] == u[0]) & (fl.wall[:, 1] == u[1]) & (fl.wall[:, 2] == v[0]) & (fl.wall[:, 3] == v[1]))
            if len(k) and fl.wt[k[0]] == t: out.append(q)
    return np.array(out, int)
