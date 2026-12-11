"""seam (seam84, wave 84 B2): the seam and the near wall on the fold (engine.fold, Geo layout 'column', rim 'fold', kout 'point').

1. The data face (C3 (B), C7): a rim triangle lying on the duct's wall (its three end nodes on one wall plane, as column_layout
   places them) has no M cell outside H; it is clipped against M's wall faces into data pieces, which read M's wall trace (M's
   wall nodes are data). add_wall_pieces appends them to G.pieces and sets G.seam_wall, so that adjoint.build_Badj drops the
   M side of dead (status 2) wall cells: M's wall term then runs over the wall less H.
2. The depth weight (C5): w = s(q), q = clip(depth / rho, 0, 1), s(q) = q^2 (3 - 2q) (toy2's), depth the distance from an M node
   to the rim triangles inside H (0 outside), rho the node's support radius. The clip at 0.5 (hold_rows) is the control.
3. Arm S (C4, THEORY_W83_D2 2.1): every end node is slaved to the dual projection of the one exterior trace g (M's trace on M
   pieces, the wall's data on data pieces): u_e = sum_f d_e^f (M_f^-1 b_f)_e / sum_f d_e^f on the folded top's P1 hats; every
   outer cell is pointwise with the cell-constant lift of the jump, G = grad u_R + (1/V) int_top (g - u_R) x n.
   K_S = S^T (K_point + K_lift) S. The control S-nolift leaves K_lift out; ST types the end nodes by column (wall-ended: data).
Law-free except k_lift's form matrix (the viscous form's (c_L, c_TG, c_DD), core.viscous)."""
import numpy as np
import scipy.sparse as sp
from . import fold as F
from .core import m, g, viscous, inside_H   # noqa: F401
from .hold import _hold_w, mtheta


# ------------------------------------------------------------------ 1. the data face
def wall_pieces(G):
    """(t, e, X, w) for every rim triangle lying on a duct wall plane, against M's cells on that wall"""
    M = G.M; E = (M.xe, M.ye, M.ze); lo = [e_[0] for e_ in E]; hi = [e_[-1] for e_ in E]; out = []
    for t in range(len(G.tri)):
        A = G.tri[t]
        for d in range(3):
            for v, lay in ((lo[d], 0), (hi[d], len(E[d]) - 2)):
                if not (A[:, d] == v).all():
                    continue
                bl, bh = A.min(0), A.max(0); ci = []
                for k, e_ in enumerate(E):
                    ci.append(np.array([lay]) if k == d else np.arange(max(0, np.searchsorted(e_, bl[k], 'right') - 1),
                                                                        min(len(e_) - 1, np.searchsorted(e_, bh[k], 'left'))))
                for i in ci[0]:
                    for j in ci[1]:
                        for k in ci[2]:
                            e = int(M.cidx(i, j, k)); P = A.copy()
                            for dd in range(3):
                                if dd == d:
                                    continue
                                ed = np.eye(3)[dd]; P = g.clip_poly(P, ed, M.hi[e][dd]); P = g.clip_poly(P, -ed, -M.lo[e][dd])
                                if len(P) == 0:
                                    break
                            if len(P):
                                X, w = g.poly_rule(P)
                                if w.sum() > 0:
                                    out.append((t, e, X, w))
    return out


def add_wall_pieces(G):
    wp = wall_pieces(G); G.pieces = list(G.pieces) + wp; G.seam_wall = True
    G.wall_tri = np.unique([p[0] for p in wp]).astype(int) if wp else np.zeros(0, int)
    area = np.zeros(len(G.tri))
    for (t, e, X, w) in G.pieces:
        area[t] += w.sum()
    G.piece_cover = float(np.abs(area / G.tri_area - 1).max())      # every triangle read once: covered area against its own
    return dict(n_wall_pieces=len(wp), n_wall_tri=int(len(G.wall_tri)), cover_dev=G.piece_cover,
                n_dead_wall_cells=int(((G.status == 2) & G.M.wall[G.M.vn].any(1)).sum()))


# ------------------------------------------------------------------ 2. the depth weight
def tri_dist(P, T):
    """distance from points P (n, 3) to triangles T (t, 3, 3): (n,) least over the triangles (chunked, exact closest point)"""
    out = np.full(len(P), np.inf); A, B, C = T[:, 0], T[:, 1], T[:, 2]
    for i0 in range(0, len(P), 512):
        X = P[i0:i0 + 512, None, :]; ab = (B - A)[None]; ac = (C - A)[None]; ap = X - A[None]
        n = np.cross(ab, ac); nn = (n * n).sum(-1)
        # barycentrics of the plane projection
        d1 = (ab * ap).sum(-1); d2 = (ac * ap).sum(-1); d00 = (ab * ab).sum(-1); d01 = (ab * ac).sum(-1); d11 = (ac * ac).sum(-1)
        den = d00 * d11 - d01 * d01; v = (d11 * d1 - d01 * d2) / den; w = (d00 * d2 - d01 * d1) / den
        inside = (v >= 0) & (w >= 0) & (v + w <= 1)
        dpl = np.abs((ap * n).sum(-1)) / np.sqrt(nn)
        dmin = np.where(inside, dpl, np.inf)
        for (P0, P1) in ((A, B), (B, C), (C, A)):
            s = (P1 - P0)[None]; q = X - P0[None]; tt = np.clip((q * s).sum(-1) / (s * s).sum(-1), 0, 1)
            dmin = np.minimum(dmin, np.linalg.norm(q - tt[..., None] * s, axis=-1))
        out[i0:i0 + 512] = dmin.min(1)
    return out


def support_radius(M):
    corner = np.stack([np.where(np.array([(b >> d) & 1 for d in range(3)])[None, :] == 1, M.hi, M.lo) for b in range(8)], 1)
    d = np.linalg.norm(M.X[M.vn][:, :, None, :] - corner[:, None, :, :], axis=-1).max(2)       # (ne, 27)
    rho = np.zeros(M.nn); np.maximum.at(rho, M.vn.ravel(), d.ravel()); return rho


def depth_weight(G):
    """C5's rule: w_i = s(clip(depth_i / rho_i, 0, 1)); depth 0 outside H; the body lies in H (onebody: inside_H holds c)"""
    M = G.M; X = M.X; rr = np.linalg.norm(X - G.c, axis=1); near = np.nonzero(rr < G.rout + 1e-9)[0]
    inH = np.zeros(M.nn, bool); inH[near] = inside_H(G, X[near])
    dep = np.zeros(M.nn); q = np.nonzero(inH)[0]
    if len(q):
        dep[q] = tri_dist(X[q], G.tri)
    rho = support_radius(M); s = np.clip(dep / rho, 0, 1); return s * s * (3 - 2 * s), dict(n_inH=int(inH.sum()), dep_max=float(dep.max()))


def hold_depth(G, b, mco, form=None):
    w, inf = depth_weight(G); h = _hold_w(G, b, mco, w, mtheta(G), form=form); h['info'].update(weight='depth', **inf); return h


# ------------------------------------------------------------------ 3. arm S: the slaving map and the lift
def _outer_tables(G):
    """outer cells (rim cells, core.Geo's order), their nine top nodes (R-local), the triangle -> (cell position, table k)"""
    rc = np.nonzero(G.cl == G.Kf - 1)[0]; topa = np.array([9 * i + 3 * j + 2 for i in range(3) for j in range(3)])
    top = G.ridx[G.vnR[rc][:, topa]]                                    # (nf, 9) R-local ids
    ie = np.unique(top); eidx = -np.ones(G.nR, int); eidx[ie] = np.arange(len(ie))
    loc = {int(a): li for li, a in enumerate(topa)}                     # hat id -> top-local index
    tv = np.array([[loc[int(a)] for a in F.TOP[k]] for k in range(8)])  # (8, 3) top-local index of each triangle vertex
    return rc, top, ie, eidx, tv


def _bary(Tri, X):
    a, b, c = Tri; v0, v1, v2 = b - a, c - a, X - a
    d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1; d20, d21 = v2 @ v0, v2 @ v1; den = d00 * d11 - d01 * d01
    v = (d11 * d20 - d01 * d21) / den; w = (d00 * d21 - d01 * d20) / den; return np.c_[1 - v - w, v, w]


def slave_T(G):
    """T (n_end x nM): each end node's value from M's dofs (data pieces read M's wall nodes): the dual projection of g"""
    M = G.M; rc, top, ie, eidx, tv = _outer_tables(G); nf = len(rc)
    Mf = np.zeros((nf, 9, 9)); R_, C_, V_ = [], [], []
    for t in range(len(G.tri)):
        k, kk = divmod(t, 8); A = G.tri_area[t]; iv = tv[kk]
        Mf[k][np.ix_(iv, iv)] += A / 12 * (np.ones((3, 3)) + np.eye(3))
    for (t, e, X, w) in G.pieces:
        k, kk = divmod(t, 8); lam = _bary(G.tri[t], X); xi = 2 * (X - M.lo[e]) / (M.hi[e] - M.lo[e]) - 1
        NM = m.shape27(xi)[0]; f = (lam * w[:, None]).T @ NM                     # (3, 27)
        R_.append(np.repeat(9 * k + tv[kk], 27)); C_.append(np.tile(M.vn[e], 3)); V_.append(f.ravel())
    Bf = sp.csr_matrix((np.concatenate(V_), (np.concatenate(R_), np.concatenate(C_))), shape=(9 * nf, M.nn))
    d = Mf.sum(2)                                                            # d_e^f = int_f phi_e
    Rd = sp.block_diag([np.diag(d[k]) @ np.linalg.inv(Mf[k]) for k in range(nf)]).tocsr()
    Agg = sp.csr_matrix((np.ones(9 * nf), (eidx[top.ravel()], np.arange(9 * nf))), shape=(len(ie), 9 * nf))
    D = Agg @ d.ravel(); T = sp.diags(1.0 / D) @ Agg @ Rd @ Bf
    return T.tocsr(), ie, dict(n_end=int(len(ie)), nf=int(nf), T_width=int(np.diff(T.indptr).max()),
                               T_neg_share=float((T.data < 0).mean()), rowsum_dev=float(np.abs(np.asarray(T.sum(1)).ravel() - 1).max()),
                               Mf_cond_max=float(max(np.linalg.cond(Mf[k]) for k in range(nf))))


def slave_S(G, T, ie):
    """S (3 nsc x 3 n_red): z = S z_red, the end nodes' components = T applied to M's; kept full-dof index"""
    nM = G.M.nn; nd = 3 * G.nsc; endd = np.zeros(nd, bool); endd[(3 * (nM + ie)[:, None] + np.arange(3)).ravel()] = True
    kept = np.nonzero(~endd)[0]; red = -np.ones(nd, int); red[kept] = np.arange(len(kept)); Tc = T.tocoo()
    R_, C_, V_ = [kept], [np.arange(len(kept))], [np.ones(len(kept))]
    for k in range(3):
        R_.append(3 * (nM + ie[Tc.row]) + k); C_.append(red[3 * Tc.col + k]); V_.append(Tc.data)
    return sp.csr_matrix((np.concatenate(V_), (np.concatenate(R_), np.concatenate(C_))), shape=(nd, len(kept))), kept


def lift_ops(G):
    """per outer cell (rows 9 k + 3 i + c): Lift u = (1/V) int_top (g - u_R)_i n_c over the cell's 8 triangles (g on its pieces,
    u_R linear from the end nodes); Dg u = int_cell d_c u_i (the fold's storage rule); V the cell volumes"""
    M = G.M; nM = M.nn; rc, top, ie, eidx, tv = _outer_tables(G); nf = len(rc)
    S = F.storage(G, rc); V = S['W'].sum(1); R = S['R']; Ji = np.linalg.inv(S['J'])
    dN = np.einsum('pad,epdc->epac', R['D'], Ji); IG = np.einsum('ep,epac->eac', S['W'], dN)     # (nf, 27, 3)
    i3 = np.arange(3); R_, C_, V_ = [], [], []
    nodes = nM + G.ridx[G.vnR[rc]]                                                                # (nf, 27)
    rows = 9 * np.arange(nf)[:, None, None, None] + 3 * i3[None, None, :, None] + i3[None, None, None, :]   # (nf,1,3,3)
    cols = 3 * nodes[:, :, None, None] + i3[None, None, :, None]                                  # (nf,27,3,1)
    vals = np.broadcast_to(IG[:, :, None, :], (nf, 27, 3, 3))
    Dg = sp.csr_matrix((vals.ravel(), (np.broadcast_to(rows, vals.shape).ravel(), np.broadcast_to(cols, vals.shape).ravel())), shape=(9 * nf, 3 * G.nsc))
    LR, LC, LV = [], [], []
    for (t, e, X, w) in G.pieces:                     # + int g x n: M's trace on the piece
        k = t // 8; f = m.shape27(2 * (X - M.lo[e]) / (M.hi[e] - M.lo[e]) - 1)[0].T @ w; n = G.tri_n[t]
        for i in range(3):
            for c in range(3):
                LR.append(np.full(27, 9 * k + 3 * i + c)); LC.append(3 * M.vn[e] + i); LV.append(f * n[c] / V[k])
    for t in range(len(G.tri)):                       # - int u_R x n: linear from the triangle's three end nodes
        k, kk = divmod(t, 8); n = G.tri_n[t]; vn = nM + top[k][tv[kk]]
        for i in range(3):
            for c in range(3):
                LR.append(np.full(3, 9 * k + 3 * i + c)); LC.append(3 * vn + i); LV.append(np.full(3, -G.tri_area[t] / 3 * n[c] / V[k]))
    Lf = sp.csr_matrix((np.concatenate(LV), (np.concatenate(LR), np.concatenate(LC))), shape=(9 * nf, 3 * G.nsc))
    return Lf, Dg, V


def form_matrix(b, form=None):
    """C (9 x 9) of the viscous form on the gradient A_ic = d_c u_i (vec index 3 i + c): c_L A:B + c_TG A:B^T + c_DD trA trB"""
    cL, cT, cD = viscous(b, form); C = np.zeros((9, 9))
    for i in range(3):
        for c in range(3):
            C[3 * i + c, 3 * i + c] += cL; C[3 * i + c, 3 * c + i] += cT
            if i == c:
                for j in range(3):
                    C[3 * i + i, 3 * j + j] += cD
    return C


def k_lift(G, b, form=None, ops=None):
    Lf, Dg, V = lift_ops(G) if ops is None else ops; nf = len(V); C = form_matrix(b, form)
    Cb = sp.kron(sp.eye(nf), C).tocsr(); CV = sp.kron(sp.diags(V), C).tocsr()
    KL = Lf.T @ Cb @ Dg; KL = KL + KL.T + Lf.T @ CV @ Lf
    return ((KL + KL.T) * 0.5).tocsr()


def build_S(G, A, b, form=None, lift=True):
    """arm S on a built pose (A from core.assemble on Geo(..., rim 'fold'), kout 'point'): T, S, K_S, Mass_S, dir_red"""
    T, ie, tinf = slave_T(G); Sm, kept = slave_S(G, T, ie); ops = lift_ops(G)
    Kf = A['K'] + (k_lift(G, b, form, ops) if lift else 0)
    return dict(T=T, ie=ie, S=Sm, kept=kept, Kfull=Kf.tocsr(), K=(Sm.T @ Kf @ Sm).tocsr(), Mass=(Sm.T @ A['Mass'] @ Sm).tocsr(),
                dir=A['dir'][kept], info=tinf, ops=ops)


def typed_dir(G, A):
    """ST's data mask: the build's dir plus the wall-ended end nodes (all three components); free end nodes stay unknowns"""
    nM = G.M.nn; ie = np.nonzero(G.layR == G.nl)[0]; X = G.XR[G.rn[ie]]; M = G.M
    lo = np.array([M.xe[0], M.ye[0], M.ze[0]]); hi = np.array([M.xe[-1], M.ye[-1], M.ze[-1]])
    onw = ((X == lo) | (X == hi)).any(1); d = A['dir'].copy(); d[(3 * (nM + ie[onw])[:, None] + np.arange(3)).ravel()] = True
    return d, int(onw.sum())


def _ray_hats(z):
    """the hats of the skin-ray map (onebody): z = (xi1, xi2, t); x(z) = sum_a N_a(xi1, xi2, -1) X_a - t u, the 27 skin-cell nodes
    and u as a 28th node with hat -t (engine.locate.newton's form: N (p, 28), dN (p, 28, 3))"""
    N, dN = m.shape27(np.c_[z[:, :2], -np.ones(len(z))]); dN = dN.copy(); dN[:, :, 2] = 0.0
    du = np.zeros((len(z), 1, 3)); du[:, 0, 2] = -1.0
    return np.c_[N, -z[:, 2]], np.concatenate([dN, du], 1)


def inside_skin(G, P, k=24):
    """the body test of the 'newton' locate (onebody, wave 84): inside the body iff inside R's Q2 skin, the body's one description
    (the cl == 0 cells' face xi3 = -1, the map R's cells use). Along the point's own ray from c, u = (P - c) / |P - c|: the skin face
    the ray crosses, by Newton (engine.locate.newton, with its verdict) on x(xi1, xi2, -1) - t u = c from (0, 0, |face centre - c|),
    candidates the k skin faces nearest by direction, then every other face; a face takes the ray when its Newton converged with
    |xi1|, |xi2| <= 1 + TIE and t > 0, and t is the skin's radius along u. Inside iff |P - c| <= t; c itself is inside (the skin
    is a radial graph about c: core.skin_gap's cos_min > 0 on every build). The test reads the skin at every depth; seam84's
    Newton on the cell map extended below the skin (xi3 < -1) degenerates toward c and served only nodes outside r = 1.
    Returns inside and V: verdict in / out (the ray's face found, the point beyond it) / open (no face took the ray: the hold
    stops loudly), counts, and rho (t a point; nan when open)"""
    from scipy.spatial import cKDTree
    from .hold import vrec
    from . import locate as L
    sk = np.nonzero(G.cl == 0)[0]; n = len(P); c = np.asarray(G.c, float); T = L.Tally(n); cell = -np.ones(n, int)
    inside = np.zeros(n, bool); hit = np.zeros(n, bool); rho = np.full(n, np.nan)
    d = np.asarray(P, float) - c; r = np.linalg.norm(d, axis=1); ctr = r == 0
    hit[ctr] = True; inside[ctr] = True; rho[ctr] = 0.0
    u = np.zeros_like(d); u[~ctr] = d[~ctr] / r[~ctr, None]
    Xf = G.XR[G.vnR[sk]]; fc = Xf[:, 12] - c; rf = np.linalg.norm(fc, axis=1); tree = cKDTree(fc / rf[:, None])   # node 12: the face centre
    for kk in sorted({min(k, len(sk)), len(sk)}):                     # the k nearest faces first, then every other face
        todo0 = np.nonzero(~hit)[0]
        if not len(todo0):
            break
        _, nb = tree.query(u[todo0], k=kk); nb = np.asarray(nb).reshape(len(todo0), -1)
        for j in range(0 if kk == min(k, len(sk)) else min(k, len(sk)), kk):
            sel = np.nonzero(~hit[todo0])[0]
            if not len(sel):
                break
            todo = todo0[sel]; cc = nb[sel, j]
            Xs = np.concatenate([Xf[cc], u[todo][:, None, :]], 1)
            z, res, cv, nit, dead, fl = L.newton(_ray_hats, Xs, np.broadcast_to(c, (len(todo), 3)), np.c_[np.zeros((len(todo), 2)), rf[cc]])
            tk = cv & (np.abs(z[:, :2]).max(1) <= 1 + L.TIE) & (z[:, 2] > 0)
            T.add(todo, sk[cc], res, cv, nit, fl, tk)
            hit[todo[tk]] = True; rho[todo[tk]] = z[tk, 2]; cell[todo[tk]] = sk[cc[tk]]
    inside |= hit & ~ctr & (r <= rho)
    V = vrec(T, np.where(inside, cell, -1)); v = np.where(inside, L.IN, np.where(hit, L.OUT, L.OPEN))
    V.update(verdict=v, counts={x: int((v == x).sum()) for x in (L.IN, L.OUT, L.OPEN)}, rho=rho, n_centre=int(ctr.sum()))
    return inside, V
