"""fold (fold84, wave 84 B1): R's outer cell with a folded top (DESIGN_W82_LAYOUT 2.1-2.4), an arm beside the build's Q2 rim.

The outer cell keeps its 27 Q2 hats and its inner and side faces; its map is x = Q2 map + zeta (T - Q), T the 8 flat triangles
through the cell's nine end nodes (core.Geo's table diagonals), Q the Q2 surface through them, zeta = (xi3 + 1) / 2. The hats are
folded with the geometry (toy2, D2 4.6): N~_a = N_a + zeta (P_ij - q_i q_j) for the nine top nodes, P_ij the P1 hat of the 3 x 3
top lattice on the 8 triangles. The cell is then isoparametric: x = sum_a X_a N~_a, and a linear field lies in its space.

Also here: the column layout (end nodes on the columns at r_e = min(F, duct-wall hit)), the fold's storage rule and its
read-outs (L1: storage region against H, det J, closure per hat; the det J sweep through the floor), and L2's end-node arms:
N on R's end nodes towards M's trace (ii) and the end nodes slaved to M's trace (iii, one fixed gather).
Module imports: geo and H80 only. core, dg and hold call this module lazily when Geo's rim is 'fold' (no import cycle)."""
import sys
import numpy as np
import numpy.polynomial.legendre as npl
import scipy.sparse as sp
from . import H80_DIR
if H80_DIR not in sys.path:
    sys.path.insert(0, H80_DIR)
import s3h80 as m   # noqa: E402
from . import geo as g   # noqa: E402

# ------------------------------------------------------------------ the top lattice's 8 triangles (core.Geo's rim table order)
TR = []
for _sa in range(2):
    for _sb in range(2):
        _q = [(_sa, _sb), (_sa + 1, _sb), (_sa + 1, _sb + 1), (_sa, _sb + 1)]
        for _t in ((0, 1, 2), (0, 2, 3)):
            TR.append([_q[_t[0]], _q[_t[1]], _q[_t[2]]])
TV = np.array([[[i - 1.0, j - 1.0] for (i, j) in T] for T in TR])           # (8, 3, 2) vertices in (xi1, xi2)
TOP = np.array([[9 * i + 3 * j + 2 for (i, j) in T] for T in TR])           # (8, 3) top-node hat of each vertex
_AI = [np.linalg.inv(np.array([TV[k][1] - TV[k][0], TV[k][2] - TV[k][0]]).T) for k in range(8)]
_DL = [np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]]) @ _AI[k] for k in range(8)]   # (3, 2) grad of each barycentric

NT, NZ, NTF = 10, 5, 6        # declared: storage rule Duffy(10) x Gauss(5) a wedge (degree 18 in (s,t), 9 in zeta: the mass
#                               integrand); the zeta = 1/2 sub-face rule Duffy(6) (degree 10: hats x cofactor normal there)


def tri_of(x1, x2):
    """the table triangle holding (xi1, xi2); on a lattice line it returns a triangle containing that line"""
    s2 = np.asarray(x1, float) + 1.0; t2 = np.asarray(x2, float) + 1.0
    i = np.clip(np.floor(s2), 0, 1).astype(int); j = np.clip(np.floor(t2), 0, 1).astype(int)
    ls = s2 - i; lt = t2 - j
    return 2 * (2 * i + j) + np.where(ls >= lt, 0, 1)


def hats(xi, k):
    """folded hats at reference points xi (n, 3), each on wedge k (n,) or one k: N~ (n, 27) and dN~/dxi (n, 27, 3).
    Off the point's own triangle the wedge's polynomial extension is used (the Newton locate needs it)."""
    xi = np.asarray(xi, float); n = len(xi); k = np.broadcast_to(np.asarray(k, int), (n,))
    N, D = m.shape27(xi); Na, Da = m.q2(xi[:, 0]); Nb, Db = m.q2(xi[:, 1]); z = (xi[:, 2] + 1) / 2
    Nt = N.copy(); Dt = D.copy()
    P = np.zeros((n, 3, 3)); dP = np.zeros((n, 3, 3, 2))
    for kk in np.unique(k):
        sel = np.nonzero(k == kk)[0]; V = TV[kk]
        l12 = (xi[sel, :2] - V[0]) @ _AI[kk].T; lam = np.c_[1 - l12.sum(1), l12]
        for v, (i, j) in enumerate(TR[kk]):
            P[sel, i, j] = lam[:, v]; dP[sel, i, j] = _DL[kk][v]
    for i in range(3):
        for j in range(3):
            a = 9 * i + 3 * j + 2; qq = Na[:, i] * Nb[:, j]
            Nt[:, a] += z * (P[:, i, j] - qq)
            Dt[:, a, 0] += z * (dP[:, i, j, 0] - Da[:, i] * Nb[:, j])
            Dt[:, a, 1] += z * (dP[:, i, j, 1] - Na[:, i] * Db[:, j])
            Dt[:, a, 2] += 0.5 * (P[:, i, j] - qq)
    return Nt, Dt


# ------------------------------------------------------------------ seam3d-h2: per-cell fold weights (core.Geo.foldw, seam 'H2')
BOTN = np.array([9 * i + 3 * j for i in range(3) for j in range(3)])    # the bottom lattice's hats, lattice index 3 i + j
TOPN = BOTN + 2                                                         # the top lattice's
NTF_H2 = 8      # declared (seam3d-h2): an H2 cell's Gram sub-faces at constant xi3 (bottom, zeta 1/2, top), Duffy(8) a half (degree
#                 14: H2's hats are degree 5 there, the cofactor normal 8, so hats x normal and x (x) n are 13); NTF stays the I cell's
NS_H2 = 5       # its side sub-faces: Gauss 5 along the lattice (degree 9: hats 3 x normal 5 = 8) x Gauss 3 in xi3 (degree 5: 2 + 3)
NTD_H2 = 10     # the DG faces (the P1 test x hats x normal): Duffy(10) on a constant-xi3 face (degree 18 = 5 + 5 + 8)
NSD_H2 = 6      # and Gauss 6 each way on a side face's half (degree 11 = 3 + 3 + 5 along the lattice; 7 in xi3)


def fold_parts(xi, k):
    """the pieces of the folded hats at reference points xi (n, 3) on table triangles k (n,) or one k: the Q2 hats N0 (n, 27),
    D0 (n, 27, 3), the 3 x 3 lattice's P1 hats P (n, 9) and their xi-gradients dP (n, 9, 2) (the triangle's polynomial, also off it),
    F = P - q (q the Q2 face hats q_i q_j) and dF (n, 9, 2), z = (xi3 + 1) / 2"""
    xi = np.asarray(xi, float); n = len(xi); k = np.broadcast_to(np.asarray(k, int), (n,))
    N0, D0 = m.shape27(xi); Na, Da = m.q2(xi[:, 0]); Nb, Db = m.q2(xi[:, 1])
    P = np.zeros((n, 9)); dP = np.zeros((n, 9, 2))
    for kk in np.unique(k):
        sel = np.nonzero(k == kk)[0]; l12 = (xi[sel, :2] - TV[kk][0]) @ _AI[kk].T; lam = np.c_[1 - l12.sum(1), l12]
        for v, (i, j) in enumerate(TR[kk]):
            P[sel, 3 * i + j] = lam[:, v]; dP[sel, 3 * i + j] = _DL[kk][v]
    q = (Na[:, :, None] * Nb[:, None, :]).reshape(n, 9)
    dq = np.stack([(Da[:, :, None] * Nb[:, None, :]).reshape(n, 9), (Na[:, :, None] * Db[:, None, :]).reshape(n, 9)], -1)
    return dict(N0=N0, D0=D0, P=P, dP=dP, F=P - q, dF=dP - dq, z=(xi[:, 2] + 1) / 2)


STD_K = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 1.0], [0.0, 0.0]])   # the standard outer cell: c_b = 0, c_t = zeta (hats)


def hats_w(xi, k, ph, K, parts=None):
    """the folded hats with per-cell fold weights (team90 K2's H2, core.Geo.foldw = (phi, K)): on the cell's bottom lattice the
    weight c_b = a_b(z) + b_b(z) Phi, on its top c_t = a_t(z) + b_t(z) Phi, z = (xi3 + 1) / 2, Phi = sum_kl P_kl phi_kl the P1
    interpolant of the columns' phi on the point's triangle (its polynomial off it, as hats); a, b linear in z, K = [a_b, b_b, a_t,
    b_t] x [z = 0, z = 1] (4, 2). N~_a = N_a + c (P_a - q_a) for a node of that lattice; derivatives by the product rule (d/dxi =
    b dPhi (P - q) + c d(P - q), d/dxi3 = dc/dz (P - q) / 2). ph (9,) and K (4, 2) for one cell, or (n, 9) and (n, 4, 2) per point.
    K = STD_K with phi 0 is the standard outer cell (hats' map; its consumers take hats itself: fold_groups). Isoparametric for any
    weights (sum_a (P_a - q_a) = 0): sum N~ = 1, a linear field stays in the space. parts: fold_parts(xi, k)"""
    Pt = fold_parts(xi, k) if parts is None else parts
    P, dP, F, dF, z = Pt['P'], Pt['dP'], Pt['F'], Pt['dF'], Pt['z']; n = len(z)
    Nt = Pt['N0'].copy(); Dt = Pt['D0'].copy()
    ph = np.broadcast_to(np.asarray(ph, float), (n, 9)); K = np.broadcast_to(np.asarray(K, float), (n, 4, 2)); anyp = bool(ph.any())
    Phi = np.einsum('pl,pl->p', P, ph); dPhi = np.einsum('pld,pl->pd', dP, ph)
    for (ia, ib), nodes in (((0, 1), BOTN), ((2, 3), TOPN)):
        a0, a1, b0, b1 = K[:, ia, 0], K[:, ia, 1], K[:, ib, 0], K[:, ib, 1]
        if not (a0.any() or a1.any() or (anyp and (b0.any() or b1.any()))):
            continue
        be = b0 + (b1 - b0) * z; c = (a0 + (a1 - a0) * z) + be * Phi; dcz = (a1 - a0) + (b1 - b0) * Phi
        Nt[:, nodes] += c[:, None] * F
        Dt[:, nodes, :2] += (be[:, None] * dPhi)[:, None, :] * F[:, :, None] + c[:, None, None] * dF
        Dt[:, nodes, 2] += 0.5 * dcz[:, None] * F
    return Nt, Dt


def coef_range(ph, K, z0=0.0, z1=1.0):
    """the range of each lattice's weight c = a(z) + b(z) Phi over z in [z0, z1] and Phi in [min phi, max phi] (bilinear: its
    corners): (lo, hi) each (2,) for (bottom, top); one cell (ph (9,), K (4, 2)) or rows ((e, 9), (e, 4, 2)) -> (e, 2)"""
    ph = np.asarray(ph, float); K = np.asarray(K, float); pr = (ph.min(-1), ph.max(-1)); out = []
    for ia, ib in ((0, 1), (2, 3)):
        cs = [(K[..., ia, 0] + (K[..., ia, 1] - K[..., ia, 0]) * zz) + (K[..., ib, 0] + (K[..., ib, 1] - K[..., ib, 0]) * zz) * pp
              for zz in (z0, z1) for pp in pr]
        out.append((np.min(cs, 0), np.max(cs, 0)))
    return np.stack([o[0] for o in out], -1), np.stack([o[1] for o in out], -1)


def mirror_w(ph, K):
    """the weights of a cell turned inside out (its radial layers swapped, z -> 1 - z): bottom and top exchanged, each reversed in z"""
    return ph, np.asarray(K)[..., [2, 3, 0, 1], ::-1].copy()


def rule_hats(R, ph, K):
    """a rule's (dict with xi, k, N, D: wedge_rule, _rff) hats for one group of fold_groups: its own N, D (today's hats) when ph is
    None, else hats_w with that cell's weights (the rule's fold_parts kept on it)"""
    if ph is None:
        return R['N'], R['D']
    if 'parts' not in R:
        R['parts'] = fold_parts(R['xi'], R['k'])
    return hats_w(R['xi'], R['k'], ph, K, R['parts'])


def is_std(ph, K):
    """rows of weights that are the standard outer cell's (phi 0, c_b 0, c_t = zeta: hats)"""
    K = np.asarray(K)
    return ~(np.asarray(ph) != 0).any(-1) & (K[..., 0, :] == 0).all(-1) & (K[..., 2, 0] == 0) & (K[..., 2, 1] == 1)


def cell_hats(G, e, xi, k):
    """the folded hats of folded cell e (index into G.fc) at points xi on triangles k: hats for the standard outer cell (and every
    cell when G has no per-cell weights), else hats_w with the cell's weights"""
    fw = getattr(G, 'foldw', None)
    if fw is None or is_std(fw[0][e], fw[1][e]):
        return hats(xi, k)
    return hats_w(xi, k, fw[0][e], fw[1][e])


def point_w(G, cells):
    """the fold weights (phi (n, 9), K (n, 4, 2)) of points' cells (indices into G.fc), or None when every one is the standard outer cell
    (today's hats: the default's arithmetic)"""
    fw = getattr(G, 'foldw', None)
    if fw is None:
        return None
    ph, Kw = fw[0][cells], fw[1][cells]
    return None if is_std(ph, Kw).all() else (ph, Kw)


def _gl01(n):
    x, w = npl.leggauss(n); return (x + 1) / 2, w / 2


def duffy(n):
    """positive Duffy rule on (0,0),(1,0),(1,1): points (a, a b), weights wa wb a (sum 1/2); exact to total degree 2n - 2"""
    u, wu = _gl01(n); A, Bv = np.meshgrid(u, u, indexing='ij'); WA, WB = np.meshgrid(wu, wu, indexing='ij')
    return np.c_[A.ravel(), (A * Bv).ravel()], (WA * WB * A).ravel()


def tri_pts(k, n):
    """Duffy points on table triangle k in (xi1, xi2), weights in xi-area"""
    V = TV[k]; Bm = np.array([V[1] - V[0], V[2] - V[1]]).T; TP, TW = duffy(n)
    return V[0] + TP @ Bm.T, TW * abs(np.linalg.det(Bm))


_RULE = {}


def wedge_rule(nt=NT, nz=NZ):
    """the fold's storage rule on the reference cube: 8 wedges x Duffy(nt) x Gauss(nz); xi, w (sum 8), k, N~, dN~"""
    key = (nt, nz)
    if key not in _RULE:
        zx, zw = npl.leggauss(nz); X, W, K = [], [], []
        for k in range(8):
            P2, W2 = tri_pts(k, nt)
            for z, wz in zip(zx, zw):
                X.append(np.c_[P2, np.full(len(P2), z)]); W.append(W2 * wz); K.append(np.full(len(P2), k))
        xi = np.vstack(X); w = np.concatenate(W); k = np.concatenate(K); Nt, Dt = hats(xi, k)
        _RULE[key] = dict(xi=xi, w=w, k=k, N=Nt, D=Dt)
    return _RULE[key]


def outer_cells(G):
    return np.nonzero(G.cl == G.Kf - 1)[0]


def folded_cells(G):
    """seam3d-h2: the cells built on the fold's rule (indices into G.fc): core.Geo's mask G.folded (the outer cells; under seam 'H2'
    also every cell of a column with phi > 0); the outer cells when G has none"""
    f = getattr(G, 'folded', None)
    return outer_cells(G) if f is None else np.nonzero(f)[0]


def fold_groups(G, cells, w=None):
    """seam3d-h2: the cells (positions j in cells) grouped by their folded hats: [(j, phi, K)], None for the standard outer cell
    (hats, today's arithmetic), else one H2 cell's weights (hats_w) each. Without per-cell weights (G.foldw None, the default), or
    when every cell is standard, one group with j = slice(None). w: (phi, K) rows for cells in place of G.foldw's (check_cells' plant)"""
    if w is None:
        fw = getattr(G, 'foldw', None)
        if fw is None:
            return [(slice(None), None, None)]
        w = (fw[0][cells], fw[1][cells])
    ph, K = w; std = is_std(ph, K)
    if std.all():
        return [(slice(None), None, None)]
    return ([(np.nonzero(std)[0], None, None)] if std.any() else []) + [(np.array([j]), ph[j], K[j]) for j in np.nonzero(~std)[0]]


def storage(G, cells=None, nt=NT, nz=NZ, X=None, w=None):
    """the fold's storage rule on folded cells (indices into G.fc; default every folded cell, the outer cells without seam 'H2'):
    x (e, p, 3), W = w det J osg (e, p), J, the rule, grp (fold_groups: each group's hats are rule_hats(R, ph, Kw)).
    seam3d-h2: X (e, 27, 3) and w = (ph, Kw) in place of the cells' own (check_cells' plant)"""
    cells = folded_cells(G) if cells is None else cells
    R = wedge_rule(nt, nz); X = G.XR[G.vnR[cells]] if X is None else X; grp = fold_groups(G, cells, w)
    J = np.empty((len(cells), len(R['w']), 3, 3)); x = np.empty((len(cells), len(R['w']), 3))
    for j, ph, Kw in grp:
        N, D = rule_hats(R, ph, Kw); J[j] = np.einsum('eac,pad->epcd', X[j], D); x[j] = np.einsum('eac,pa->epc', X[j], N)
    det = np.linalg.det(J) * G.osg[cells][:, None]
    return dict(cells=cells, x=x, J=J, det=det, W=R['w'][None] * det, R=R, grp=grp)


def mass_outer(G, mco):
    """the folded cells' Mass on the fold's storage rule with their folded hats: (vals, rows, cols) for core.assemble"""
    S = storage(G); R = S['R']; nM = G.M.nn
    Me = np.empty((len(S['cells']), 27, 27))
    for j, ph, Kw in S['grp']:
        N = rule_hats(R, ph, Kw)[0]; Me[j] = np.einsum('ep,pa,pb->eab', S['W'][j], N, N) * mco
    nodes = nM + G.ridx[G.vnR[S['cells']]]
    return (Me.ravel(), np.repeat(nodes, 27, axis=1).ravel(), np.tile(nodes, (1, 27)).ravel())


def k_outer(G, chunk=16, closure=False):
    """the folded cells' viscous blocks integrated pointwise on the fold's storage rule (the Gram cell's alternative,
    Geo.kout = 'point'): P[k][l] = int d_k N~_a d_l N~_b, as sparse (nsc, nsc) blocks to add to core.assemble's P.
    closure (fold85): also the cells' closure on the same rule, g[a, k] = int d_k N~_a and ga = int |d_k N~_a| (nsc, 3), which
    core.assemble takes in place of the Gram sub-cells' face sums when the outer cells are pointwise. seam3d-h2: every folded
    cell (G.folded), each with its own hats"""
    oc = folded_cells(G); nM = G.M.nn; R = wedge_rule(); out = [[None] * 3 for _ in range(3)]; acc = [[[] for _ in range(3)] for _ in range(3)]
    gk = np.zeros((G.nsc, 3)); ga = np.zeros((G.nsc, 3)); nodes = nM + G.ridx[G.vnR[oc]]
    for i0 in range(0, len(oc), chunk):
        cc = oc[i0:i0 + chunk]; S = storage(G, cc); Ji = np.linalg.inv(S['J'])
        dN = np.empty(Ji.shape[:2] + (27, 3))
        for j, ph, Kw in S['grp']:
            dN[j] = np.einsum('pad,epdc->epac', rule_hats(R, ph, Kw)[1], Ji[j])         # (e, p, 27, 3)
        for k in range(3):
            A = (dN[..., k] * S['W'][..., None]).transpose(0, 2, 1)
            for l in range(k, 3):
                acc[k][l].append(A @ dN[..., l])
        if closure:
            nd = nodes[i0:i0 + chunk]
            np.add.at(gk, nd, np.einsum('ep,epak->eak', S['W'], dN)); np.add.at(ga, nd, np.einsum('ep,epak->eak', np.abs(S['W']), np.abs(dN)))
    r_ = np.repeat(nodes, 27, axis=1).ravel(); c_ = np.tile(nodes, (1, 27)).ravel()
    for k in range(3):
        for l in range(k, 3):
            out[k][l] = sp.csr_matrix((np.concatenate(acc[k][l]).ravel(), (r_, c_)), shape=(G.nsc, G.nsc))
        for l in range(k):
            out[k][l] = out[l][k].T.tocsr()
    return (out, gk, ga) if closure else out


def grad_split(G, gr, U):
    """the rim layer's Gram sub-cell gradients of fields U (3 nsc, nv): energy share of the skew part, sum V |skew|^2 / V |grad|^2,
    over the rim layer's sub-cells (cell-mean gradients; exact averages on the fold)"""
    U = np.atleast_2d(U.T).T; out = []
    for j in range(U.shape[1]):
        u = U[:, j].reshape(-1, 3); Gd = np.stack([np.stack([gr['Sig'][k] @ u[:, c] for k in range(3)], 1) for c in range(3)], 1)   # (sub, c, k)
        Gd /= gr['V'][:, None, None]; Wk = 0.5 * (Gd - Gd.transpose(0, 2, 1)); V = np.abs(gr['V'])
        out.append(float((V * (Wk ** 2).sum((1, 2))).sum() / max((V * (Gd ** 2).sum((1, 2))).sum(), 1e-300)))
    return out


# ------------------------------------------------------------------ the Gram sub-cells on the folded outer cell (core.gram's arm)
def _ref_faces_fold(h2=False):
    """core.ref_faces with folded geometry: the zeta = 1/2 sub-faces split on the table diagonal (Duffy(NTF) on each half);
    every face padded to one point count with zero weights. Returns P (48, NP, 3), w (48, NP), k (48, NP), cor, (s, d, side).
    seam3d-h2 (h2): the table for a build with H2 cells: every sub-face at constant xi3 (an H2 cell's bottom and top kink on the
    diagonals too) split on the diagonal with Duffy(NTF_H2), the side sub-faces Gauss NS_H2 along the lattice x Gauss 3 in xi3"""
    gx, gw = npl.leggauss(3); g5x, g5w = npl.leggauss(NS_H2); faces = []
    for s in range(8):
        ss = ((s >> 2) & 1, (s >> 1) & 1, s & 1)
        for d in range(3):
            d1, d2 = (d + 1) % 3, (d + 2) % 3
            for side in (0, 1):
                v = -1 + ss[d] + side
                if d == 2 and (v == 0 or h2):
                    P, w = [], []
                    for u in (0, 1):
                        kk = 2 * (2 * ss[0] + ss[1]) + u; P2, W2 = tri_pts(kk, NTF_H2 if h2 else NTF)
                        P.append(np.c_[P2, np.full(len(P2), float(v))]); w.append(W2)
                    P = np.vstack(P); w = np.concatenate(w)
                elif h2:
                    (x1, w1), (x2, w2) = [(gx, gw) if dd == 2 else (g5x, g5w) for dd in (d1, d2)]
                    P = np.zeros((len(x1) * len(x2), 3)); P[:, d] = v
                    t1, t2 = np.meshgrid(-1 + ss[d1] + (x1 + 1) / 2, -1 + ss[d2] + (x2 + 1) / 2, indexing='ij')
                    P[:, d1] = t1.ravel(); P[:, d2] = t2.ravel(); w = np.outer(w1, w2).ravel() / 4
                else:
                    P = np.zeros((9, 3)); P[:, d] = v
                    t1, t2 = np.meshgrid(-1 + ss[d1] + (gx + 1) / 2, -1 + ss[d2] + (gx + 1) / 2, indexing='ij')
                    P[:, d1] = t1.ravel(); P[:, d2] = t2.ravel(); w = np.outer(gw, gw).ravel() / 4
                cor = []
                for a_ in (0, 1):
                    for b_ in (0, 1):
                        L = [0, 0, 0]; L[d] = v + 1; L[d1] = ss[d1] + a_; L[d2] = ss[d2] + b_; cor.append(9 * L[0] + 3 * L[1] + L[2])
                faces.append((s, d, side, P, w, cor))
    NP = max(len(f[4]) for f in faces)
    Pa = np.zeros((48, NP, 3)); wa = np.zeros((48, NP))
    for fi, f in enumerate(faces):
        n = len(f[4]); Pa[fi, :n] = f[3]; Pa[fi, n:] = f[3][0]; wa[fi, :n] = f[4]
    ka = tri_of(Pa[..., 0], Pa[..., 1])
    return faces, Pa, wa, ka, NP


_RFF = {}
_RFF_H2 = {}


def _rff(h2=False):
    """the Gram faces' table (_ref_faces_fold) with today's hats on its points; h2 (seam3d-h2) the H2 build's table, also carrying
    xi and k for rule_hats"""
    T = _RFF_H2 if h2 else _RFF
    if not T:
        faces, Pa, wa, ka, NP = _ref_faces_fold(h2); Nt, Dt = hats(Pa.reshape(-1, 3), ka.ravel())
        T.update(faces=faces, P=Pa, w=wa, k=ka, NP=NP, N=Nt, D=Dt)
        if h2:
            T.update(xi=Pa.reshape(-1, 3), k=ka.ravel())
    return T


def gram_fold(G, gcells, arm, plant=None):
    """core.gram on the folded outer cells: the same sub-cells, face matching, rim triangles reading m and outputs; only the
    sub-faces' geometry and hats are folded (and the zeta = 1/2 sub-faces split on the diagonal).
    seam3d-h2: gcells are core.assemble's folded cells; with per-cell weights (seam 'H2') the H2 table (_rff(h2)) for every cell,
    each H2 cell on its own hats (fold_groups); skin and rim typing as before"""
    M = G.M; nM = M.nn; Kf = G.Kf; ng = len(gcells); nsub = 8 * ng
    F_ = _rff(getattr(G, 'foldw', None) is not None); NP = F_['NP']; faces = F_['faces']; grp = fold_groups(G, gcells)
    pos = -np.ones(len(G.fc), int); pos[gcells] = np.arange(ng)
    Xs = G.XR[G.vnR[gcells]]
    x = np.empty((ng, 48 * NP, 3)); J = np.empty((ng, 48 * NP, 3, 3))                                # (ng, 48 NP, 3), (.., 3, 3)
    for j, ph, Kw in grp:
        N_, D_ = rule_hats(F_, ph, Kw); x[j] = np.einsum('pn,enk->epk', N_, Xs[j]); J[j] = np.einsum('pnd,enk->epkd', D_, Xs[j])
    keys, sub, typ, wn, xs = [], [], [], [], []
    for fi, (s, d, side, P, w, cor) in enumerate(faces):
        d1, d2 = (d + 1) % 3, (d + 2) % 3; sl = slice(NP * fi, NP * fi + NP)
        nv = np.cross(J[:, sl, :, d1], J[:, sl, :, d2]) * ((1 if side else -1) * G.osg[gcells])[:, None, None] * F_['w'][fi][None, :, None]
        wn.append(nv); xs.append(x[:, sl])
        keys.append(np.sort(G.vnR[gcells][:, cor], 1))
        isskin = (G.cl[gcells] == 0) & (d == 2) & (side == 0) & (((s >> 0) & 1) == 0)
        isrim = (G.cl[gcells] == Kf - 1) & (d == 2) & (side == 1) & ((s & 1) == 1)
        typ.append(np.where(isrim, 2, np.where(isskin, 1, 0)))
        sub.append(8 * np.arange(ng) + s)
    keys = np.stack(keys, 1).reshape(-1, 4); sub = np.stack(sub, 1).ravel(); typ = np.stack(typ, 1).ravel()
    wn = np.stack(wn, 1).reshape(-1, NP, 3); xs = np.stack(xs, 1).reshape(-1, NP, 3); wsc = np.tile(F_['w'], (ng, 1))
    cellof = np.repeat(np.arange(ng), 48); fidx = np.tile(np.arange(48), ng)
    keep = typ != 2
    uk, first, inv, cnt = np.unique(keys[keep], axis=0, return_index=True, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    kidx = np.nonzero(keep)[0]; owner = kidx[first]; nF = len(uk)
    isown = np.zeros(len(keys), bool); isown[owner] = True
    sgn = np.where(isown[kidx], 1.0, -1.0)
    if (cnt > 2).any():
        raise RuntimeError('a sub-face is shared by more than two sub-cells')
    unmatched = {int(t_): int(((cnt[inv] == 1) & (typ[kidx] == t_)).sum()) for t_ in (0, 1)}
    ow_w = wn[owner]; ow_x = xs[owner]; ow_c = cellof[owner]; ow_f = fidx[owner]
    nodes = G.vnR[gcells][ow_c]; col = nM + G.ridx[nodes]
    rows_, cols_, vals_ = [[], [], []], [[], [], []], [[], [], []]
    FR = np.empty((nF, 27, 3))
    for j, ph, Kw in grp:                                                   # each owner face on its owner cell's hats
        f_ = j if isinstance(j, slice) else np.nonzero(np.isin(ow_c, j))[0]
        NR = rule_hats(F_, ph, Kw)[0].reshape(48, NP, 27)[ow_f[f_]]; FR[f_] = np.einsum('fpk,fpa->fak', ow_w[f_], NR)
    for k in range(3):
        rows_[k].append(np.repeat(np.arange(nF), 27)); cols_[k].append(col.ravel()); vals_[k].append(FR[:, :, k].ravel())
    tri_sub = []; ntr = len(G.tri)
    tsum = np.zeros((ntr, 3)); txs = np.zeros((ntr, 3, 3)); tx1 = np.zeros(ntr); tabs = np.zeros(ntr)
    for ip, (t, e, X, w) in enumerate(G.pieces):
        if plant is not None and ip == plant:
            w = w * (1 + 1e-6)
        if getattr(M, 'kind', 'hex') == 'tet':                           # r2t: M's P2 hats on the piece
            f = M.hats(e, X)[0].T @ w
        else:
            xi = 2 * (X - M.lo[e]) / (M.hi[e] - M.lo[e]) - 1; NM, _ = m.shape27(xi); f = NM.T @ w
        for k in range(3):
            rows_[k].append(np.full(len(f), nF + t)); cols_[k].append(M.vn[e]); vals_[k].append(f * G.tri_n[t, k])
        W = float(w.sum()); tsum[t] += W * G.tri_n[t]; txs[t] += np.outer(G.tri_n[t], w @ X); tx1[t] += G.tri_n[t] @ (w @ X); tabs[t] += W
    for t in range(ntr):
        e, s = G.tri_own[t]; tri_sub.append(8 * pos[e] + s if pos[e] >= 0 else -1)
    tri_sub = np.array(tri_sub); okt = tri_sub >= 0
    Phi = [sp.csr_matrix((np.concatenate(vals_[k]), (np.concatenate(rows_[k]), np.concatenate(cols_[k]))), shape=(nF + ntr, G.nsc)) for k in range(3)]
    Inc = sp.csr_matrix((np.r_[sgn, np.ones(okt.sum())], (np.r_[sub[kidx], tri_sub[okt]], np.r_[inv, nF + np.nonzero(okt)[0]])), shape=(nsub, nF + ntr))
    fs = np.r_[ow_w.sum(1), tsum]; fxs = np.r_[np.einsum('fpk,fpl->fkl', ow_w, ow_x), txs]
    fx1 = np.r_[np.einsum('fpk,fpk->f', ow_w, ow_x), tx1]; fab = np.r_[np.linalg.norm(ow_w, axis=2).sum(1), tabs]
    Sw = Inc @ fs; Sx = (Inc @ fxs.reshape(-1, 9)).reshape(-1, 3, 3); V = (Inc @ fx1) / 3; Ab = abs(Inc) @ fab
    x0 = np.zeros((nsub, 3)); cntp = np.zeros(nsub)
    wpos = wsc[owner] > 0
    xm = (ow_x * wpos[:, :, None]).sum(1) / wpos.sum(1)[:, None]
    np.add.at(x0, sub[kidx], xm[inv]); np.add.at(cntp, sub[kidx], 1.0); x0 /= np.maximum(cntp, 1)[:, None]
    dia = np.cbrt(np.abs(V)) + 1e-300
    c1 = np.linalg.norm(Sw, axis=1) / Ab
    c2 = np.abs(Sx - np.einsum('ck,cl->ckl', Sw, x0) - V[:, None, None] * np.eye(3)).max((1, 2)) / (Ab * dia)
    Sig = [(Inc @ Phi[k]).tocsr() for k in range(3)]
    return dict(Sig=Sig, V=V, c1=c1, c2=c2, Ab=Ab, nsub=nsub, nF=nF, unmatched=unmatched, gcells=gcells, Inc=Inc, Phi=Phi,
                rimsub=np.unique(tri_sub[okt]), skin_sub=np.unique(sub[kidx][typ[kidx] == 1]), NP=NP)


# ------------------------------------------------------------------ R's DG rows on the folded outer cell (dg.build_Rdg's arm)
def dg_basis_fold(G, D):
    """dg_basis's V, centroid, second moment and whitening on the outer cells from the fold's storage rule (in place)"""
    S = storage(G); e = S['cells']; W = S['W']; x = S['x']
    V = W.sum(1); c = np.einsum('ep,epk->ek', W, x) / V[:, None]; d = x - c[:, None]
    C = np.einsum('ep,epi,epj->eij', W, d, d) / V[:, None, None]; lam, U = np.linalg.eigh(C)
    D['V'][e] = V; D['c'][e] = c; D['C'][e] = C
    D['W'][e] = np.einsum('eik,ek,ejk->eij', U, lam ** -0.5, U); D['Ch'][e] = np.einsum('eik,ek,ejk->eij', U, lam ** 0.5, U)
    D['aspect'][e] = np.sqrt(lam[:, 2] / lam[:, 0]); D['fold'] = True
    return D


def _side_rule(d, s, ng=5):
    """a folded side face (xi_d = s, d in 0, 1) in two halves along its lattice coordinate: points, weights (xi-area), the
    in-face directions o"""
    gx, gw = npl.leggauss(ng); o = [k for k in range(3) if k != d]; P, W = [], []
    for h0 in (-1.0, 0.0):
        a_, b_ = np.meshgrid(h0 + (gx + 1) / 2, gx, indexing='ij')
        Q = np.zeros((ng * ng, 3)); Q[:, d] = s; Q[:, o[0]] = a_.ravel(); Q[:, o[1]] = b_.ravel()
        P.append(Q); W.append(np.outer(gw / 2, gw).ravel())
    P = np.vstack(P); return P, np.concatenate(W), o


def _zface_rule(s, nt):
    """seam3d-h2: a face at constant xi3 = s over the eight table triangles (it kinks on their edges in an H2 cell), Duffy(nt) on
    each: points (8 nt^2, 3), weights (xi-area)"""
    P, W = [], []
    for k in range(8):
        P2, W2 = tri_pts(k, nt); P.append(np.c_[P2, np.full(len(P2), float(s))]); W.append(W2)
    return np.vstack(P), np.concatenate(W)


def build_Rdg_fold(G, D, bco, skip=None):
    """dg.build_Rdg with the outer cells folded: their volume term on the fold's storage rule with folded hats, their side faces
    folded and in halves (the kink at mid-edge), their inner face the unchanged Q2 face; the rim pieces as built.
    fro: the contributions come from rdg_parts_fold (the same entries in the same order); skip zeroes the planted cell's entries
    of every block of that face, as the face loop did before (the same values: bit for bit)"""
    from .adjoint import coo
    R_, C_, V_, faces, nface = rdg_parts_fold(G, D)
    if skip is not None:
        for k, sel in faces.get((skip[1], skip[2]), []):
            F = V_[k].reshape(len(sel), -1).copy(); F[sel == skip[0]] = 0.0; V_[k] = F.ravel()
    return coo(4 * len(G.fc), 3 * G.nsc, R_, C_, V_) * bco, nface


def rdg_parts_fold(G, D):
    """build_Rdg_fold's contributions in its own order: R_, C_, V_ (one array a block), faces {(d, s): [(block, sel), ...]} (a side
    face (d < 2) has two blocks: the Q2 face on the inner cells, the folded halves on the outer ones), nface (fro, for the planter).
    seam3d-h2: the folded cells are G.folded; with per-cell weights each H2 cell takes its own hats (its side halves on Gauss
    NSD_H2), a folded bottom (a weight not 0 at zeta 0) and a folded cell's top below the rim are folded faces on Duffy(NTD_H2) (_zface_rule);
    each such face is a block of its own (the planter zeroes every block of a face)"""
    from .dg import face_tabs, phi_at
    M = G.M; nM = M.nn; nRc = len(G.fc); nz = 3 * G.nsc; ar3 = np.arange(3); R_, C_, V_ = [], [], []
    oc = folded_cells(G); isout = np.zeros(nRc, bool); isout[oc] = True; faces = {}
    sv = 1.0 / np.sqrt(D['V']); gphi = np.zeros((nRc, 4, 3)); gphi[:, 1:, :] = D['W'] * sv[:, None, None]
    Na = np.einsum('eq,qa->ea', D['w0'], m.rule(5)['N'])
    S = storage(G); grp = S['grp']; fw = getattr(G, 'foldw', None)
    for j, ph, Kw in grp:
        Na[oc[j]] = np.einsum('ep,pa->ea', S['W'][j], rule_hats(S['R'], ph, Kw)[0])
    botf = np.zeros(nRc, bool)
    if fw is not None:                                                    # seam3d-h2: a folded bottom (a weight not 0 at zeta 0; its own rule below)
        Kc = fw[1][oc]; botf[oc] = (Kc[:, 0, 0] != 0) | (Kc[:, 2, 0] != 0) | (((Kc[:, 1, 0] != 0) | (Kc[:, 3, 0] != 0)) & (fw[0][oc] != 0).any(1))
    cols = 3 * (nM + G.ridx[G.vnR])[:, :, None] + ar3; rows = 4 * np.arange(nRc)[:, None] + np.arange(4)

    def add(rw, cl, F):
        R_.append(np.broadcast_to(rw[:, :, None, None], F.shape).ravel()); C_.append(np.broadcast_to(cl[:, None], F.shape).ravel()); V_.append(F.ravel())
    add(rows, cols, -np.einsum('ejk,ea->ejak', gphi, Na)); nface = 0

    def face(sel, N, d1, d2, wf, d, s):
        Xs = G.XR[G.vnR[sel]]; xq = np.einsum('qn,enk->eqk', N, Xs)
        nv = np.cross(np.einsum('qn,enk->eqk', d1, Xs), np.einsum('qn,enk->eqk', d2, Xs))
        sg = s * (-1.0 if d == 1 else 1.0) * G.osg[sel]; nv *= sg[:, None, None]
        ph = np.concatenate([np.broadcast_to(sv[sel][:, None, None], (len(sel), len(wf), 1)),
                             np.einsum('eij,eqj->eqi', D['W'][sel], xq - D['c'][sel][:, None]) * sv[sel][:, None, None]], 2)
        F = np.einsum('q,eqj,qa,eqk->ejak', wf, ph, N, nv)
        faces.setdefault((d, s), []).append((len(R_), sel)); add(rows[sel], cols[sel], F); return len(sel)
    for (d, s, wf, N, d1, d2) in face_tabs():
        sel = np.arange(nRc)
        if d == 2 and s > 0:
            sel = sel[~isout]
        elif d < 2:
            sel = sel[~isout]
        elif fw is not None:
            sel = sel[~botf]
        nface += face(sel, N, d1, d2, wf, d, s)
    for d in (0, 1):
        for s in (-1.0, 1.0):
            P, wf, o = _side_rule(d, s); Nt, Dt = hats(P, tri_of(P[:, 0], P[:, 1])); p6 = None
            for j, ph, Kw in grp:
                if ph is None:
                    nface += face(oc[j], Nt, Dt[:, :, o[0]], Dt[:, :, o[1]], wf, d, s)
                else:
                    if p6 is None:
                        P6, w6, _ = _side_rule(d, s, NSD_H2); p6 = fold_parts(P6, tri_of(P6[:, 0], P6[:, 1]))
                    N6, D6 = hats_w(P6, None, ph, Kw, p6); nface += face(oc[j], N6, D6[:, :, o[0]], D6[:, :, o[1]], w6, d, s)
    if fw is not None:                                                    # seam3d-h2: the folded faces at constant xi3
        for s in (-1.0, 1.0):
            Pz, wz = _zface_rule(s, NTD_H2); kz = tri_of(Pz[:, 0], Pz[:, 1]); pz = fold_parts(Pz, kz); Nh = None
            for j, ph, Kw in grp:
                c = oc[j]; c = c[botf[c]] if s < 0 else c[G.cl[c] < G.Kf - 1]
                if not len(c):
                    continue
                if ph is None:
                    Nh = hats(Pz, kz) if Nh is None else Nh; Nz, Dz = Nh
                else:
                    Nz, Dz = hats_w(Pz, kz, ph, Kw, pz)
                nface += face(c, Nz, Dz[:, :, 0], Dz[:, :, 1], wz, 2, s)
    for (t, e, X, w) in G.pieces:
        cR = np.full(len(w), G.tri_own[t][0]); ph = phi_at(D, cR, X)
        if getattr(M, 'kind', 'hex') == 'tet':                           # r2t: M's P2 hats on the piece
            NM = M.hats(e, X)[0]
        else:
            xiM = 2 * (X - M.lo[e]) / (M.hi[e] - M.lo[e]) - 1; NM = m.shape27(xiM)[0]
        F = np.einsum('p,pj,pa,k->jak', w, ph, NM, G.tri_n[t])[None]
        add(rows[G.tri_own[t][0]][None], (3 * M.vn[e][:, None] + ar3)[None], F)
    return R_, C_, V_, faces, nface


# ------------------------------------------------------------------ locate in the folded outer cell (the hold's targets)
def newton_fold(Xs, P, it=30, w=None):
    """reference coordinates of P (n, 3) in folded cells Xs (n, 27, 3): Newton (engine.locate.newton, unclipped, with its verdict)
    on each wedge's polynomial extension from the wedge's centroid; a point is taken on the first wedge whose converged xi has
    (xi1, xi2) in that wedge's triangle and |xi3| <= 1 + TIE. Returns xi, residual, ok (taken), nopen (wedges not converged),
    nit and floor of the taken wedge. ht85: lead84's clip at +-1.5 and nan_to_num are gone.
    seam3d-h2: w = (phi (n, 9), K (n, 4, 2)) the points' cells' fold weights (point_w): hats_w; None the standard outer cell's hats"""
    from . import locate as L
    n = len(P); best = np.zeros((n, 3)); res = np.full(n, np.inf); ok = np.zeros(n, bool); nopen = np.zeros(n, int)
    nit = np.full(n, it + 1); fl = np.full(n, np.nan)
    for k in range(8):
        todo = np.nonzero(~ok)[0]
        if not len(todo):
            break
        xi0 = np.zeros((len(todo), 3)); xi0[:, :2] = TV[k].mean(0)
        if w is None:
            fn = (lambda x_, k_=k: hats(x_, k_))
        else:
            fn = (lambda x_, k_=k, b_=w[0][todo], t_=w[1][todo]: hats_w(x_, k_, b_, t_))
        xi, r, cv, nk, dead, fk = L.newton(fn, Xs[todo], P[todo], xi0, it)
        l12 = (xi[:, :2] - TV[k][0]) @ _AI[k].T; lam = np.c_[1 - l12.sum(1), l12]
        good = cv & (lam.min(1) >= -L.TIE) & (np.abs(xi[:, 2]) <= 1 + L.TIE)
        best[todo[good]] = xi[good]; res[todo[good]] = r[good]; ok[todo[good]] = True; nit[todo[good]] = nk[good]; fl[todo[good]] = fk[good]
        nopen[todo[~cv]] += 1
    return best, res, ok, nopen, nit, fl


def rescue_fold(Xs, P, it=30, w=None):
    """a folded cell whose box holds P but which did not take it (a wedge did not converge, or each converged to a root of its
    extension outside its triangle): the Bernstein exclusion of the Q2 part with the
    zeta (T - Q) range added (exact; out), else Newton restarts from the surviving sub-boxes' centres on every wedge (engine.locate).
    Returns (state, xi, res, nit, floor) as locate.rescue: out also when a restart converged outside the cell.
    seam3d-h2: w = (phi (9,), K (4, 2)) the cell's fold weights: hats_w, and the exclusion's range is each lattice's c (T - Q)
    (c's range over the sub-box's zeta and Phi in [min, max] of phi: coef_range), both terms' ranges summed"""
    from . import locate as L
    from .hold import _fold_tq
    B = L.bern27(Xs[None])[0]; top = np.array([9 * i + 3 * j + 2 for i in range(3) for j in range(3)])
    lt, ht = _fold_tq(Xs[top].reshape(1, 3, 3, 3), B[top].reshape(1, 3, 3, 3)); lt, ht = lt[0], ht[0]
    if w is not None:
        lb, hb = _fold_tq(Xs[BOTN].reshape(1, 3, 3, 3), B[BOTN].reshape(1, 3, 3, 3)); lb, hb = lb[0], hb[0]

    def extra(dom):
        z = ((dom[4] + 1) / 2, (dom[5] + 1) / 2)
        if w is None:
            pr = [zz * v for zz in z for v in (lt, ht)]
            return np.min(pr, 0), np.max(pr, 0)
        clo, chi = coef_range(w[0], w[1], z[0], z[1]); lo_, hi_ = 0.0, 0.0
        for i_, (l_, h_) in ((0, (lb, hb)), (1, (lt, ht))):
            pr = [s_ * v for s_ in (clo[i_], chi[i_]) for v in (l_, h_)]; lo_ = lo_ + np.min(pr, 0); hi_ = hi_ + np.max(pr, 0)
        return lo_, hi_
    ex, cen = L.exclude(B.reshape(3, 3, 3, 3), P, extra)
    if ex:
        return L.OUT, None, np.nan, -1, np.nan
    seen = None
    for x0 in cen[:L.N_RESTART]:
        for kk in range(8):
            fn = (lambda x_, k_=kk: hats(x_, k_)) if w is None else (lambda x_, k_=kk: hats_w(x_, k_, w[0], w[1]))
            xi, r, cv, nk, dead, fk = L.newton(fn, Xs[None], P[None], x0[None], it)
            if not cv[0]:
                continue
            l12 = (xi[:, :2] - TV[kk][0]) @ _AI[kk].T; lam = np.c_[1 - l12.sum(1), l12]
            if lam.min() >= -L.TIE and abs(xi[0, 2]) <= 1 + L.TIE:
                return L.IN, xi[0], r[0], int(nk[0]), fk[0]
            if np.abs(xi[0]).max() > 1 + L.TIE:
                seen = seen or (r[0], int(nk[0]), fk[0])
    return (L.OUT, None) + seen if seen else (L.OPEN, None, np.nan, -1, np.nan)


def rlocate_fold(G, P, k=48):
    """hold.rlocate with the outer cells folded: inner cells by Newton on Q2 (unchanged); a point taken by an outer cell's Q2
    map, or by none, is located on the folded outer cells whose box holds it (the k nearest by centre first, then the rest).
    ht85: with the verdict (engine.locate): outer cells' Q2 verdicts do not count; a folded cell that did not take a point its
    box holds gets rescue_fold, and is open on it when that neither excludes it nor converges.
    seam3d-h2: the folded cells are G.folded (every one located on its own folded map: point_w, cell_hats' weights)"""
    from .hold import rlocate, rbox
    from . import locate as L
    from scipy.spatial import cKDTree
    isout = np.zeros(len(G.fc), bool); isout[folded_cells(G)] = True
    cell, xi, res, V = rlocate(G, P, k, noverdict=isout)
    redo = np.nonzero((cell < 0) | isout[np.maximum(cell, 0)])[0]
    took_q2 = np.zeros(len(P), bool); took_q2[redo] = cell[redo] >= 0           # an outer cell's Q2 took it (inner cells after it untried)
    cell[redo] = -1; res[redo] = np.inf; nopen = V['nopen'].copy()
    ocell = V['ocell'].copy(); ores = V['ores'].copy(); tried_f = np.zeros(len(P), int); nits = []; rat = []; resc = {L.IN: 0, L.OUT: 0, L.OPEN: 0, 'out_root': 0}
    if len(redo):
        oc = folded_cells(G); lo, hi = rbox(G); lo, hi = lo[oc], hi[oc]; Pr = P[redo]; fw = getattr(G, 'foldw', None)
        _, nb = cKDTree(G.XR[G.vnR[oc, 13]]).query(Pr, k=min(k, len(oc)))
        nb = np.asarray(nb).reshape(len(redo), -1); okb = ((Pr[:, None, :] >= lo[nb]) & (Pr[:, None, :] <= hi[nb])).all(2)

        def run(j, cc):
            x_, rs, okk, nop, nt, fl = newton_fold(G.XR[G.vnR[cc]], P[redo[j]], w=point_w(G, cc))
            for q_ in np.nonzero(~okk)[0]:                              # a box that holds it, not taken (a wedge not converged, or
                wq = None if (fw is None or is_std(fw[0][cc[q_]], fw[1][cc[q_]])) else (fw[0][cc[q_]], fw[1][cc[q_]])
                st, x1, r1, n1, f1 = rescue_fold(G.XR[G.vnR[cc[q_]]], P[redo[j[q_]]], w=wq); resc[st] += 1; resc['out_root'] += int(st == L.OUT and np.isfinite(r1))   # another root): exclusion, restarts
                if st != L.OPEN:
                    nop[q_] = 0
                if st == L.IN:
                    okk[q_] = True; x_[q_] = x1; rs[q_] = r1; nt[q_] = n1; fl[q_] = f1
            ix = redo[j[okk]]; cell[ix] = cc[okk]; xi[ix] = x_[okk]; res[ix] = rs[okk]; tried_f[redo[j]] += 1
            op = (~okk) & (nop > 0); nopen[redo[j[op]]] += 1
            first = op & (ocell[redo[j]] < 0); ocell[redo[j[first]]] = cc[first]; ores[redo[j[first]]] = np.nan
            nits.append(nt[okk]); rat.append(rs[okk] / np.maximum(fl[okk], np.finfo(float).tiny))
        for r in range(nb.shape[1]):
            todo = np.nonzero((cell[redo] < 0) & okb[:, r])[0]
            if len(todo):
                run(todo, oc[nb[todo, r]])
        left = np.nonzero(cell[redo] < 0)[0]
        if len(left):
            ib = L.in_box(lo, hi, Pr[left]); ib[np.arange(len(left))[:, None], nb[left]] = False
            ext = [np.nonzero(b_)[0] for b_ in ib]
            ext = [e[np.argsort(np.linalg.norm(G.XR[G.vnR[oc[e], 13]] - Pr[i], axis=1), kind='stable')] for e, i in zip(ext, left)]
            for r in range(max((len(e) for e in ext), default=0)):
                sel = np.array([j for j, e in enumerate(ext) if len(e) > r and cell[redo[left[j]]] < 0], int)
                if len(sel):
                    run(left[sel], oc[np.array([ext[j][r] for j in sel], int)])
    v = np.where(cell >= 0, L.IN, np.where((nopen > 0) | took_q2, L.OPEN, L.OUT))
    V2 = dict(V); V2.update(verdict=v, ocell=ocell, ores=ores, tried=V['tried'] + tried_f, counts={c: int((v == c).sum()) for c in (L.IN, L.OUT, L.OPEN)},
                            fold_pairs=int(tried_f.sum()), fold_rescued=resc, fold_nit_max=int(np.concatenate(nits).max()) if nits and len(np.concatenate(nits)) else None,
                            fold_res_floor_max=float(np.concatenate(rat).max()) if rat and len(np.concatenate(rat)) else None)
    return cell, xi, res, V2


def rhats(G, cells, xi):
    """R's hats at located points: folded on folded cells (seam3d-h2: G.folded, each on its own weights), Q2 elsewhere"""
    N = m.shape27(xi)[0]
    if len(cells):
        f = getattr(G, 'folded', None)
        o = (G.cl[cells] == G.Kf - 1) if f is None else f[cells]
        if o.any():
            w = point_w(G, cells[o])
            N[o] = (hats(xi[o], tri_of(xi[o, 0], xi[o, 1])) if w is None else hats_w(xi[o], tri_of(xi[o, 0], xi[o, 1]), w[0], w[1]))[0]
    return N


# ------------------------------------------------------------------ the column layout (the design's line 2: the end rule)
def wall_hit(c, D, M):
    """distance along unit directions D from c to the duct's walls (M's box), and which wall (axis, side).
    wt2 (wave 84, SYN90's T2, an arm): M.cavity, a radius Rc (a sphere about c) or (centre, Rc), makes the wall that sphere: the hit
    is the ray's exit from it, ax -1 (no box coordinate to set; the end node c + r bn lies on the sphere). Unset: the box, as built."""
    lo = np.array([M.xe[0], M.ye[0], M.ze[0]]); hi = np.array([M.xe[-1], M.ye[-1], M.ze[-1]])
    cav = getattr(M, 'cavity', None)
    if cav is not None:
        cc, Rc = (np.asarray(cav[0], float), float(cav[1])) if isinstance(cav, (tuple, list)) else (np.asarray(c, float), float(cav))
        w = np.asarray(c, float) - cc; bq = D @ w; r = -bq + np.sqrt(bq * bq - (w @ w - Rc * Rc))
        return r, -np.ones(len(D), int), np.zeros(len(D), int), lo, hi
    best = np.full(len(D), np.inf); ax = -np.ones(len(D), int); sd = np.zeros(len(D), int)
    with np.errstate(divide='ignore', invalid='ignore'):
        for d in range(3):
            for side, v in ((1, hi[d]), (0, lo[d])):
                r = (v - c[d]) / D[:, d]; okr = (r > 0) & np.isfinite(r)
                b = okr & (r < best); best[b] = r[b]; ax[b] = d; sd[b] = side
    return best, ax, sd, lo, hi


def fold_height_max(B, Kf, X):
    """the largest fold height over R's outer cells (cell_geom's |T - Q| on the top, 13 x 13 points) from node positions X; it
    reads the end nodes only, so it does not depend on the outer thickness (fold85)"""
    fc = np.nonzero(B.free_c)[0]; vn = B.vn[fc][B.cell_l[fc] == Kf - 1]
    u = np.linspace(-1, 1, 13); A_, B2 = np.meshgrid(u, u, indexing='ij'); Q = np.c_[A_.ravel(), B2.ravel(), np.ones(A_.size)]
    Nf = hats(Q, tri_of(Q[:, 0], Q[:, 1]))[0]; Nq = m.shape27(Q)[0]; Xc = X[vn]
    return float(np.linalg.norm(np.einsum('pa,eak->epk', Nf - Nq, Xc), axis=-1).max())


def rim_cell_size(X, vn):
    """fold90's hr_cell (int, lead87: moved into the engine byte for byte in its arithmetic): per outer cell (27-node rows vn), R's
    rim cell size, the mean of the top (end) face's four sides; it reads end nodes only"""
    top = X[vn].reshape(len(vn), 3, 3, 3, 3)[:, :, :, 2]
    return np.stack([np.linalg.norm(top[:, 2, 0] - top[:, 0, 0], axis=-1), np.linalg.norm(top[:, 2, 2] - top[:, 0, 2], axis=-1),
                     np.linalg.norm(top[:, 0, 2] - top[:, 0, 0], axis=-1), np.linalg.norm(top[:, 2, 2] - top[:, 2, 0], axis=-1)], 1).mean(1)


def outer_vn(B, Kf):
    """the 27-node rows of R's outer cells (free cells on layer Kf - 1), in Geo's order (G.vnR[outer_cells(G)])"""
    fc = np.nonzero(B.free_c)[0]
    return B.vn[fc][B.cell_l[fc] == Kf - 1]


# ------------------------------------------------------------------ seam3d (wave 84): the seam's arms H2 (team90 K2) and I (v0.9's)
SEAM_ARMS = ('H2', 'I', 'H2i')   # int7 (lead93, F0's brief W84_INT7 item 2, his decision 3 of 11 Dec): 'H2' = map H2q (seam3d 13:55:
#   interface f carries phi f (T_f - Q_f)), the default (engine.declared SEAM_DEFAULT); 'I' v0.9-v0.10's hard minimum with the whole fold
#   in the outer cell, a named arm (the control); 'H2i' the briefed per-interface map (phi (T_f - Q_f), lambda as K2's), a named arm.
#   Dropped at lead93: seam3d's 'Rs' (team90 K3's R*) and 'H2k' (struck: not conforming, a hat jumps 0.35 across a radial interface)
SEAM_KAPPA = 1.0                 # H2: K2-3's cone, min over wall points of max(t, 0) + |d| / kappa + max(-t, 0) / kappa (kappa 1: |t| + |d|)
SEAM_FLOOR = 1.5                 # H2: the outer cell holds the fold that leaves it 1.5 held-fold heights (the layout's floor)


def _walls(c, M):
    """the walls as primitives seen from c: ('plane', outward unit normal, distance) for M's box, or ('cavity', centre, radius)"""
    cav = getattr(M, 'cavity', None)
    if cav is not None:
        cc, Rc = (np.asarray(cav[0], float), float(cav[1])) if isinstance(cav, (tuple, list)) else (np.asarray(c, float), float(cav))
        return [('cavity', cc, Rc)]
    lo = np.array([M.xe[0], M.ye[0], M.ze[0]]); hi = np.array([M.xe[-1], M.ye[-1], M.ze[-1]]); out = []
    for d in range(3):
        e = np.zeros(3); e[d] = 1.0
        out.append(('plane', e, float(hi[d] - c[d]))); out.append(('plane', -e, float(c[d] - lo[d])))
    return out


def end_k2(c, bn, M):
    """K2-3 at kappa 1: per column, min over wall points p of |t_p| + |d_p| (t along the column from its skin point c + bn, d across)"""
    e = np.full(len(bn), np.inf)
    for kind, a_, b_ in _walls(c, M):
        if kind == 'plane':
            cs = bn @ a_; h = b_ - cs; sn = np.sqrt(np.maximum(1.0 - cs * cs, 0.0)); e = np.minimum(e, h / np.maximum(np.abs(cs), sn))
        else:
            dv = a_[None] - (c[None] + bn); tc = np.einsum('pk,pk->p', dv, bn); dc = np.linalg.norm(dv - tc[:, None] * bn, axis=1); R2 = b_ * b_
            q = np.sqrt(np.maximum(R2 - dc * dc, 0.0))
            e = np.minimum(e, np.minimum(np.minimum(tc + q, -tc + q), np.sqrt(np.maximum(R2 - tc * tc, 0.0)) - dc))
    return e


def seam_lambda(B, Kf, X, ecol, tau, fb_out=None):
    """H2's fold split: per outer cell rho = tau max(e_min - fh, 0) / (1.5 fh) (fh its top's largest |T - Q| on the 13 x 13 grid,
    e_min its nine columns' least length, tau the outer cell's fraction), lambda = min(1, rho); per column lambda = the least over the
    outer cells holding it (so a side face is built alike from both cells); phi = 1 - lambda, the share each interface of the column
    carries. seam3d-h2 (H2q, seam3d 13:55): fb_out given (the outer cell's bottom fraction), the outer cell holds 1 - fb_out^2 (1 -
    lambda) of its fold, so lambda = clip(1 - (1 - rho) / fb_out^2, 0, 1)"""
    vn = outer_vn(B, Kf); nK = B.gb.shape[1]
    u = np.linspace(-1, 1, 13); A_, B2 = np.meshgrid(u, u, indexing='ij'); Q = np.c_[A_.ravel(), B2.ravel(), np.ones(A_.size)]
    Nf = hats(Q, tri_of(Q[:, 0], Q[:, 1]))[0]; Nq = m.shape27(Q)[0]
    fh = np.linalg.norm(np.einsum('pa,eak->epk', Nf - Nq, X[vn]), axis=-1).max(1)
    cols = vn[:, [9 * i + 3 * j + 2 for i in range(3) for j in range(3)]] // nK        # the nine columns (line 3 i + j) of each cell
    emin = ecol[cols].min(1)
    with np.errstate(divide='ignore', invalid='ignore'):
        rho = tau * np.maximum(emin - fh, 0.0) / (SEAM_FLOOR * fh)
        lam = np.where(fh > 0, np.minimum(1.0, rho) if fb_out is None else np.clip(1.0 - (1.0 - rho) / (fb_out * fb_out), 0.0, 1.0), 1.0)
    lc = np.ones(len(ecol)); np.minimum.at(lc, cols.ravel(), np.repeat(lam, 9))
    return 1.0 - lc, lam, dict(lam_min=float(lam.min()), n_lam_active=int((lam < 1).sum()), n_phi_cols=int((lc < 1).sum()), tau=float(tau),
                               fb_out=None if fb_out is None else float(fb_out))


def column_layout(B, Kf, c, M, F=1.6, tout=None, tout_fh=None, tout_hR=None, seam='I'):
    """R's free nodes on the columns c + r bn: end radius r_e = min(F, wall hit); layers at the rung's fractions of (r_e - 1),
    the outer cell set to tout (absolute, at a free column; scaled with r_e at a wall-ended one) if given. Wall-ended end nodes
    get the wall's coordinate exactly. Returns X (all of B's nodes; band nodes as placed) and info.
    tout_fh (fold85): tout = tout_fh x the pose's largest fold height (F0's floor is 2).
    tout_hR (int, lead87; the declared rule, engine.declared REGISTRY 'outer_cell'): tout = tout_hR x hR, hR the median over R's
    outer cells of rim_cell_size (fold90's rule, measured by ct1 and lay). The end nodes do not depend on tout (f[nl] = 1 whenever
    tout is set), so hR is read on the layout at any valid tout: the same end nodes as fold90's build at tout_fh 2.0, bit for bit.
    seam (seam3d, wave 84; engine.fold.SEAM_ARMS): 'I' as above (v0.9's rule, the default); 'H2' (team90 K2) the end rule with K2's cone
    (end_k2), the outer cell as I, and the fold split (seam_lambda: info['phi'] per column, the share of the fold carried down the
    column). A column is wall-ended when its end node is on the wall (its length the wall hit, to rounding); a column shorter than
    F - 1 off the wall (H2's cone) ends in M's fluid. info['free'] (int7, lead93): per column, True when it ends on the free rim (r_e =
    F), the columns declared.check_cells judges R's skin lines on. The default seam here stays 'I' (this function's internal calls
    read hR and the fold height on I's layout, as seam3d built them); core.Geo's default is declared.SEAM_DEFAULT."""
    if seam not in SEAM_ARMS:
        raise ValueError('seam %r not in %r' % (seam, SEAM_ARMS))
    fhm = None; hR = None
    if sum(x is not None for x in (tout, tout_fh, tout_hR)) > 1:
        raise ValueError('give one of tout, tout_fh, tout_hR: %r, %r, %r' % (tout, tout_fh, tout_hR))
    if tout_fh is not None:
        fhm = fold_height_max(B, Kf, column_layout(B, Kf, c, M, F, None)[0]); tout = float(tout_fh) * fhm
    elif tout_hR is not None:
        hR = float(np.median(rim_cell_size(column_layout(B, Kf, c, M, F, 0.5 * (F - 1.0))[0], outer_vn(B, Kf)))); tout = float(tout_hR) * hR
    nl = 2 * Kf; gb = B.gb; bn = B.bn; ff = np.asarray(B.ff, float).copy()
    rw, ax, sd, lo, hi = wall_hit(c, bn, M)
    wall = rw < F; re = np.where(wall, rw, F); sinfo = None
    if seam != 'I':                                                       # seam3d: the arm's end rule
        e = np.minimum(np.minimum(rw - 1.0, end_k2(c, bn, M)), F - 1.0); sinfo = dict(rule='H2 (K2): min(F - 1, hit - 1, cone kappa 1)')
        re = np.where(e >= F - 1.0, F, 1.0 + e)
        wall = np.abs(re - rw) <= 1e-12 * np.maximum(rw, 1.0)
        re = np.where(wall, rw, re)
    f = ff.copy()
    if tout is not None:
        f2 = 1.0 - float(tout) / (F - 1.0)
        if not (0 < f2 < 1):
            raise ValueError('tout %r outside (0, F - 1)' % (tout,))
        f[:nl - 1] = ff[:nl - 1] * f2 / ff[nl - 2]; f[nl - 1] = 0.5 * (f2 + 1.0); f[nl] = 1.0
    X = B.X.copy()
    for l in range(nl + 1):
        X[gb[:, l]] = c[None] + (1.0 + f[l] * (re - 1.0))[:, None] * bn
    iw = np.nonzero(wall & (ax >= 0))[0]                                 # wt2: a cavity's end nodes are already on its sphere
    X[gb[iw, nl], ax[iw]] = np.where(sd[iw] == 1, hi[ax[iw]], lo[ax[iw]])
    info = dict(n_wall_end=int(wall.sum()), re=[float(re.min()), float(re.max())], f_outer=float(1 - f[nl - 2]), tout=tout, F=F,
                tout_fh=tout_fh, fh_max=fhm)
    if tout_hR is not None:                                                # int (lead87): the declared rule's record
        info.update(tout_hR=float(tout_hR), hR=hR)
    if seam != 'I':
        info['seam'] = dict(sinfo, arm=seam, n_short=int((re < F).sum()), n_wall_end=int(wall.sum()), n_off_wall=int(((re < F) & ~wall).sum()))
        if tout is not None:                                              # seam3d-h2: H2's map H2q splits with fb_out (the outer bottom)
            phi, lam_cell, lr = seam_lambda(B, Kf, X, re - 1.0, float(tout) / (F - 1.0), fb_out=float(f[nl - 2]) if seam == 'H2' else None)
            info['phi'] = phi; info['seam'].update(lr, map=dict(H2='H2q', H2i='H2i (briefed)')[seam])
            info['f'] = f.copy()                                          # seam3d-h2: the layers' common fractions (core.Geo's fb, ft)
    else:
        info['seam'] = dict(arm='I')
    return X, 0.0, dict(info, wall=wall, free=re >= F)


# ------------------------------------------------------------------ int4 (lead90): R's skin by g1rb's bowH construction
# skin_t and bow_ff are g1rb's (coord_work/flow_g1rb/an/g1rb.py, sha256 bbd4d520..., commit 335be61), copied; g1rb's GAP 0.6 is
# F - 1 (its F_COL 1.6), passed in. engine.declared REGISTRY 'skin'. The rule: t = max(the pi/2n line, H^2/8R, H/20), H the pose's
# longest skin arc (wl86's two lines, R = BODY_R = 1); Kf = min(Kf_rung, 2 + floor((gap - t - tout)/t)); middle cells t g^i, g
# solved to fill; the outer cell tout. A Kf other than the rung's rebuilds H80 with Kf declared (g1rb's build()).
def skin_t(n):
    H = np.pi / (2 * n); return max(H * H / 8.0, H / 20.0)


def bow_ff(Kf_d, t, tout, gap):
    """the radial fractions of (F - 1) at a free column: skin t, middle cells t g^i (i = 1..k), outer tout"""
    rest = gap - t - tout; Kf = min(int(Kf_d), 2 + int(np.floor(rest / t + 1e-12))); k = Kf - 2
    f = lambda g_: t * sum(g_ ** i for i in range(1, k + 1)) - rest   # noqa: E731
    lo, hi = 1.0, 10.0
    if f(lo) > 0:
        raise ValueError('middle cells thinner than the skin at Kf %d' % Kf)
    for _ in range(200):
        mid = 0.5 * (lo + hi); lo, hi = (lo, mid) if f(mid) > 0 else (mid, hi)
    g_ = 0.5 * (lo + hi); h = np.r_[t, t * g_ ** np.arange(1, k + 1), tout]; e = np.r_[0.0, np.cumsum(h)] / gap
    ff = np.empty(2 * Kf + 1); ff[0::2] = e; ff[1::2] = 0.5 * (e[:-1] + e[1:]); ff[-1] = 1.0
    return Kf, g_, ff, h


def skin_construct(a, B, M, cen, F=1.6, tout=None, tout_fh=None, tout_hR=None, scale=1.0):
    """int4 (lead90, F0's brief W84_INT4 item 2): R's skin by g1rb's bowH construction, per build. Reads the pose's longest skin arc
    H and hR on a first column layout (layer-0 and end nodes only, so neither depends on the fractions), sets t and the fractions
    (bow_ff), rebuilds H80 with Kf declared when Kf changes (B and a updated in place, so the caller's handles carry the build), and
    sets B.ff. The outer cell is what the caller's Geo asks (tout, tout_fh or tout_hR); its tout here only sizes the middle cells
    (column_layout recomputes it on the final B). scale (a plant only; 1 in every build): t x scale. Returns the construction's record."""
    from . import declared as _dc
    from .rt import JOB
    from types import SimpleNamespace
    B.place(cen); c = np.asarray(B.cen, float); Kf_d = int(B.Kf); gap = F - 1.0; n = int(JOB.get('n', 2))
    X0 = column_layout(B, Kf_d, c, M, F, 0.5 * gap)[0]
    fc = np.nonzero(B.free_c)[0]; hR = float(np.median(rim_cell_size(X0, outer_vn(B, Kf_d))))
    _, H, _ = _dc.skin_geometry(SimpleNamespace(c=c, XR=X0, vnR=B.vn[fc], cl=B.cell_l[fc])); Hm = float(H.max())
    if tout is not None:
        to = float(tout)
    elif tout_fh is not None:
        to = float(tout_fh) * fold_height_max(B, Kf_d, X0)
    else:
        to = float(_dc.OUTER_C if tout_hR is None else tout_hR) * hR
    tn = skin_t(n); t = max(tn, Hm * Hm / (8.0 * _dc.BODY_R), Hm / 20.0) * float(scale)
    Kf, g_, ff, h = bow_ff(Kf_d, t, to, gap)
    info = dict(rule='bowH (g1rb)', n=n, H_meas=Hm, t_nominal=tn, t=t, Kf_rung=Kf_d, Kf=int(Kf), growth=float(g_), cells=[float(x) for x in h],
                tout_sizing=to, hR=hR, rebuilt=bool(Kf != Kf_d), **({} if scale == 1.0 else dict(plant_scale=float(scale))))
    if Kf != Kf_d:                                                     # g1rb's build(): H80 again with Kf declared
        from .core import setup
        # the rebuild reads the keys that built a (a job may set JOB['hM'] after setup, as the registry's hR/hM plant does)
        keep = {k_: JOB.get(k_) for k_ in ('h80', 'hM', 'n')}; h80 = dict(keep['h80'] or {}); h80['Kf'] = int(Kf)
        h80['declares'] = sorted(set(h80.get('declares', [])) | {'Kf'}); JOB.update(h80=h80, hM=float(a['hM']), n=int(a['n']))
        try:
            a2, _, B2, _, M2 = setup(dict(xbs=list(a['xbs']), cy=a['cy'], cz=a['cz']))
        finally:
            for k_, v_ in keep.items():
                if v_ is None:
                    JOB.pop(k_, None)
                else:
                    JOB[k_] = v_
        if hasattr(M, 'xe') and not all(np.array_equal(getattr(M2, k), getattr(M, k)) for k in ('xe', 'ye', 'ze')):
            raise RuntimeError('skin_construct: the H80 rebuild at Kf %d moved M' % Kf)
        if int(B2.Kf) != Kf:
            raise RuntimeError('H80 built Kf %d, asked %d' % (B2.Kf, Kf))
        B.__dict__.clear(); B.__dict__.update(B2.__dict__); a.update(a2)
    B.ff = ff; B.place(cen)
    return info


# ------------------------------------------------------------------ L1's read-outs
def _p1_top(xi2):
    """P1 hats of the 3 x 3 top lattice on the eight triangles at points xi2 (p, 2): (p, 9), index 3 i + j"""
    k = tri_of(xi2[:, 0], xi2[:, 1]); P = np.zeros((len(xi2), 9))
    for kk in np.unique(k):
        sel = np.nonzero(k == kk)[0]; l12 = (xi2[sel] - TV[kk][0]) @ _AI[kk].T; lam = np.c_[1 - l12.sum(1), l12]
        for v, (i, j) in enumerate(TR[kk]):
            P[sel, 3 * i + j] = lam[:, v]
    return P


def cell_geom(G, cells=None, nsamp=6):
    """per outer cell: thickness (least end-to-inner-face distance on its nine columns), fold height on its own end nodes
    (largest |T - Q| on the top), and the fold's kind (inward, outward, mixed by (T - Q) . outward; seam, wall by wall ends)"""
    cells = outer_cells(G) if cells is None else cells
    X = G.XR[G.vnR[cells]].reshape(len(cells), 3, 3, 3, 3)
    th = np.linalg.norm(X[:, :, :, 2] - X[:, :, :, 0], axis=-1).min((1, 2))
    u = np.linspace(-1, 1, 2 * nsamp + 1); A_, B_ = np.meshgrid(u, u, indexing='ij'); Q = np.c_[A_.ravel(), B_.ravel(), np.ones(A_.size)]
    k = tri_of(Q[:, 0], Q[:, 1]); Nf = hats(Q, k)[0]; Nq = m.shape27(Q)[0]
    Xc = G.XR[G.vnR[cells]]; T = np.einsum('pa,eak->epk', Nf, Xc); Qs = np.einsum('pa,eak->epk', Nq, Xc)
    dv = T - Qs
    if getattr(G, 'foldw', None) is not None:                             # seam3d H2: the fold the cell holds (its top's less its bottom's share)
        Fb = np.einsum('pa,eak->epk', np.asarray(Nf - Nq)[:, [9 * i + 3 * j + 2 for i in range(3) for j in range(3)]], Xc[:, [9 * i + 3 * j for i in range(3) for j in range(3)]])
        Pn = _p1_top(Q[:, :2]); Ph = (Pn @ G.foldw[0][cells].T).T; Kc = G.foldw[1][cells]; dK = Kc[:, :, 1] - Kc[:, :, 0]   # seam3d-h2: the
        cb = dK[:, 0, None] + dK[:, 1, None] * Ph; ct = dK[:, 2, None] + dK[:, 3, None] * Ph                       # weights' rise over
        dv = dv * ct[:, :, None] + cb[:, :, None] * Fb                                                            # the cell (c(1) - c(0))
    fh = np.linalg.norm(dv, axis=-1).max(1)
    out = Qs - G.c; out /= np.linalg.norm(out, axis=-1, keepdims=True); sn = np.einsum('epk,epk->ep', dv, out)
    tol = 1e-12 * np.maximum(fh, 1e-300)[:, None]
    inward = (sn <= tol).all(1); outward = (sn >= -tol).all(1)
    kind = np.where(inward, 'inward', np.where(outward, 'outward', 'mixed')).astype(object)
    wl = getattr(G, 'colwall', None)
    if wl is not None:
        ends = G.B.cbase[G.fc[cells]] if hasattr(G.B, 'cbase') else None
        if ends is not None:
            ww = wl[ends]; kind = np.where(ww.all(1), 'wall', np.where(ww.any(1), 'seam', kind)).astype(object)
    return dict(th=th, fh=fh, kind=kind, fh_normal=np.abs(sn).max(1))


def l1_check(G, fold=True):
    """storage region against H: volume and first moments of H (exact, the rim triangles) against the body inside R's skin
    (Gauss 5 on the Q2 skin faces) plus R's cells (Gauss 5 on Q2; the fold's rule on outer cells if fold); det J at the outer
    cells' rule points; closure per hat on each folded outer cell. Returns a dict for a record.
    seam3d-h2: the folded cells are G.folded; with per-cell weights each on its own hats, its boundary integrals by _l1_bnd_h2"""
    c = G.c; oc = folded_cells(G) if fold else outer_cells(G); isf = np.zeros(len(G.fc), bool); isf[oc] = True
    ic = np.nonzero(~isf)[0] if fold else np.arange(len(G.fc))
    # H by the rim triangles (divergence theorem; x_i^2 n_i / 2 for the first moments, exact on the degree-8 triangle rule)
    VH = 0.0; MH = np.zeros(3)
    for t in range(len(G.tri)):
        X, w = g.poly_rule(G.tri[t]); n = G.tri_n[t]
        VH += float(w @ (X @ n)) / 3; MH += (w @ (X ** 2)) * n / 2
    # the skin: R's lay-0 faces, Gauss 5 x 5, normal out of the body
    gx, gw = npl.leggauss(5); a_, b_ = np.meshgrid(gx, gx, indexing='ij'); Pf = np.c_[a_.ravel(), b_.ravel(), -np.ones(25)]
    wf = np.outer(gw, gw).ravel(); Nf, dNf = m.shape27(Pf); sk = np.nonzero(G.cl == 0)[0]; Xs = G.XR[G.vnR[sk]]
    xq = np.einsum('qn,enk->eqk', Nf, Xs); nv = np.cross(np.einsum('qn,enk->eqk', dNf[:, :, 0], Xs), np.einsum('qn,enk->eqk', dNf[:, :, 1], Xs))
    nv *= np.sign(np.einsum('eqk,eqk->eq', nv, xq - c))[:, :, None]
    VS = float(np.einsum('q,eqk,eqk->', wf, xq, nv)) / 3; MS = np.einsum('q,eqk,eqk->k', wf, xq ** 2, nv) / 2
    # R's cells
    Rr = m.rule(5); Xc = G.XR[G.vnR[ic]]; Jd = np.einsum('qnd,enk->eqkd', Rr['D'], Xc); det = np.linalg.det(Jd) * G.osg[ic][:, None]
    xr = np.einsum('qn,enk->eqk', Rr['N'], Xc); Wr = Rr['W'][None] * det
    VR = float(Wr.sum()); MR = np.einsum('eq,eqk->k', Wr, xr)
    Vout = Wr[np.isin(ic, oc)].sum(1) if not fold else None
    detmin_inner = float((det / det.mean(1, keepdims=True)).min())
    r = dict(VH=VH, VS=VS)
    if fold:
        S = storage(G); VR += float(S['W'].sum()); MR = MR + np.einsum('ep,epk->k', S['W'], S['x']); Vout = S['W'].sum(1)
        dm = S['det'] / (Vout[:, None] / 8)
        r['detmin_rel_outer'] = float(dm.min()); r['n_outer_detle0'] = int((S['det'] <= 0).any(1).sum())
        dmin_cell = dm.min(1)
        # closure per hat: int grad N~ dV (rule) against the boundary integral (bottom Q2, sides folded in halves, top triangles)
        R = S['R']; Ji = np.linalg.inv(S['J']); vol = np.empty((len(oc), 27, 3))                      # (e, 27, 3)
        for j, ph, Kw in S['grp']:
            vol[j] = np.einsum('ep,pad,epdc->eac', R['w'][None] * S['det'][j], rule_hats(R, ph, Kw)[1], Ji[j])
    if fold and getattr(G, 'foldw', None) is not None:
        bnd, area, vcell, V_if = _l1_bnd_h2(G, oc)
    elif fold:
        Xo = G.XR[G.vnR[oc]]; bnd = np.zeros_like(vol); area = np.zeros(len(oc))
        Pb = Pf.copy(); Nb_, Db_ = hats(Pb, tri_of(Pb[:, 0], Pb[:, 1]))
        nb = -np.cross(np.einsum('qn,enk->eqk', Db_[:, :, 0], Xo), np.einsum('qn,enk->eqk', Db_[:, :, 1], Xo)) * G.osg[oc][:, None, None]
        bnd += np.einsum('q,qa,eqk->eak', wf, Nb_, nb); area += np.einsum('q,eq->e', wf, np.linalg.norm(nb, axis=-1))
        xb = np.einsum('qn,enk->eqk', Nb_, Xo); vb = np.einsum('q,eqk,eqk->e', wf, xb, nb) / 3      # bottom's x.n/3 (outward)
        vcell = vb.copy(); V_if = -float(vb.sum())                                                # volume inside the inner faces
        for d in (0, 1):
            for s in (-1.0, 1.0):
                P, ws, o = _side_rule(d, s); Nt, Dt = hats(P, tri_of(P[:, 0], P[:, 1]))
                nvs = np.cross(np.einsum('qn,enk->eqk', Dt[:, :, o[0]], Xo), np.einsum('qn,enk->eqk', Dt[:, :, o[1]], Xo))
                nvs *= (s * (-1.0 if d == 1 else 1.0) * G.osg[oc])[:, None, None]
                bnd += np.einsum('q,qa,eqk->eak', ws, Nt, nvs); area += np.einsum('q,eq->e', ws, np.linalg.norm(nvs, axis=-1))
                vcell += np.einsum('q,eqk,eqk->e', ws, np.einsum('qn,enk->eqk', Nt, Xo), nvs) / 3
        Xt = Xo.reshape(len(oc), 3, 3, 3, 3)
        for k in range(8):
            Pv = np.stack([Xt[:, i, j, 2] for (i, j) in TR[k]], 1)                         # (e, 3, 3)
            nt = np.cross(Pv[:, 1] - Pv[:, 0], Pv[:, 2] - Pv[:, 0]) / 2                  # area-weighted, orientation by the table
            nt *= np.sign(np.einsum('ek,ek->e', nt, Pv.mean(1) - c))[:, None]
            for v in range(3):
                bnd[:, TOP[k][v]] += nt / 3
            vcell += np.einsum('ek,ek->e', nt, Pv.mean(1)) / 3
            area += np.linalg.norm(nt, axis=1)
    if fold:
        clo = np.abs(vol - bnd).max((1, 2)) / area
        r.update(closure_per_hat_max=float(clo.max()), closure_per_hat_median=float(np.median(clo)),
                 cell_vol_closure_max=float((np.abs(Vout - vcell) / Vout).max()),
                 gap_outer_rel=float(abs(VH - V_if - Vout.sum()) / np.mean(Vout)), gap_inner_rel=float(abs(V_if - VS - (VR - Vout.sum())) / np.mean(Vout)))
        cg = cell_geom(G, oc); r['cells'] = dict(th=cg['th'], fh=cg['fh'], kind=cg['kind'], detmin=dmin_cell)
    gapV = VH - VS - VR; gapM = MH - MS - MR; vo = float(np.mean(Vout)); Lsc = float(np.linalg.norm(G.tri - c, axis=2).max())
    r.update(VR=VR, Vout_mean=vo, gap_vol_rel=float(abs(gapV) / vo), gap_mom_rel=float(np.abs(gapM).max() / (vo * Lsc)),
             detmin_rel_inner=detmin_inner)
    return r


def _l1_bnd_h2(G, oc):
    """seam3d-h2: l1_check's boundary integrals on the folded cells oc of a build with per-cell weights: per cell int N~ n over its
    faces (bnd (e, 27, 3); constant-xi3 faces on Duffy(NTF_H2) over the eight triangles, side faces in halves, an outer cell's top
    the flat triangles as before), the faces' area, x.n / 3 summed (vcell) and V_if = -sum x.n / 3 over the faces no other folded
    cell shares and not the rim (the volume inside the folded region's inner boundary, as the outer cells' bottoms before)"""
    c = G.c; fw = G.foldw; Xo = G.XR[G.vnR[oc]]; ne = len(oc)
    bnd = np.zeros((ne, 27, 3)); area = np.zeros(ne); vcell = np.zeros(ne); keys, v3s = [], []
    zr = {s: _zface_rule(s, NTF_H2) for s in (-1.0, 1.0)}; zk = {s: tri_of(zr[s][0][:, 0], zr[s][0][:, 1]) for s in zr}
    sr = {(d, s): _side_rule(d, s) for d in (0, 1) for s in (-1.0, 1.0)}
    cor = {(2, -1.0): [0, 6, 18, 24], (2, 1.0): [2, 8, 20, 26], (0, -1.0): [0, 2, 6, 8], (0, 1.0): [18, 20, 24, 26],
           (1, -1.0): [0, 2, 18, 20], (1, 1.0): [6, 8, 24, 26]}
    for i, e in enumerate(oc):
        X = Xo[i]; ph, Kw = fw[0][e], fw[1][e]; st = is_std(ph, Kw); outer = G.cl[e] == G.Kf - 1
        hf = (lambda P_, k_: hats(P_, k_)) if st else (lambda P_, k_, b_=ph, t_=Kw: hats_w(P_, k_, b_, t_))
        fl = []
        for s in (-1.0, 1.0):
            if s > 0 and outer:
                continue
            P, w = zr[s]; N, D = hf(P, zk[s]); fl.append(((2, s), N, np.cross(D[:, :, 0] @ X, D[:, :, 1] @ X) * (s * G.osg[e]), w))
        for (d, s), (P, w, o) in sr.items():
            N, D = hf(P, tri_of(P[:, 0], P[:, 1])); fl.append(((d, s), N, np.cross(D[:, :, o[0]] @ X, D[:, :, o[1]] @ X) * (s * (-1.0 if d == 1 else 1.0) * G.osg[e]), w))
        for (d, s), N, nv, w in fl:
            bnd[i] += np.einsum('q,qa,qk->ak', w, N, nv); area[i] += float(w @ np.linalg.norm(nv, axis=1))
            v3 = float(np.einsum('q,qk,qk->', w, N @ X, nv)) / 3; vcell[i] += v3
            keys.append(tuple(sorted(int(a) for a in G.vnR[e][cor[(d, s)]]))); v3s.append(v3)
        if outer:
            Xt = X.reshape(3, 3, 3, 3)
            for k in range(8):
                Pv = np.stack([Xt[i_, j_, 2] for (i_, j_) in TR[k]])
                nt = np.cross(Pv[1] - Pv[0], Pv[2] - Pv[0]) / 2; nt *= np.sign(nt @ (Pv.mean(0) - c))
                for v in range(3):
                    bnd[i, TOP[k][v]] += nt / 3
                vcell[i] += float(nt @ Pv.mean(0)) / 3; area[i] += float(np.linalg.norm(nt))
    from collections import Counter
    cnt = Counter(keys)
    V_if = -float(sum(v for kk, v in zip(keys, v3s) if cnt[kk] == 1))
    return bnd, area, vcell, V_if


def detj_sweep(G, touts, F=1.6):
    """det J at the fold's storage-rule points of every outer cell, for each outer thickness tout, the end nodes held fixed:
    per cell the thickness / its own fold height and the sign of the least det J (geometry only)"""
    from . import core as _core   # noqa: F401
    B = G.B; out = []
    for tout in touts:
        X, _, inf = column_layout(B, G.Kf, G.c, G.M, F, tout); XR0 = G.XR; G.XR = X
        try:
            S = storage(G); cg = cell_geom(G)
        finally:
            G.XR = XR0
        dmin = (S['det'] / (S['W'].sum(1)[:, None] / 8)).min(1)
        out.append(dict(tout=float(tout), ratio=cg['th'] / cg['fh'], th=cg['th'], fh=cg['fh'], kind=cg['kind'], detmin=dmin))
    return out


# ------------------------------------------------------------------ L2's end-node arms
def end_gather(G):
    """R's end nodes (lay 2 Kf of the free columns) and M's trace there: rows (nE, nM) of M's Q2 hats at each end node"""
    M = G.M; ie = np.nonzero(G.layR == G.nl)[0]; P = G.XR[G.rn[ie]]
    cell, xi = M.locate(P)
    if getattr(M, 'kind', 'hex') == 'tet':                               # r2t: M's P2 trace (xi: the barycentrics)
        from . import mtet as _mt
        N = _mt.p2(xi)[0]; xi = 2 * xi - 1                               # xi_max reads 1 at a vertex, as the hex's
    else:
        N = m.shape27(xi)[0]
    T = sp.csr_matrix((N.ravel(), (np.repeat(np.arange(len(ie)), N.shape[1]), M.vn[cell].ravel())), shape=(len(ie), M.nn))
    return ie, T, dict(xi_max=float(np.abs(xi).max()))


def end_hold(G, K, sig):
    """arm (ii): N on R's end nodes towards M's trace: sigma sum_e Kdiag_e |u_e - (T u_M)(x_e)|^2 (each dof's own diagonal)"""
    nM = G.M.nn; ie, T, inf = end_gather(G); T = T.tocoo(); nE = len(ie); R_, C_, V_ = [], [], []
    for k in range(3):
        R_.append(3 * np.arange(nE) + k); C_.append(3 * (nM + ie) + k); V_.append(np.ones(nE))
        R_.append(3 * T.row + k); C_.append(3 * T.col + k); V_.append(-T.data)
    C3 = sp.csr_matrix((np.concatenate(V_), (np.concatenate(R_), np.concatenate(C_))), shape=(3 * nE, 3 * G.nsc))
    dK = K.diagonal()[(3 * (nM + ie)[:, None] + np.arange(3)).ravel()]
    return (C3.T @ sp.diags(sig * dK) @ C3).tocsr(), dict(n_end=int(nE), **inf)


def end_slave(G):
    """arm (iii): z = T z_red, every end node's three components replaced by M's trace there (one fixed gather); the end nodes
    leave the unknowns. Returns T (3 nsc x 3 n_red) and the kept full-dof index"""
    nM = G.M.nn; ie, Tm, inf = end_gather(G); nd = 3 * G.nsc
    endd = np.zeros(nd, bool); endd[(3 * (nM + ie)[:, None] + np.arange(3)).ravel()] = True
    kept = np.nonzero(~endd)[0]; red = -np.ones(nd, int); red[kept] = np.arange(len(kept))
    R_, C_, V_ = [kept], [np.arange(len(kept))], [np.ones(len(kept))]
    Tc = Tm.tocoo()
    for k in range(3):
        R_.append(3 * (nM + ie[Tc.row]) + k); C_.append(red[3 * Tc.col + k]); V_.append(Tc.data)
    T = sp.csr_matrix((np.concatenate(V_), (np.concatenate(R_), np.concatenate(C_))), shape=(nd, len(kept)))
    return T, kept, dict(n_end=int(len(ie)), **inf)


# ------------------------------------------------------------------ arm S in the whole space (fold85): the suite's and the read-out's form
def slave_full(G):
    """arm (iii) as a map of the whole space: Z (3 nsc x 3 nsc), z = Z z', every end node's components replaced by M's Q2 trace
    there (end_gather's fixed gather) and the end nodes' own columns zero, so they become data (value 0) beside M's walls and R's
    skin; every other dof maps to itself. enddof marks the end nodes' dofs. A linear field is reproduced (Z z = z)."""
    T, kept, inf = end_slave(G); nd = 3 * G.nsc
    Sel = sp.csr_matrix((np.ones(len(kept)), (np.arange(len(kept)), kept)), shape=(len(kept), nd))
    enddof = np.ones(nd, bool); enddof[kept] = False
    return (T @ Sel).tocsr(), enddof, inf


def apply_slave(A, h, Q, Z, enddof):
    """K, Mass, the closure g, the hold's C3 and the constraint rows under arm S (copies; the whole space kept): K' = Z^T K Z,
    Mass' = Z^T Mass Z, B' = B Z, C3' = C3 Z, g'[:, k] = Z_k^T g[:, k] per component, the end dofs marked data"""
    A2 = dict(A); A2['K'] = (Z.T @ A['K'] @ Z).tocsr(); A2['Mass'] = (Z.T @ A['Mass'] @ Z).tocsr(); A2['dir'] = A['dir'] | enddof
    gz = np.zeros_like(A['g']); az = np.zeros_like(A['ga'])
    for k in range(3):
        Zk = Z[k::3][:, k::3]; gz[:, k] = Zk.T @ A['g'][:, k]; az[:, k] = abs(Zk).T @ A['ga'][:, k]
    A2['g'] = gz; A2['ga'] = az; A2['slave'] = True; A2['Z'] = Z            # lead85: Z kept for the ledger's books (z = Z z')
    h2 = dict(h); h2['C3'] = (h['C3'] @ Z).tocsr()
    Q2 = dict(Q); Q2['B'] = (Q['B'] @ Z).tocsr(); Q2['Ba'] = (Q['Ba'] @ Z).tocsr()
    return A2, h2, Q2


def end_rule(G, A, h, Q):
    """the declared end-node rule (int6, lead92; engine.declared REGISTRY 'end_nodes', F0 11 Dec): R's end nodes slaved to M's Q2
    trace (arm S: slave_full + apply_slave) on every build, unless the build names override 'end_nodes' (the free ends, a comparison
    arm). Returns A, h, Q (arm S's copies, or the inputs untouched), Z (None when free) and the record (G.registry['end_nodes'])"""
    from . import declared as _dc
    Z = None; inf = {}
    if getattr(G, 'override', {}).get('end_nodes') is None:
        Z, enddof, inf = slave_full(G); A, h, Q = apply_slave(A, h, Q, Z, enddof); inf = dict(inf, n_end_dofs=int(enddof.sum()))
    r = dict(_dc.check_ends(G, A), **inf)
    if hasattr(G, 'registry'):
        G.registry['end_nodes'] = r
    return A, h, Q, Z, r


# ------------------------------------------------------------------ the third rim rule (fold86): a consistent tie on the rim pieces
# Gamma is the rim: R's folded tops (the rim triangles) = the cut of M's cells. n = G.tri_n (from R into M); [v] = v_R - v_M.
# For a linear u, sigma is constant and the volumes leave int_Gamma sigma n . [v] in every row; both ties add -int sigma n . [v].
# 'lift' (fold85's b): the Gram tie's rim-triangle term as a lifting r_q(u) = -(1/V_q) int_{Gamma_q} [u] (x) n on each rim
#   quadrant column q (the outer cell's two wedges under one quadrant of its top), K_q = sum_{p in q} W_p (grad u + r):C:(grad v + r)
#   on the storage rule's own points (V_q = sum W_p): a sum of squares, SPD with no penalty.
# 'nitsche' (fold85's a): -int {sigma(u) n}.[v] - int {sigma(v) n}.[u] + int beta [u].[v], {.} weighted (kappa_R, kappa_M);
#   beta from the per-cell bound (rim_bound). Both add form-independent gradient blocks P[k][l] (core.kform applies the form);
#   Nitsche's penalty is a scalar matrix on the nodes (x I3).
RIM_TIES = ('none', 'lift', 'nitsche')


def rim_tab(G):
    """per rim piece (cached on G): R's outer cell eR (index into G.fc), its quadrant, R's 27 hats at zeta = 1 on table triangle
    t % 8 and their physical gradients, M's 27 hats and gradients, n, w; the traces' position checks (relative to the piece)"""
    if getattr(G, '_rimtab', None) is not None:
        return G._rimtab
    M = G.M; nM = M.nn; oc = outer_cells(G); tab = []; terr = 0.0; merr = 0.0; bad = 0
    for (t, e, X, w) in G.pieces:
        eR = int(G.tri_own[t][0]); k = int(t % 8)
        if oc[t // 8] != eR:
            raise RuntimeError('rim triangle %d: owner %d is not outer cell %d' % (t, eR, oc[t // 8]))
        P = G.tri[t]; E2 = np.c_[P[1] - P[0], P[2] - P[0]]
        lam = np.linalg.lstsq(E2, (X - P[0]).T, rcond=None)[0].T
        V = TV[k]; xi = np.c_[V[0] + lam[:, :1] * (V[1] - V[0]) + lam[:, 1:] * (V[2] - V[0]), np.ones(len(X))]
        bad += int((np.c_[1 - lam.sum(1), lam].min(1) < -1e-9).sum())
        Nt, Dt = cell_hats(G, eR, xi, k); Xs = G.XR[G.vnR[eR]]                 # seam3d-h2: an H2 outer cell's own (its d/dxi3)
        J = np.einsum('pad,ak->pkd', Dt, Xs); gR = np.einsum('pad,pdk->pak', Dt, np.linalg.inv(J))
        sc = np.abs(P - P.mean(0)).max()
        terr = max(terr, float(np.abs(Nt @ Xs - X).max() / sc))
        if getattr(M, 'kind', 'hex') == 'tet':                           # r2t: M's P2 hats and their gradients
            from . import mtet as _mt
            NM, dl_ = _mt.p2(M.bary(e, X)); gM = np.einsum('pak,ki->pai', dl_, M.gl[e])
        else:
            hb = M.hi[e] - M.lo[e]; xm = 2 * (X - M.lo[e]) / hb - 1; NM, DM = m.shape27(xm); gM = DM * (2 / hb)[None, None, :]
        merr = max(merr, float(np.abs(NM @ M.X[M.vn[e]] - X).max() / sc))
        tab.append(dict(t=int(t), e=int(e), eR=eR, q=k // 2, w=w, n=G.tri_n[t].copy(), nodes=np.r_[nM + G.ridx[G.vnR[eR]], M.vn[e]],
                        phi=np.c_[Nt, -NM], gR=gR, gM=gM, detJ_min=float(np.linalg.det(J).min() * G.osg[eR])))
    G._rimtab = tab
    G._riminfo = dict(n_pieces=len(tab), n_pts=int(sum(len(d['w']) for d in tab)), trace_R_err=terr, trace_M_err=merr,
                      pts_outside_triangle=bad, detJ_top_min=float(min(d['detJ_min'] for d in tab)))
    return tab


def rim_closure(G, plant=None):
    """the rim term's closure: g[a] = -int_Gamma [N_a] n (the same for both ties: for a linear u the added row term is
    sigma : g[a]); ga = int |[N_a]| |n_k|. plant: piece index whose weights are scaled by 1 + 1e-6 (K1's plant)"""
    tab = rim_tab(G); g = np.zeros((G.nsc, 3)); ga = np.zeros((G.nsc, 3))
    for ip, d in enumerate(tab):
        w = d['w'] * (1 + 1e-6) if (plant is not None and ip == plant) else d['w']
        s = w @ d['phi']; sa = w @ np.abs(d['phi'])
        np.add.at(g, d['nodes'], -np.outer(s, d['n'])); np.add.at(ga, d['nodes'], np.outer(sa, np.abs(d['n'])))
    return g, ga


def _gx(S):
    """the physical gradients of the folded hats on storage S's rule points (e, p, 27, 3), each group on its own hats (seam3d-h2)"""
    Ji = np.linalg.inv(S['J']); gx = np.empty(Ji.shape[:2] + (27, 3))
    for j, ph, Kw in S['grp']:
        gx[j] = np.einsum('pad,epdc->epac', rule_hats(S['R'], ph, Kw)[1], Ji[j])
    return gx


def _k4(P4, c):
    """a local element matrix [a, i, b, j] from gradient pairs P4[a, k, b, l] = sum W x_ak y_bl with c = (c_L, c_TG, c_DD)"""
    cL, cT, cD = c; tr = np.einsum('akbk->ab', P4)
    return cL * tr[:, None, :, None] * np.eye(3)[None, :, None, :] + cT * P4.transpose(0, 3, 2, 1) + cD * P4


def _flux(g, n, c):
    """sigma(phi_a e_c) n at points: F[p, i, a, c] = c_L d_ic (g_a . n) + c_TG n_c g_ai + c_DD n_i g_ac"""
    cL, cT, cD = c; gn = g @ n; I3 = np.eye(3)
    return (cL * np.einsum('pa,ic->piac', gn, I3) + cT * np.einsum('pai,c->piac', g, n) + cD * np.einsum('i,pac->piac', n, g))


def _gen_max(N, A, rtol=1e-10):
    """largest lambda of N x = lambda A x on range(A); the dropped null count and N's leak onto null(A) (relative)"""
    A = 0.5 * (A + A.T); lam, U = np.linalg.eigh(A); keep = lam > rtol * lam.max(); Ur = U[:, keep] / np.sqrt(lam[keep])
    B = Ur.T @ N @ Ur; nn = int((~keep).sum())
    leak = float(np.abs(N @ U[:, ~keep]).max() / np.abs(N).max()) if nn else 0.0
    return float(np.linalg.eigvalsh(0.5 * (B + B.T)).max()), nn, leak


def rim_bound(G, c, with_M=False):
    """the per-cell trace bound: C_T = max ||sigma(v) n||^2_{Gamma_T} / a_T(v, v) over the outer cell's own space (its pointwise K
    on the storage rule), Gamma_T its rim pieces; with_M also C_e for M's cut cells (their outside part's K, exact moments).
    Young: 2 |int {sigma(v) n}.[v]| <= 1/2 a(v, v) + int 2 sum_s kappa_s^2 C_{T_s} |[v]|^2, so beta_B = 2 sum_s kappa_s^2 C_{T_s}
    keeps the Nitsche form >= 1/2 a(v, v) (SPD, the data making a definite); at beta_B / 2 it is >= 0."""
    key = ('bound', tuple(round(float(x), 15) for x in c), with_M)
    cache = G.__dict__.setdefault('_rimcache', {})
    if key in cache:
        return cache[key]
    tab = rim_tab(G); oc = outer_cells(G); pos = -np.ones(len(G.fc), int); pos[oc] = np.arange(len(oc))
    NR = np.zeros((len(oc), 81, 81)); NMd = {}
    for d in tab:
        F = _flux(d['gR'], d['n'], c).reshape(len(d['w']), 3, 81)
        NR[pos[d['eR']]] += np.einsum('p,pix,piy->xy', d['w'], F, F)
        if with_M:
            F = _flux(d['gM'], d['n'], c).reshape(len(d['w']), 3, 81)
            NMd[d['e']] = NMd.get(d['e'], 0) + np.einsum('p,pix,piy->xy', d['w'], F, F)
    Rw = wedge_rule(); CR = np.zeros(len(oc)); nnR = np.zeros(len(oc), int); lkR = np.zeros(len(oc))
    for i0 in range(0, len(oc), 16):
        cc = oc[i0:i0 + 16]; S = storage(G, cc); gx = _gx(S)
        for j, e in enumerate(cc):
            gw = (gx[j] * S['W'][j][:, None, None]).reshape(-1, 81); P4 = (gw.T @ gx[j].reshape(-1, 81)).reshape(27, 3, 27, 3)
            CR[i0 + j], nnR[i0 + j], lkR[i0 + j] = _gen_max(NR[i0 + j], _k4(P4, c).reshape(81, 81))
    out = dict(CR=CR, nnull_R=[int(nnR.min()), int(nnR.max())], leak_R=float(lkR.max()))
    if with_M:
        from .core import mcell_tab
        CM = {}
        for e, N in NMd.items():
            I = mcell_tab(G, e)[0]; P4 = np.stack([np.stack([I[k][l] for l in range(3)], -1) for k in range(3)], -2)   # [a, b, k, l]
            CM[e] = _gen_max(N, _k4(P4.transpose(0, 2, 1, 3), c).reshape(81, 81))
        out['CM'] = {int(e): v[0] for e, v in CM.items()}; out['nnull_M'] = sorted(set(v[1] for v in CM.values()))
        out['leak_M'] = float(max(v[2] for v in CM.values()))
    cache[key] = out; return out


class _Acc:
    """sparse (nsc, nsc) sums of local (nodes, (n, n)) blocks: COO in batches, flushed to CSR (bounded memory)"""

    def __init__(self, nsc, cap=3_000_000):
        self.nsc, self.cap, self.tot, self.R, self.C, self.V, self.cnt = nsc, cap, None, [], [], [], 0

    def add(self, nodes, Loc):
        n = len(nodes); self.R.append(np.repeat(nodes, n)); self.C.append(np.tile(nodes, n)); self.V.append(np.ravel(Loc)); self.cnt += n * n
        if self.cnt > self.cap:
            self.flush()

    def flush(self):
        if self.V:
            A = sp.csr_matrix((np.concatenate(self.V), (np.concatenate(self.R), np.concatenate(self.C))), shape=(self.nsc, self.nsc))
            self.tot = A if self.tot is None else self.tot + A
        self.R, self.C, self.V, self.cnt = [], [], [], 0

    def get(self):
        self.flush(); return sp.csr_matrix((self.nsc, self.nsc)) if self.tot is None else self.tot.tocsr()


def rim_nitsche_blocks(G, kappa=(1.0, 0.0), flip=False):
    """the flux pair as gradient blocks: P_F[k][l] = -(Q[k][l] + Q[l][k]^T), Q[k][l]_ab = int [N_a] n_k {d_l N_b}
    (row a over R and M nodes, column b over the kappa-weighted flux side); core.kform(P_F, c) is the pair for any form.
    flip: the pair's sign reversed (the control that must fail the patch test)"""
    tab = rim_tab(G); kR, kM = kappa; Q = [[_Acc(G.nsc) for _ in range(3)] for _ in range(3)]
    for d in tab:
        gk = np.concatenate([kR * d['gR'], kM * d['gM']], 1)                        # (p, 54, 3)
        nn_ = d["phi"].shape[1]; T = ((d["phi"] * d["w"][:, None]).T @ gk.reshape(len(d["w"]), -1)).reshape(nn_, nn_, 3)   # [a, b, l] (r2t: 54 on hex)
        for k in range(3):
            for l in range(3):
                Q[k][l].add(d['nodes'], d['n'][k] * T[:, :, l])
    Qm = [[Q[k][l].get() for l in range(3)] for k in range(3)]; sg = 1.0 if flip else -1.0
    return [[(sg * (Qm[k][l] + Qm[l][k].T)).tocsr() for l in range(3)] for k in range(3)]


def rim_penalty(G, beta_piece):
    """int beta [N_a][N_b] on the rim pieces (scalar, nodes; x I3 in z), beta per piece"""
    tab = rim_tab(G); acc = _Acc(G.nsc)
    for i, d in enumerate(tab):
        acc.add(d['nodes'], beta_piece[i] * ((d['phi'] * d['w'][:, None]).T @ d['phi']))
    return acc.get()


def rim_beta(G, c, kappa=(1.0, 0.0), s=1.0):
    """beta per piece = s x 2 (kappa_R^2 C_R(eR) + kappa_M^2 C_M(e)) (rim_bound)"""
    tab = rim_tab(G); oc = outer_cells(G); pos = -np.ones(len(G.fc), int); pos[oc] = np.arange(len(oc))
    bd = rim_bound(G, c, with_M=kappa[1] != 0)
    b = np.array([2 * (kappa[0] ** 2 * bd['CR'][pos[d['eR']]] + (kappa[1] ** 2 * bd['CM'][d['e']] if kappa[1] else 0.0)) for d in tab])
    return s * b, bd


LIFT_SUB = 'piece'     # lead84: the lift's rule by default, liftsub (fold87's carry: per rim piece, area-share weights); 'quad' is L_S, an arm


def rim_lift_blocks(G, sub=None, flip=False):
    """the lifting as gradient blocks on each rim quadrant column q (V_q = sum_{p in q} W, the storage rule's own points; D_a =
    sum_{p in q} W grad N~_a over R's 27 nodes; E_s,a = -int_{Gamma_s} [N_a] n over R and M nodes for each piece s of q, E = sum_s E_s).
    sub 'quad' (fold86's rule): r_q(u) = E u / V_q, one constant per column: P_L = (D E^T + E D^T + E E^T) / V_q.
    sub 'piece' (fold87; one constant per M cell under each rim triangle, i.e. per rim piece): r_s(u) = E_s u / V_s on every point of
    the column with the area share alpha_s = A_s / A_q of its weight (A_s the piece's area, A_q = sum_s A_s, V_s = alpha_s V_q), so
    K = sum_s sum_p alpha_s W (grad u + r_s) : C : (grad v + r_s): a sum of squares with no parameter, consistent on linears for the
    same reason as 'quad' (sum_s V_s <grad u> : C : r_s(v) = -int_Gamma sigma n . [v]). Expanded: P_L = (D E^T + E D^T) / V_q +
    sum_s (A_q / A_s) E_s E_s^T / V_q = 'quad' + (1/V_q) (sum_s E_s E_s^T / alpha_s - E E^T), the bracket PSD (Cauchy-Schwarz): 'quad'
    plus a penalty on the pieces' mean jumps' departures from the column's, at the same strength (a jump constant over the column
    costs A j^2 / t either way, t the column's depth). It adds resolution, not strength.
    sub 'oct': the column's top half only (xi3 > 0; the Gram tie's top octant): V smaller, a stronger tie, no added resolution.
    flip: every E's sign reversed (r = +(1/V) int [u] (x) n): still a sum of squares, inconsistent; the control that must fail the
    patch test."""
    sub = LIFT_SUB if sub is None else sub
    if sub not in ('quad', 'piece', 'oct'):
        raise ValueError('lift sub %r: quad, piece or oct' % (sub,))
    tab = rim_tab(G); oc = outer_cells(G); Rw = wedge_rule(); M = G.M
    byq = {}
    for d in tab:
        byq.setdefault((d['eR'], d['q']), []).append(d)
    blk = [[_Acc(G.nsc) for _ in range(3)] for _ in range(3)]; nM = M.nn; vq = []; nsub = []; ngat = []; aratio = []
    sg = -1.0 if flip else 1.0
    for i0 in range(0, len(oc), 16):
        cc = oc[i0:i0 + 16]; S = storage(G, cc); gx = _gx(S)
        for j, eR in enumerate(cc):
            nR = nM + G.ridx[G.vnR[eR]]
            for q in range(4):
                sel = (Rw['k'] // 2) == q
                if sub == 'oct':
                    sel = sel & (Rw['xi'][:, 2] > 0)
                W = S['W'][j][sel]; V = float(W.sum()); Dq = np.einsum('p,pak->ak', W, gx[j][sel])
                ps = byq.get((int(eR), q), [])
                nodes = np.unique(np.concatenate([nR] + [d['nodes'] for d in ps])); ix = {int(a): i for i, a in enumerate(nodes)}
                x = np.zeros((len(nodes), 3)); E = np.zeros((len(nodes), 3)); Es = []
                x[[ix[int(a)] for a in nR]] = Dq
                for d in ps:
                    Ed = np.zeros((len(nodes), 3)); np.add.at(Ed, [ix[int(a)] for a in d['nodes']], -sg * np.outer(d['w'] @ d['phi'], d['n']))
                    E += Ed; Es.append((float(d['w'].sum()), Ed))
                vq.append(V); nsub.append(len(ps) if sub == 'piece' else 1); ngat.append(len(nodes))
                if V <= 0:
                    raise RuntimeError('lift %s: a column with V %r' % (sub, V))
                if sub == 'piece' and ps:
                    Aq = sum(a for a, _ in Es); aratio += [a / Aq for a, _ in Es]
                    Q = sum((Aq / a) * np.einsum('ik,jl->ijkl', Ed, Ed) for a, Ed in Es)
                else:
                    Q = np.einsum('ik,jl->ijkl', E, E)
                for k in range(3):
                    for l in range(3):
                        blk[k][l].add(nodes, (np.outer(x[:, k], E[:, l]) + np.outer(E[:, k], x[:, l]) + Q[:, :, k, l]) / V)
    P = [[blk[k][l].get() for l in range(3)] for k in range(3)]; ns = np.array(nsub)
    info = dict(Vq_min=float(min(vq)), Vq_max=float(max(vq)), n_q=len(vq), lift_sub=sub, lift_flip=bool(flip),
                sub_per_col=dict(min=int(ns.min()), med=float(np.median(ns)), max=int(ns.max())),
                gather_per_col=dict(min=int(min(ngat)), med=float(np.median(ngat)), max=int(max(ngat))))
    if aratio:
        info['piece_area_share'] = dict(min=float(min(aratio)), med=float(np.median(aratio)))
    return P, info


def rim_tie(G, c):
    """core.assemble's hook (Geo.rimtie 'lift' or 'nitsche', on kout 'point'): gradient blocks P, the penalty matrix (nodes; None
    for 'lift'), the closure g, ga, and a record. Geo.nit: s (beta = s beta_B), kappa, flip"""
    tie = getattr(G, 'rimtie', 'none'); tab = rim_tab(G); info = dict(G._riminfo, tie=tie)
    g, ga = rim_closure(G)
    if tie == 'lift':
        P, li = rim_lift_blocks(G, **dict(getattr(G, 'lift', {}))); info.update(li)      # fold87: Geo.lift = dict(sub=, flip=)
        return dict(P=P, KP=None, KPB=None, g=g, ga=ga, info=info)
    nit = dict(s=1.0, kappa=(1.0, 0.0), flip=False); nit.update(getattr(G, 'nit', {}))
    bp, bd = rim_beta(G, c, nit['kappa'], 1.0); KPB = rim_penalty(G, bp)
    P = rim_nitsche_blocks(G, nit['kappa'], nit['flip'])
    CR = bd['CR']; info.update(nit=nit, CR_min=float(CR.min()), CR_med=float(np.median(CR)), CR_max=float(CR.max()),
                               nnull_R=bd['nnull_R'], leak_R=bd['leak_R'], beta_B_min=float(bp.min()), beta_B_max=float(bp.max()))
    return dict(P=P, KP=(nit['s'] * KPB).tocsr(), KPB=KPB, g=g, ga=ga, info=info, beta_piece=bp, bound=bd)
