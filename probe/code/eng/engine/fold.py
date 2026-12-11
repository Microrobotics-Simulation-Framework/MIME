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


def storage(G, cells=None, nt=NT, nz=NZ):
    """the fold's storage rule on outer cells (indices into G.fc): x (e, p, 3), W = w det J osg (e, p), J, the rule"""
    cells = outer_cells(G) if cells is None else cells
    R = wedge_rule(nt, nz); X = G.XR[G.vnR[cells]]
    J = np.einsum('eac,pad->epcd', X, R['D']); det = np.linalg.det(J) * G.osg[cells][:, None]
    x = np.einsum('eac,pa->epc', X, R['N'])
    return dict(cells=cells, x=x, J=J, det=det, W=R['w'][None] * det, R=R)


def mass_outer(G, mco):
    """the outer cells' Mass on the fold's storage rule with folded hats: (vals, rows, cols) for core.assemble"""
    S = storage(G); R = S['R']; nM = G.M.nn
    Me = np.einsum('ep,pa,pb->eab', S['W'], R['N'], R['N']) * mco
    nodes = nM + G.ridx[G.vnR[S['cells']]]
    return (Me.ravel(), np.repeat(nodes, 27, axis=1).ravel(), np.tile(nodes, (1, 27)).ravel())


def k_outer(G, chunk=16, closure=False):
    """the folded outer cells' viscous blocks integrated pointwise on the fold's storage rule (the Gram cell's alternative,
    Geo.kout = 'point'): P[k][l] = int d_k N~_a d_l N~_b, as sparse (nsc, nsc) blocks to add to core.assemble's P.
    closure (fold85): also the cells' closure on the same rule, g[a, k] = int d_k N~_a and ga = int |d_k N~_a| (nsc, 3), which
    core.assemble takes in place of the Gram sub-cells' face sums when the outer cells are pointwise"""
    oc = outer_cells(G); nM = G.M.nn; R = wedge_rule(); out = [[None] * 3 for _ in range(3)]; acc = [[[] for _ in range(3)] for _ in range(3)]
    gk = np.zeros((G.nsc, 3)); ga = np.zeros((G.nsc, 3)); nodes = nM + G.ridx[G.vnR[oc]]
    for i0 in range(0, len(oc), chunk):
        cc = oc[i0:i0 + chunk]; S = storage(G, cc); Ji = np.linalg.inv(S['J'])
        dN = np.einsum('pad,epdc->epac', R['D'], Ji)                                      # (e, p, 27, 3)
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
def _ref_faces_fold():
    """core.ref_faces with folded geometry: the zeta = 1/2 sub-faces split on the table diagonal (Duffy(NTF) on each half);
    every face padded to one point count with zero weights. Returns P (48, NP, 3), w (48, NP), k (48, NP), cor, (s, d, side)"""
    gx, gw = npl.leggauss(3); faces = []
    for s in range(8):
        ss = ((s >> 2) & 1, (s >> 1) & 1, s & 1)
        for d in range(3):
            d1, d2 = (d + 1) % 3, (d + 2) % 3
            for side in (0, 1):
                v = -1 + ss[d] + side
                if d == 2 and v == 0:
                    P, w = [], []
                    for u in (0, 1):
                        kk = 2 * (2 * ss[0] + ss[1]) + u; P2, W2 = tri_pts(kk, NTF)
                        P.append(np.c_[P2, np.zeros(len(P2))]); w.append(W2)
                    P = np.vstack(P); w = np.concatenate(w)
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


def _rff():
    if not _RFF:
        faces, Pa, wa, ka, NP = _ref_faces_fold(); Nt, Dt = hats(Pa.reshape(-1, 3), ka.ravel())
        _RFF.update(faces=faces, P=Pa, w=wa, k=ka, NP=NP, N=Nt, D=Dt)
    return _RFF


def gram_fold(G, gcells, arm, plant=None):
    """core.gram on the folded outer cells: the same sub-cells, face matching, rim triangles reading m and outputs; only the
    sub-faces' geometry and hats are folded (and the zeta = 1/2 sub-faces split on the diagonal)"""
    M = G.M; nM = M.nn; Kf = G.Kf; ng = len(gcells); nsub = 8 * ng
    F_ = _rff(); NP = F_['NP']; faces = F_['faces']
    pos = -np.ones(len(G.fc), int); pos[gcells] = np.arange(ng)
    Xs = G.XR[G.vnR[gcells]]
    x = np.einsum('pn,enk->epk', F_['N'], Xs); J = np.einsum('pnd,enk->epkd', F_['D'], Xs)        # (ng, 48 NP, 3), (.., 3, 3)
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
    NR = F_['N'].reshape(48, NP, 27)[ow_f]
    nodes = G.vnR[gcells][ow_c]; col = nM + G.ridx[nodes]
    rows_, cols_, vals_ = [[], [], []], [[], [], []], [[], [], []]
    FR = np.einsum('fpk,fpa->fak', ow_w, NR)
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
    face (d < 2) has two blocks: the Q2 face on the inner cells, the folded halves on the outer ones), nface (fro, for the planter)"""
    from .dg import face_tabs, phi_at
    M = G.M; nM = M.nn; nRc = len(G.fc); nz = 3 * G.nsc; ar3 = np.arange(3); R_, C_, V_ = [], [], []
    oc = outer_cells(G); isout = np.zeros(nRc, bool); isout[oc] = True; faces = {}
    sv = 1.0 / np.sqrt(D['V']); gphi = np.zeros((nRc, 4, 3)); gphi[:, 1:, :] = D['W'] * sv[:, None, None]
    Na = np.einsum('eq,qa->ea', D['w0'], m.rule(5)['N'])
    S = storage(G); Na[oc] = np.einsum('ep,pa->ea', S['W'], S['R']['N'])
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
        nface += face(sel, N, d1, d2, wf, d, s)
    for d in (0, 1):
        for s in (-1.0, 1.0):
            P, wf, o = _side_rule(d, s); Nt, Dt = hats(P, tri_of(P[:, 0], P[:, 1]))
            nface += face(oc, Nt, Dt[:, :, o[0]], Dt[:, :, o[1]], wf, d, s)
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
def newton_fold(Xs, P, it=30):
    """reference coordinates of P (n, 3) in folded cells Xs (n, 27, 3): Newton (engine.locate.newton, unclipped, with its verdict)
    on each wedge's polynomial extension from the wedge's centroid; a point is taken on the first wedge whose converged xi has
    (xi1, xi2) in that wedge's triangle and |xi3| <= 1 + TIE. Returns xi, residual, ok (taken), nopen (wedges not converged),
    nit and floor of the taken wedge. ht85: lead84's clip at +-1.5 and nan_to_num are gone."""
    from . import locate as L
    n = len(P); best = np.zeros((n, 3)); res = np.full(n, np.inf); ok = np.zeros(n, bool); nopen = np.zeros(n, int)
    nit = np.full(n, it + 1); fl = np.full(n, np.nan)
    for k in range(8):
        todo = np.nonzero(~ok)[0]
        if not len(todo):
            break
        xi0 = np.zeros((len(todo), 3)); xi0[:, :2] = TV[k].mean(0)
        xi, r, cv, nk, dead, fk = L.newton(lambda x_, k_=k: hats(x_, k_), Xs[todo], P[todo], xi0, it)
        l12 = (xi[:, :2] - TV[k][0]) @ _AI[k].T; lam = np.c_[1 - l12.sum(1), l12]
        good = cv & (lam.min(1) >= -L.TIE) & (np.abs(xi[:, 2]) <= 1 + L.TIE)
        best[todo[good]] = xi[good]; res[todo[good]] = r[good]; ok[todo[good]] = True; nit[todo[good]] = nk[good]; fl[todo[good]] = fk[good]
        nopen[todo[~cv]] += 1
    return best, res, ok, nopen, nit, fl


def rescue_fold(Xs, P, it=30):
    """a folded cell whose box holds P but which did not take it (a wedge did not converge, or each converged to a root of its
    extension outside its triangle): the Bernstein exclusion of the Q2 part with the
    zeta (T - Q) range added (exact; out), else Newton restarts from the surviving sub-boxes' centres on every wedge (engine.locate).
    Returns (state, xi, res, nit, floor) as locate.rescue: out also when a restart converged outside the cell"""
    from . import locate as L
    from .hold import _fold_tq
    B = L.bern27(Xs[None])[0]; top = np.array([9 * i + 3 * j + 2 for i in range(3) for j in range(3)])
    lt, ht = _fold_tq(Xs[top].reshape(1, 3, 3, 3), B[top].reshape(1, 3, 3, 3)); lt, ht = lt[0], ht[0]

    def extra(dom):
        z = ((dom[4] + 1) / 2, (dom[5] + 1) / 2); pr = [zz * v for zz in z for v in (lt, ht)]
        return np.min(pr, 0), np.max(pr, 0)
    ex, cen = L.exclude(B.reshape(3, 3, 3, 3), P, extra)
    if ex:
        return L.OUT, None, np.nan, -1, np.nan
    seen = None
    for x0 in cen[:L.N_RESTART]:
        for kk in range(8):
            xi, r, cv, nk, dead, fk = L.newton(lambda x_, k_=kk: hats(x_, k_), Xs[None], P[None], x0[None], it)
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
    box holds gets rescue_fold, and is open on it when that neither excludes it nor converges"""
    from .hold import rlocate, rbox
    from . import locate as L
    from scipy.spatial import cKDTree
    isout = np.zeros(len(G.fc), bool); isout[outer_cells(G)] = True
    cell, xi, res, V = rlocate(G, P, k, noverdict=isout)
    redo = np.nonzero((cell < 0) | isout[np.maximum(cell, 0)])[0]
    took_q2 = np.zeros(len(P), bool); took_q2[redo] = cell[redo] >= 0           # an outer cell's Q2 took it (inner cells after it untried)
    cell[redo] = -1; res[redo] = np.inf; nopen = V['nopen'].copy()
    ocell = V['ocell'].copy(); ores = V['ores'].copy(); tried_f = np.zeros(len(P), int); nits = []; rat = []; resc = {L.IN: 0, L.OUT: 0, L.OPEN: 0, 'out_root': 0}
    if len(redo):
        oc = outer_cells(G); lo, hi = rbox(G); lo, hi = lo[oc], hi[oc]; Pr = P[redo]
        _, nb = cKDTree(G.XR[G.vnR[oc, 13]]).query(Pr, k=min(k, len(oc)))
        nb = np.asarray(nb).reshape(len(redo), -1); okb = ((Pr[:, None, :] >= lo[nb]) & (Pr[:, None, :] <= hi[nb])).all(2)

        def run(j, cc):
            x_, rs, okk, nop, nt, fl = newton_fold(G.XR[G.vnR[cc]], P[redo[j]])
            for q_ in np.nonzero(~okk)[0]:                              # a box that holds it, not taken (a wedge not converged, or
                st, x1, r1, n1, f1 = rescue_fold(G.XR[G.vnR[cc[q_]]], P[redo[j[q_]]]); resc[st] += 1; resc['out_root'] += int(st == L.OUT and np.isfinite(r1))   # another root): exclusion, restarts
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
    """R's hats at located points: folded on outer cells, Q2 elsewhere"""
    N = m.shape27(xi)[0]
    if len(cells):
        o = G.cl[cells] == G.Kf - 1
        if o.any():
            N[o] = hats(xi[o], tri_of(xi[o, 0], xi[o, 1]))[0]
    return N


# ------------------------------------------------------------------ the column layout (the design's line 2: the end rule)
def wall_hit(c, D, M):
    """distance along unit directions D from c to the duct's walls (M's box), and which wall (axis, side).
    wt2 (wave 84, SYN90's T2, an arm): M.cavity, a radius Rc (a sphere about c) or (centre, Rc), makes the wall that sphere: the hit
    is the ray's exit from it, ax -1 (no box coordinate to set; the end node c + r bn lies on the sphere). Unset: the box, as built.
    wt3 (wave 84, SYN90's T3, an arm): M.plane = (axis, side, coordinate) makes that one plane the only wall (the box's other faces are
    not walls); a wall-ended end node gets the plane's coordinate exactly, as on the box path."""
    lo = np.array([M.xe[0], M.ye[0], M.ze[0]]); hi = np.array([M.xe[-1], M.ye[-1], M.ze[-1]])
    pl = getattr(M, 'plane', None)
    if pl is not None:                                                     # wt3: one plane wall only
        d, side, v = int(pl[0]), int(pl[1]), float(pl[2])                 # axis, side (0: the wall below c, 1: above), coordinate
        lo, hi = lo.copy(), hi.copy(); (hi if side == 1 else lo)[d] = v
        with np.errstate(divide='ignore', invalid='ignore'):
            r = (v - c[d]) / D[:, d]
        okr = (r > 0) & np.isfinite(r)
        return np.where(okr, r, np.inf), np.where(okr, d, -1), np.full(len(D), side), lo, hi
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


def column_layout(B, Kf, c, M, F=1.6, tout=None, tout_fh=None, tout_hR=None):
    """R's free nodes on the columns c + r bn: end radius r_e = min(F, wall hit); layers at the rung's fractions of (r_e - 1),
    the outer cell set to tout (absolute, at a free column; scaled with r_e at a wall-ended one) if given. Wall-ended end nodes
    get the wall's coordinate exactly. Returns X (all of B's nodes; band nodes as placed) and info.
    tout_fh (fold85): tout = tout_fh x the pose's largest fold height (F0's floor is 2).
    tout_hR (int, lead87; the declared rule, engine.declared REGISTRY 'outer_cell'): tout = tout_hR x hR, hR the median over R's
    outer cells of rim_cell_size (fold90's rule, measured by ct1 and lay). The end nodes do not depend on tout (f[nl] = 1 whenever
    tout is set), so hR is read on the layout at any valid tout: the same end nodes as fold90's build at tout_fh 2.0, bit for bit."""
    fhm = None; hR = None
    if sum(x is not None for x in (tout, tout_fh, tout_hR)) > 1:
        raise ValueError('give one of tout, tout_fh, tout_hR: %r, %r, %r' % (tout, tout_fh, tout_hR))
    if tout_fh is not None:
        fhm = fold_height_max(B, Kf, column_layout(B, Kf, c, M, F, None)[0]); tout = float(tout_fh) * fhm
    elif tout_hR is not None:
        hR = float(np.median(rim_cell_size(column_layout(B, Kf, c, M, F, 0.5 * (F - 1.0))[0], outer_vn(B, Kf)))); tout = float(tout_hR) * hR
    nl = 2 * Kf; gb = B.gb; bn = B.bn; ff = np.asarray(B.ff, float).copy()
    rw, ax, sd, lo, hi = wall_hit(c, bn, M)
    wall = rw < F; re = np.where(wall, rw, F)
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
    return X, 0.0, dict(info, wall=wall)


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
def cell_geom(G, cells=None, nsamp=6):
    """per outer cell: thickness (least end-to-inner-face distance on its nine columns), fold height on its own end nodes
    (largest |T - Q| on the top), and the fold's kind (inward, outward, mixed by (T - Q) . outward; seam, wall by wall ends)"""
    cells = outer_cells(G) if cells is None else cells
    X = G.XR[G.vnR[cells]].reshape(len(cells), 3, 3, 3, 3)
    th = np.linalg.norm(X[:, :, :, 2] - X[:, :, :, 0], axis=-1).min((1, 2))
    u = np.linspace(-1, 1, 2 * nsamp + 1); A_, B_ = np.meshgrid(u, u, indexing='ij'); Q = np.c_[A_.ravel(), B_.ravel(), np.ones(A_.size)]
    k = tri_of(Q[:, 0], Q[:, 1]); Nf = hats(Q, k)[0]; Nq = m.shape27(Q)[0]
    Xc = G.XR[G.vnR[cells]]; T = np.einsum('pa,eak->epk', Nf, Xc); Qs = np.einsum('pa,eak->epk', Nq, Xc)
    dv = T - Qs; fh = np.linalg.norm(dv, axis=-1).max(1)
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
    cells' rule points; closure per hat on each folded outer cell. Returns a dict for a record"""
    c = G.c; oc = outer_cells(G); ic = np.nonzero(G.cl != G.Kf - 1)[0] if fold else np.arange(len(G.fc))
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
        R = S['R']; Ji = np.linalg.inv(S['J'])
        vol = np.einsum('ep,pad,epdc->eac', R['w'][None] * S['det'], R['D'], Ji)          # (e, 27, 3)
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
        clo = np.abs(vol - bnd).max((1, 2)) / area
        r.update(closure_per_hat_max=float(clo.max()), closure_per_hat_median=float(np.median(clo)),
                 cell_vol_closure_max=float((np.abs(Vout - vcell) / Vout).max()),
                 gap_outer_rel=float(abs(VH - V_if - Vout.sum()) / np.mean(Vout)), gap_inner_rel=float(abs(V_if - VS - (VR - Vout.sum())) / np.mean(Vout)))
        cg = cell_geom(G, oc); r['cells'] = dict(th=cg['th'], fh=cg['fh'], kind=cg['kind'], detmin=dmin_cell)
    gapV = VH - VS - VR; gapM = MH - MS - MR; vo = float(np.mean(Vout)); Lsc = float(np.linalg.norm(G.tri - c, axis=2).max())
    r.update(VR=VR, Vout_mean=vo, gap_vol_rel=float(abs(gapV) / vo), gap_mom_rel=float(np.abs(gapM).max() / (vo * Lsc)),
             detmin_rel_inner=detmin_inner)
    return r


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
        Nt, Dt = hats(xi, k); Xs = G.XR[G.vnR[eR]]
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
        cc = oc[i0:i0 + 16]; S = storage(G, cc); gx = np.einsum('pad,epdc->epac', Rw['D'], np.linalg.inv(S['J']))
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
        cc = oc[i0:i0 + 16]; S = storage(G, cc); gx = np.einsum('pad,epdc->epac', Rw['D'], np.linalg.inv(S['J']))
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
