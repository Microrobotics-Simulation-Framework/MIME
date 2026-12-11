"""mtet (r2t, wave 84, round 2 T1): M as straight P2 tetrahedra inside the join, an arm (`Geo` reads `M.kind`).

The duct's hexes are split into 6 Kuhn tetrahedra on the duct's own Q2 nodes: the vertices are the hex corners and every P2 edge
node is a hex lattice node (a hex edge's mid, a face diagonal's mid = the face centre, the body diagonal's mid = the cell centre),
so M's node set, numbering, walls and z layout are the hex duct's. Pressure: Taylor-Hood P1 on the vertices (the hex Q1 nodes);
no P0 rows. Neighbouring hexes cut shared faces alike by per-axis signs (`signs`): 'lowest' (the lowest-vertex rule: all +, the
split by number) or 'geometric' (m84's GAP 4 splitter: the body diagonal through the hex vertex nearer the block's middle).

Copied from m84 (`coord_work/flow_mtet/src`, read-only; do not rewrite what passes): `tet_rule`, `tri_rule`, `p2` (fem.py), the
Kuhn split, `signs_geometric`, `rule_count`, `quality`, `QUALITY_BOUND` (mesh.py), the cell tables' forms (fem.cell_tables), in
numpy float64. New here: the cut cells' tables (the same forms on the outside part's clipped sub-tetrahedra, m84's degree-5 rule
on each, exact for the degree-4 products), the rim pieces against tetrahedra, K0's surface route on tetrahedra, the build checks.

Ties (DG1): every tet face plane is computed once from its sorted global vertex ids (a canonical plane); a cell's side is an exact
sign flip of it, so a rim vertex's sign against a shared face is one number for both cells. A rim polygon lying in a face plane
(every sign exactly 0) goes to the one cell on the canonical normal's negative side ('plane', the build); 'none' (the control)
keeps it in both, as the plain clip does."""
import itertools
import numpy as np
from scipy.special import roots_jacobi, roots_legendre
from . import geo as g

EDGES = np.array([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])
FACES = np.array([(1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2)])     # face k is opposite vertex k
TIEBREAK = ['plane']                                               # 'plane' (the build) | 'none' (DG1's control)


class MeshRuleError(RuntimeError):
    pass


class MeshQualityError(RuntimeError):
    pass


# ---------------------------------------------------------------- m84's rules and basis (fem.py), numpy
def tet_rule(n=3):
    """n^3 points, exact to degree 2n-1; barycentric (ng,4), weights summing to 1 (times the volume)"""
    xu, wu = roots_jacobi(n, 2, 0)
    xv, wv = roots_jacobi(n, 1, 0)
    xw, ww = roots_legendre(n)
    u, v, w = (xu + 1) / 2, (xv + 1) / 2, (xw + 1) / 2
    P, W = [], []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                l1 = u[i]
                l2 = v[j] * (1 - u[i])
                l3 = w[k] * (1 - u[i]) * (1 - v[j])
                P.append([1 - l1 - l2 - l3, l1, l2, l3])
                W.append(wu[i] / 8 * wv[j] / 4 * ww[k] / 2)
    W = np.array(W)
    return np.array(P), W / W.sum()


def tri_rule(n=3):
    xu, wu = roots_jacobi(n, 1, 0)
    xw, ww = roots_legendre(n)
    u, w = (xu + 1) / 2, (xw + 1) / 2
    P, W = [], []
    for i in range(n):
        for k in range(n):
            P.append([1 - u[i] - w[k] * (1 - u[i]), u[i], w[k] * (1 - u[i])])
            W.append(wu[i] / 4 * ww[k] / 2)
    W = np.array(W)
    return np.array(P), W / W.sum()


def p2(lam):
    """P2 basis (..., 10) and d/dlambda (..., 10, 4) at barycentric lam (..., 4)"""
    lam = np.asarray(lam)
    sh = lam.shape[:-1]
    phi = np.zeros(sh + (10,))
    d = np.zeros(sh + (10, 4))
    for i in range(4):
        phi[..., i] = lam[..., i] * (2 * lam[..., i] - 1)
        d[..., i, i] = 4 * lam[..., i] - 1
    for e, (i, j) in enumerate(EDGES):
        phi[..., 4 + e] = 4 * lam[..., i] * lam[..., j]
        d[..., 4 + e, i] = 4 * lam[..., j]
        d[..., 4 + e, j] = 4 * lam[..., i]
    return phi, d


QP, QW = tet_rule(3)                                   # m84's storage rule: 27 points, degree 5, positive weights
FP, FW = tri_rule(3)


def _face_tab():
    """m84's Ffac: Ff[f, j, a] = int over face f of lambda_j phi_a, as fractions of the face's area (P1 rows only)"""
    Ff = np.zeros((4, 4, 10))
    for f in range(4):
        lam = np.zeros((len(FP), 4)); lam[:, FACES[f]] = FP; ph, _ = p2(lam)
        Ff[f] = np.einsum('q,qk,qa->ka', FW, lam, ph)
    return Ff


FFAC = _face_tab()


def grad_lambda(Xc):
    """(n,4,3) vertices -> gradients of the barycentrics (n,4,3) and signed det, by explicit cofactors of cell-local edges"""
    D = Xc[:, 1:] - Xc[:, :1]; a, b, c = D[:, 0], D[:, 1], D[:, 2]
    bc, ca, ab = np.cross(b, c), np.cross(c, a), np.cross(a, b); det = np.einsum('ij,ij->i', a, bc)
    g123 = np.stack([bc, ca, ab], 1) / det[:, None, None]
    return np.concatenate([-g123.sum(1, keepdims=True), g123], 1), det


# ---------------------------------------------------------------- the split (m84's mesh.py, on the duct's lattice)
def signs(split, n):
    if split == 'lowest':
        return [np.ones(k, int) for k in n]
    if split == 'geometric':
        return [np.where(np.arange(k) < k / 2, 1, -1) for k in n]
    raise ValueError('split %r: lowest | geometric' % (split,))


class TetDuct:
    """M as P2 tetrahedra on a geo.Duct's nodes. flip = (i, j, k, axis): that one hex's sign on that axis reversed (T1's
    non-conforming control). Attributes the join reads: X, nn, wall, xe, ye, ze, ne, vn (ne,10), qn, pn (ne,4), npv, np0 (0),
    lo, hi (each tet's bounding box: candidate searches only), vol, gl (ne,4,3), Xc (ne,4,3)."""
    kind = 'tet'

    def __init__(self, D, split='geometric', flip=None):
        self.D = D; self.split = split; self.flip = flip
        for k in ('X', 'nn', 'wall', 'xe', 'ye', 'ze', 'dims', 'nc', 'cidx'):
            setattr(self, k, getattr(D, k))
        nx, ny, nz = D.nc; sg = signs(split, D.nc)
        vn, hexof = [], []
        for h in range(D.ne):
            i, j, k = h // (ny * nz), (h // nz) % ny, h % nz
            s = [int(sg[0][i]), int(sg[1][j]), int(sg[2][k])]
            if flip is not None and (i, j, k) == tuple(flip[:3]):
                s[flip[3]] = -s[flip[3]]
            c0 = [0 if s[d] > 0 else 2 for d in range(3)]
            for p in itertools.permutations(range(3)):
                c = list(c0); V = [tuple(c)]
                for d in p:
                    c[d] += 2 * s[d]; V.append(tuple(c))
                V = np.array(V)
                Xv = D.X[D.vn[h][9 * V[:, 0] + 3 * V[:, 1] + V[:, 2]]]
                if np.linalg.det(Xv[1:] - Xv[0]) < 0:
                    V[[1, 2]] = V[[2, 1]]
                L = np.r_[V, (V[EDGES[:, 0]] + V[EDGES[:, 1]]) // 2]
                vn.append(D.vn[h][9 * L[:, 0] + 3 * L[:, 1] + L[:, 2]]); hexof.append(h)
        self.vn = np.array(vn); self.hexof = np.array(hexof); self.ne = len(self.vn)
        self.hex_tets = np.arange(self.ne).reshape(D.ne, 6)
        self.Xc = self.X[self.vn[:, :4]]; self.gl, det = grad_lambda(self.Xc); self.vol = np.abs(det) / 6
        if (det <= 0).any():
            raise MeshQualityError('a tetrahedron with det <= 0')
        self.lo = self.Xc.min(1); self.hi = self.Xc.max(1)
        self.qn, inv = np.unique(self.vn[:, :4], return_inverse=True); self.pn = inv.reshape(-1, 4); self.npv = len(self.qn); self.np0 = 0
        # canonical face planes: n_c, h_c from the sorted global vertex ids; side sigma: the cell's outward normal is sigma n_c
        self.fn = np.zeros((self.ne, 4, 3)); self.fh = np.zeros((self.ne, 4)); self.fsig = np.zeros((self.ne, 4))
        for f in range(4):
            ids = np.sort(self.vn[:, FACES[f]], 1); A, B, C = self.X[ids[:, 0]], self.X[ids[:, 1]], self.X[ids[:, 2]]
            nc_ = np.cross(B - A, C - A); hc = np.einsum('ij,ij->i', nc_, A)
            sgo = np.sign(np.einsum('ij,ij->i', nc_, self.Xc[:, f]) - hc)          # the opposite vertex's side
            self.fn[:, f] = nc_; self.fh[:, f] = hc; self.fsig[:, f] = -sgo
        bd = [(self.xe[0], self.xe[-1]), (self.ye[0], self.ye[-1]), (self.ze[0], self.ze[-1])]
        self.wallface = np.zeros((self.ne, 4), bool)
        for f in range(4):
            Xf = self.Xc[:, FACES[f]]
            for d in range(3):
                for v in bd[d]:
                    self.wallface[:, f] |= np.all(Xf[:, :, d] == v, 1)
        self._tabs = None

    def bary(self, e, X):
        """barycentric coordinates of points X in cells e (scalar or per point)"""
        e = np.broadcast_to(np.asarray(e), (len(X),)); gl = self.gl[e]
        l3 = np.einsum('pk,pjk->pj', X - self.Xc[e, 0], gl[:, 1:]); return np.c_[1.0 - l3.sum(1), l3]

    def hats(self, e, X):
        """P2 velocity hats (p,10) of cell e at X, and the P1 pressure hats (p,4)"""
        lam = self.bary(e, X); return p2(lam)[0], lam

    def locate(self, P):
        """the tet holding each point (the hex's six, the largest least barycentric) and its barycentrics"""
        h, _ = self.D.locate(P); cand = self.hex_tets[h]; best = np.full(len(P), -np.inf); cell = cand[:, 0].copy()
        lam = np.zeros((len(P), 4))
        for k in range(6):
            lk = self.bary(cand[:, k], P); mn = lk.min(1); ok = mn > best
            best[ok] = mn[ok]; cell[ok] = cand[ok, k]; lam[ok] = lk[ok]
        return cell, lam

    def whole_tabs(self):
        """every cell's tables, whole (m84's forms on m84's rule): computed once"""
        if self._tabs is None:
            lam = np.broadcast_to(QP, (self.ne,) + QP.shape); w = QW[None] * self.vol[:, None]
            self._tabs = tabs_from(self, np.arange(self.ne), lam, w)
        return self._tabs


def tabs_from(M, cells, lam, w):
    """tables of cells (n,) from barycentric points lam (n,p,4) and weights w (n,p): I[k][l] (n,10,10) = int d_k phi_a d_l phi_b;
    Mm (n,10,10); g (n,10,3) = int d_k phi_a; BQ (n,4,10,3) = int lambda_j d_k phi_a; GQ (n,4,10,3) = int d_k lambda_j phi_a;
    Gqq (n,4,4); Gq1 (n,4); V (n,); ag (n,10,3) = int |d_k phi_a| (a hat's own gradient scale)"""
    gl = M.gl[cells]; phi, dl = p2(lam); dphi = np.einsum('npak,nki->npai', dl, gl)
    I = [[np.einsum('np,npa,npb->nab', w, dphi[..., k], dphi[..., l]) for l in range(3)] for k in range(3)]
    Mm = np.einsum('np,npa,npb->nab', w, phi, phi); gg = np.einsum('np,npak->nak', w, dphi)
    BQ = np.einsum('np,npj,npak->njak', w, lam, dphi); Iphi = np.einsum('np,npa->na', w, phi)
    GQ = np.einsum('njk,na->njak', gl, Iphi); Gqq = np.einsum('np,npi,npj->nij', w, lam, lam); Gq1 = np.einsum('np,npj->nj', w, lam)
    ag = np.einsum('np,npak->nak', w, np.abs(dphi))
    return dict(I=I, Mm=Mm, g=gg, BQ=BQ, GQ=GQ, Gqq=Gqq, Gq1=Gq1, V=w.sum(1), ag=ag)


def tab_cell(M, G, e, whole=False):
    """one cell's tables as a dict of single-cell arrays: whole (status 0, or whole=True) or the cut cell's outside part"""
    if whole or G is None or G.status[e] == 0:
        T = M.whole_tabs(); return {k: ([[T['I'][a][b][e] for b in range(3)] for a in range(3)] if k == 'I' else T[k][e]) for k in T}
    return G.mu[e]


def tabs_subtets(M, e, tets):
    """the outside part's tables from its clipped sub-tetrahedra (m84's rule on each; barycentrics of cell e at the points)"""
    if not tets:
        return None
    T = np.array(tets); det = np.abs(np.linalg.det(T[:, 1:] - T[:, :1])) / 6
    X = np.einsum('qv,tvk->tqk', QP, T).reshape(-1, 3); w = (det[:, None] * QW[None]).ravel()
    lam = M.bary(e, X)
    out = tabs_from(M, np.array([e]), lam[None], w[None])
    return {k: ([[out['I'][a][b][0] for b in range(3)] for a in range(3)] if k == 'I' else out[k][0]) for k in out}


# ---------------------------------------------------------------- Geo's M part on tetrahedra
def side(P, n, h):
    """points' signed values against a plane by one elementwise expression of their bits, in a fixed order (no BLAS reduction,
    whose rounding may depend on a row's place): one number per (plane, point), the same in every cell that holds the point
    (DG1: one sign per (rim plane, M vertex), shared; and per (M face, rim vertex) in clip_face)"""
    return (P[..., 0] * n[0] + P[..., 1] * n[1]) + P[..., 2] * n[2] - h


def out_tets(G, e):
    """the outside part of cell e: the cell clipped by each candidate rim triangle's outer frustum (positive tets)"""
    sub = []
    for t in G.tri_cand(e):
        tets = [G.M.Xc[e].copy()]
        for (n, hh) in G.planes[t]:
            tets = g.clip_tets(tets, n, hh, side=side)
            if not tets:
                break
        sub += tets
    return sub


def geo_m(G, mcells=None):
    """Geo's M block on tetrahedra (EXACT: no drop): status 0 whole outside, 1 cut, 2 inside; G.mu[e] the cut cell's tables;
    G.vout[e] its outside volume; G.pieces the rim pieces against the cut cells"""
    from .rt import EXACT
    if not EXACT[0]:
        raise ValueError('mtet: the tetrahedral M is built EXACT only (no drop)')
    M = G.M; c = G.c
    dmax = np.linalg.norm(M.Xc - c, axis=2).max(1); near = np.clip(c, M.lo, M.hi); dmin = np.linalg.norm(near - c, axis=1)
    G.status = np.zeros(M.ne, int); G.status[dmax <= G.rin] = 2
    cand = np.nonzero((dmin < G.rout) & (dmax > G.rin))[0]
    if mcells is not None:
        cand = np.intersect1d(cand, mcells)
    G.mu = {}; G.vout = {}; G.ntet = 0; G.msub = {}
    for e in cand:
        sub = out_tets(G, e); G.ntet += len(sub)
        V = float(sum(abs(np.linalg.det(T[1:] - T[0])) / 6 for T in sub)) if sub else 0.0
        if V == 0.0:
            G.status[e] = 2
        else:
            G.status[e] = 1; G.mu[e] = tabs_subtets(M, e, sub); G.vout[e] = float(G.mu[e]['V']); G.msub[e] = len(sub)
    if mcells is not None:
        rest = np.setdiff1d(np.arange(M.ne), mcells); G.status[rest] = -1
    cut = np.nonzero(G.status == 1)[0]
    G.pieces = rim_pieces(G, cut if mcells is None else np.intersect1d(cut, mcells))


def clip_face(P, M, e, f, tie=None):
    """keep the part of polygon P on cell e's inner side of its face f (the canonical plane, signed per cell); a polygon lying in
    the plane (every sign 0) goes to the cell whose outward normal is minus the canonical one ('plane'), or to both ('none')"""
    if len(P) == 0:
        return P
    tie = TIEBREAK[0] if tie is None else tie
    sc = side(P, M.fn[e, f], M.fh[e, f])
    if tie == 'plane' and not np.any(sc):
        return P if M.fsig[e, f] < 0 else np.zeros((0, 3))
    s = M.fsig[e, f] * sc; out = []
    for a in range(len(P)):
        b = (a + 1) % len(P)
        if s[a] <= 0:
            out.append(P[a])
        if (s[a] < 0 < s[b]) or (s[b] < 0 < s[a]):
            out.append(P[a] + (s[a] / (s[a] - s[b])) * (P[b] - P[a]))
    return np.array(out) if len(out) >= 3 else np.zeros((0, 3))


def rim_pieces(G, cells):
    """(triangle, M cell, points, area weights) for every rim triangle against every cut tetrahedron"""
    M = G.M; out = []; cs = set(int(x) for x in cells)
    for t in range(len(G.tri)):
        A = G.tri[t]; bl, bh = A.min(0), A.max(0)
        ci = [np.arange(max(0, np.searchsorted(e_, bl[d], 'right') - 1), min(len(e_) - 1, np.searchsorted(e_, bh[d], 'left')))
              for d, e_ in enumerate((M.xe, M.ye, M.ze))]
        for i in ci[0]:
            for j in ci[1]:
                for k in ci[2]:
                    for e in M.hex_tets[int(M.cidx(i, j, k))]:
                        e = int(e)
                        if e not in cs:
                            continue
                        P = A.copy()
                        for f in range(4):
                            P = clip_face(P, M, e, f)
                            if len(P) == 0:
                                break
                        if len(P):
                            X, w = g.poly_rule(P)
                            if w.sum() > 0:
                                out.append((t, e, X, w))
    return out


CONE_TIE = ['face']      # K0's surface-route tie on tetrahedra: 'face' (the check), 'normal' (core._cone_part, as r2t built it), 'none' (control)
CONE_BAND = 1e-13        # a face lies in a side plane when every own vertex is within CONE_BAND |n|max (1 + |R|max) (core._cone_part's band)


def cone_part(R, pl, tie=None):
    """K0's surface route on tetrahedra: the face polygon R (cell e's face, its own three vertices) clipped to rim triangle t's cone
    (its side planes pl[:3]). int3 (lead89), DG1X's route (flow/SPIKE_W84_DG1X.md): a tie, R lying in a side plane to the band, is
    decided ONCE per (side plane, face), on R's own vertices and with one sign shared by the two cones that hold the plane: the values
    are mtet.side's (one elementwise expression per (plane, point)); the neighbouring cone's side plane is the exact negation of this
    one (Geo.planes: the cross product of the shared edge, sign-fixed by the third vertex), so its values are the exact negations and
    its decision the exact complement. R goes whole to the cone on whose kept side (value <= 0) the sum of its values lies; at an
    exactly zero sum by the normal's first significant component (core._cone_part's rule, complementary too). Off the band the face is
    clipped as before (geo.clip_poly). r2t's as-built tie ('normal': the band on the running polygon, decided by the normal's sign)
    picked the wrong cone in 36 of 36 ties at DG1's edge case, -1e-13 (DG1X); 'none' keeps a face in every cone that holds its plane
    (the double count, DG1's control). The hex path keeps core._cone_part (bit for bit)."""
    tie = CONE_TIE[0] if tie is None else tie
    if tie == 'normal':
        from .core import _cone_part
        return _cone_part(R, pl)
    P = R.copy()
    for (nn, hh) in pl[:3]:
        if tie == 'face' and len(P):
            sR = side(R, nn, hh)
            if np.abs(sR).max() <= CONE_BAND * np.abs(nn).max() * (1 + np.abs(R).max()):
                sm = float(sR.sum())
                keep = (sm < 0) if sm != 0 else bool(nn[np.nonzero(np.abs(nn) > 1e-14 * np.abs(nn).max())[0][0]] > 0)
                P = P if keep else np.zeros((0, 3))
                continue
        P = g.clip_poly(P, nn, hh)
    return P


def surface_check(G, pc, own=True):
    """K0's surface route ('pos_own') on tetrahedra: each face's outside part summed directly (face x cone_t x the outer side
    of t's plane), the rim pieces with normal into H; against the volume route's V_out. Returns per cut cell (c1, c2, V, Ab).
    int3: the faces' cone parts by cone_part (the tie decided once per (side plane, face); CONE_TIE)."""
    _cone_part = cone_part
    M = G.M; res = {}
    for e in G.mu:
        Sw = np.zeros(3); Sx = np.zeros((3, 3)); Ab = 0.0; ps = pc.get(e, [])
        x0 = (sum(w @ X for (_, X, w) in ps) / sum(float(w.sum()) for (_, X, w) in ps)) if (own and ps) else M.Xc[e].mean(0)
        xr = x0 if own else np.zeros(3)
        for f in range(4):
            R = M.Xc[e][FACES[f]]; n = M.fsig[e, f] * M.fn[e, f]; n = n / np.linalg.norm(n)
            A = 0.0; xm = np.zeros(3)
            for t in G.tri_cand(e):
                P = g.clip_poly(_cone_part(R, G.planes[t]), *G.planes[t][3])
                if len(P):
                    X2, w2 = g.poly_rule(P); A += float(w2.sum()); xm = xm + w2 @ (X2 - xr)
            Sw += n * A; Sx += np.outer(n, xm); Ab += A
        for (t, X, w) in ps:
            Sw -= G.tri_n[t] * w.sum(); Sx -= np.outer(G.tri_n[t], w @ (X - xr)); Ab += w.sum()
        V = G.vout[e]; dia = np.cbrt(V)
        R2 = (Sx - V * np.eye(3)) if own else (Sx - np.outer(Sw, x0) - V * np.eye(3))
        res[int(e)] = (float(np.linalg.norm(Sw) / Ab), float(np.abs(R2).max() / (Ab * dia)), V, float(Ab))
    return res


# ---------------------------------------------------------------- the build checks (T2; m84's mesh.py rule and quality)
QUALITY_BOUND = dict(min_dihedral=5.0, min_radius_ratio=0.05)   # m84's declared bound (MT3), labelled a guess there


def rule_count(M):
    """cells whose four vertices all lie on the wall (no interior vertex)"""
    return int(np.all(M.wall[M.vn[:, :4]], 1).sum())


def quality(M):
    X = M.Xc; p = [X[:, i] for i in range(4)]; fn = []
    for k in range(4):
        a, b, c = FACES[k]; n_ = np.cross(X[:, b] - X[:, a], X[:, c] - X[:, a]); d = np.einsum('ij,ij->i', n_, X[:, k] - X[:, a])
        n_ = n_ * -np.sign(d)[:, None]; fn.append(n_ / np.linalg.norm(n_, axis=1, keepdims=True))
    dih = []
    for i, j in EDGES:
        k, l = [q for q in range(4) if q not in (i, j)]
        dih.append(np.pi - np.arccos(np.clip(np.einsum('ij,ij->i', fn[k], fn[l]), -1, 1)))
    dih = np.degrees(np.stack(dih, 1))
    vol = np.abs(np.einsum('ij,ij->i', np.cross(p[1] - p[0], p[2] - p[0]), p[3] - p[0])) / 6
    area = sum(0.5 * np.linalg.norm(np.cross(X[:, b] - X[:, a], X[:, c] - X[:, a]), axis=1) for a, b, c in FACES)
    rin = 3 * vol / area; a_, b_, c_ = p[1] - p[0], p[2] - p[0], p[3] - p[0]
    num = (np.sum(a_ * a_, 1)[:, None] * np.cross(b_, c_) + np.sum(b_ * b_, 1)[:, None] * np.cross(c_, a_)
           + np.sum(c_ * c_, 1)[:, None] * np.cross(a_, b_))
    Rc = np.linalg.norm(num, axis=1) / (12 * vol); rr = 3 * rin / Rc
    return dict(min_dihedral=float(dih.min()), max_dihedral=float(dih.max()), min_radius_ratio=float(rr.min()), nc=int(M.ne))


def check_build(M, bound=QUALITY_BOUND):
    """T2's build check: every tetrahedron has an interior vertex (the rule) and the shape bound; raises (stops the job)"""
    k = rule_count(M); q = quality(M)
    if k:
        raise MeshRuleError('%s split: %d tetrahedra have all four vertices on the wall' % (M.split, k))
    if q['min_dihedral'] < bound['min_dihedral'] or q['min_radius_ratio'] < bound['min_radius_ratio']:
        raise MeshQualityError('%s split: quality %.3g deg, rr %.3g below %s' % (M.split, q['min_dihedral'], q['min_radius_ratio'], bound))
    return dict(rule_violations=k, **q)


def mvol(M):
    """every M cell's volume (hex: the box; tet: the tetrahedron)"""
    return M.vol if getattr(M, 'kind', 'hex') == 'tet' else np.prod(M.hi - M.lo, axis=1)


def is_tet(M):
    return getattr(M, 'kind', 'hex') == 'tet'
