"""core: the join's geometry and the velocity operator (tl81's tl_base, r1c's merged copy). Geo (one pose: M, R, the rim
triangles, M's cut cells and exact outside moments, the rim pieces), the Gram sub-cells (closure), K and Mass, the divergence-form
constraint (whose P0 rows are the build's), and the setup of a rung. Law-specific (Stokes) parts: calibrate, assemble's
viscous blocks, build_B."""
import sys, os, json, time, resource, traceback, copy  # noqa: F401
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl  # noqa: F401
from . import H80_DIR
if H80_DIR not in sys.path:
    sys.path.insert(0, H80_DIR)
import s3h80 as m   # noqa: E402
from . import geo as g    # noqa: E402
from .rt import JOB, put, EXACT, BCO   # noqa: E402,F401


def jac(X, TD):
    J = np.einsum('enk,qnd->eqkd', X, TD)
    return np.linalg.det(J), np.linalg.inv(J)


_M_SIDE = {}        # int5 (lead91): Geo's M side by the bytes of its inputs (insertion order; the oldest goes first past _M_SIDE_KEEP)
_M_SIDE_KEEP = 4


def _m_side_key(G, M, mcells):
    """the M side's inputs, hashed: the rim triangles (planes, cones and directions follow from them and c), c, M's cells and edges,
    EXACT, mcells"""
    import hashlib
    h = hashlib.sha256()
    for x in (G.tri, G.c, M.lo, M.hi, M.xe, M.ye, M.ze, np.array([bool(EXACT[0])]), np.array([-1] if mcells is None else np.asarray(mcells, int))):
        a = np.ascontiguousarray(x); h.update(str((a.dtype.str, a.shape)).encode()); h.update(a.tobytes())
    return h.hexdigest()


def calibrate(sp3):
    """s0b's calibration of the engine's viscous form, mass and constraint scale on M's own (tube) cells; b in the fit's order (L, DD, TG) (Bas[0..2]): read it through viscous()"""
    Rr = m.rule(sp3.nq); TD, TW, TN, TP = Rr['D'], Rr['W'], Rr['N'], Rr['P']
    E1 = sp3.E1; ec = np.arange(24)
    det, Ji = jac(sp3.XsM[ec], TD); w0 = TW[None] * np.abs(det); dN = np.einsum('qnd,eqdk->eqnk', TD, Ji)
    L = np.einsum('eq,eqak,eqbk->eab', w0, dN, dN); S = np.einsum('eq,eqac,eqbd->eadbc', w0, dN, dN)
    Bas = np.zeros((3, len(ec), 81, 81))
    for c in range(3):
        Bas[0][:, 27 * c:27 * c + 27, 27 * c:27 * c + 27] = L
        for c2 in range(3):
            Bas[1][:, 27 * c:27 * c + 27, 27 * c2:27 * c2 + 27] = S[:, :, c2, :, c]
            Bas[2][:, 27 * c:27 * c + 27, 27 * c2:27 * c2 + 27] = S[:, :, c, :, c2]
    Ke = E1['K'][ec]; Am = np.c_[Bas[0].ravel(), Bas[1].ravel(), Bas[2].ravel()]
    coef, *_ = np.linalg.lstsq(Am, Ke.ravel(), rcond=None); kres = float(np.abs(Am @ coef - Ke.ravel()).max() / np.abs(Ke).max())
    Me = np.einsum('eq,qa,qb->eab', w0, TN, TN); mco = float((E1['M'][ec] * Me).sum() / (Me * Me).sum())
    BQe = np.einsum('eq,qj,eqac->ejca', w0, TP, dN).reshape(len(ec), 8, 81)
    bco = float((E1['BQ'][ec] * BQe).sum() / (BQe * BQe).sum())
    put(stage='calib', b=[float(x) for x in coef], kres=kres, mco=mco, bco=bco, ok=bool(kres < 1e-12))
    return [float(x) for x in coef], mco, bco


class Geo:
    """one pose: M (duct), R (reshaped free layers), the rim triangles, M's cell status and outside moments, the rim pieces"""

    def __init__(self, a, B, M, cen, mcells=None, layout='column', rim='fold', F=1.6, tout=None, tout_fh=None, tout_hR=None,
                 kout=None, rimtie=None, lift=None, override=None, skin='bowH', seam=None):
        """fold84 arms (keywords): layout 'column' (engine.fold: end nodes on the columns at min(F, duct-wall hit), outer cell tout)
        or 'bilinear' (tl81's reshape_R); rim 'fold' (engine.fold) or 'q2'.
        int (lead87): the defaults are the decided lead layout (engine.declared.REGISTRY 'rim_rule', 'outer_cell'): the column
        layout with the fold, the outer cell th = declared.OUTER_C x hR (fold90's rule: tout_hR), K pointwise (kout 'point'), the
        lift tie (rimtie 'lift') with liftsub (lift sub None: engine.fold.LIFT_SUB, 'piece'). kout, rimtie and lift stay attributes
        a driver may set after construction (core.assemble checks the rule). Any other choice is a comparison arm and names each
        departure: override={'<entry>': '<why>'}, written into every output record (rt.OVERRIDE). The declared lengths are
        checked here (declared.check_lengths), the rule at assemble (declared.check_rule); a breach stops (declared.Breach)."""
        from . import declared as _dc
        self.override = _dc.set_override(override)
        from . import fold as _fold
        if seam is None:                                                  # int7 (lead93): the declared seam (registry 'seam_rule'), H2q
            seam = _dc.SEAM_DEFAULT
        # int4 (lead90): R's skin by g1rb's bowH construction on the column layout (skin 'bowH', the default); skin 'rung' keeps the
        # rung's own fractions (an arm: the skin check refuses it unless override names 'skin'); ('bowH', s) scales t by s (a plant)
        self.skin_build = None
        if skin not in ('bowH', 'rung') and not (isinstance(skin, tuple) and skin[0] == 'bowH'):
            raise ValueError('Geo skin: %r' % (skin,))
        if layout == 'column' and skin != 'rung':
            self.skin_build = _fold.skin_construct(a, B, M, cen, F, tout, tout_fh, tout_hR, scale=1.0 if skin == 'bowH' else float(skin[1]))
        self.B, self.M = B, M; B.place(cen); self.c = c = np.asarray(B.cen, float)
        Kf = B.Kf; self.Kf = Kf; self.nl = nl = 2 * Kf
        if rim not in ('q2', 'fold') or layout not in ('bilinear', 'column'):
            raise ValueError('Geo arms: layout %r, rim %r' % (layout, rim))
        self.layout, self.rim = layout, rim
        if layout == 'column':
            if tout is None and tout_fh is None and tout_hR is None:
                tout_hR = _dc.OUTER_C                                         # int (lead87): the declared outer cell
            self.XR, self.rim_dev, self.colinfo = _fold.column_layout(B, Kf, c, M, F, tout, tout_fh, tout_hR, seam=seam); self.colwall = self.colinfo.pop('wall'); self.colfree = self.colinfo.pop('free')
            self.colinfo['skin'] = self.skin_build if self.skin_build is not None else dict(rule="the rung's own fractions (skin 'rung')")
        else:
            self.XR, self.rim_dev = g.reshape_R(B, Kf)
        if kout is None:
            kout = 'point' if rim == 'fold' else 'gram'
        if rimtie is None:
            rimtie = 'lift' if (rim == 'fold' and kout == 'point') else 'none'
        self.kout, self.rimtie, self.lift = kout, rimtie, dict(lift or {})
        self.fc = np.nonzero(B.free_c)[0]; self.vnR = B.vn[self.fc]; self.cl = B.cell_l[self.fc]
        # seam3d: the seam's arm (engine.fold.SEAM_ARMS; 'H2' the default from lead93) and each R cell's fold weights; 'folded' the cells built on
        # the fold's rule (I and R*: the outer cells; H2: also every cell of a column with phi > 0)
        # seam3d-h2 (seam3d's correction, 11 Dec 13:40): foldw = (phi (e, 9), K (e, 4, 2)): the cell's lattices carry weights on their
        # (P - q) hats, bottom c_b = a_b(z) + b_b(z) Phi, top c_t = a_t(z) + b_t(z) Phi (Phi the P1 interpolant of the columns' phi, K =
        # [a_b, b_b, a_t, b_t] at z = 0, 1: engine.fold.hats_w); the standard outer cell is phi 0, c_t = z (fold.hats).
        # 'H2' (map H2q, seam3d 13:55): the interface at fraction f carries Phi f (T_f - Q_f) of its own nine nodes (fb, ft the cell's
        # common fractions): b_b = fb (1 - z), b_t = ft z; the outer cell a_t = z (its top T), b_t = 0; the skin cell b_b = 0 (fb = 0).
        # Conforming: the interface's weight is the same from both cells and the far lattice's is 0 there. 'H2i' (the briefed map, a
        # comparison arm): b_b = 1 - z on cl >= 1, b_t = z below the rim, a_t = z on the outer cell. Neither changes a node or the end
        # rule (column_layout's H2 layout). int7 (lead93): 'H2' is the default (his decision 3, 11 Dec); seam3d's 'H2k' is struck (its
        # hats jump 0.35 across a radial interface) and 'Rs' dropped.
        self.seam = seam if layout == 'column' else 'I'
        phi = self.colinfo.pop('phi', None) if layout == 'column' else None
        fr = self.colinfo.pop('f', None) if layout == 'column' else None
        self.foldw = None; self.folded = self.cl == Kf - 1
        if phi is not None and (phi > 0).any():
            cols = B.cbase[self.fc]; ph = phi[cols]; out_ = self.cl == Kf - 1; Kw = np.zeros((len(self.fc), 4, 2))
            fr = np.asarray(fr, float); fb = fr[2 * self.cl]; ft = fr[2 * self.cl + 2]
            if self.seam == 'H2i':
                Kw[self.cl >= 1, 1] = (1.0, 0.0); Kw[~out_, 3] = (0.0, 1.0); Kw[out_, 2] = (0.0, 1.0)
            elif self.seam == 'H2':
                Kw[:, 1, 0] = fb; Kw[~out_, 3, 1] = ft[~out_]; Kw[out_, 2] = (0.0, 1.0)
            else:
                raise ValueError('seam %r carries a fold split but has no map' % (self.seam,))
            self.foldw = (ph, Kw); self.folded = out_ | (ph > 0).any(1)
        self.hR = float(np.median(_fold.rim_cell_size(self.XR, self.vnR[self.cl == Kf - 1])))          # int: fold90's hR, every layout
        self.fh_max = _fold.fold_height_max(B, Kf, self.XR) if layout == 'column' else None
        self.registry = _dc.check_lengths(self)
        gap = skin_gap(self); self.registry['body_geometry'] = dict(value=gap['d_geo'], line=None, ok=None, **gap)   # onebody: recorded, no line
        self.rn = np.unique(self.vnR); self.ridx = -np.ones(B.nn, int); self.ridx[self.rn] = np.arange(len(self.rn))
        self.layR = B.lay[self.rn]; self.nR = len(self.rn); self.nsc = M.nn + self.nR
        Xc = self.XR[self.vnR[:, 13]]; Xs = self.XR[self.vnR]
        # cell orientation (det at the centre)
        _, dN0 = m.shape27(np.zeros((1, 3)))
        J0 = np.einsum('enk,nd->ekd', Xs, dN0[0]); self.osg = np.sign(np.linalg.det(J0))
        # int4 (lead90): each cell's own reference orientation, its sign at the centre on the straight layout (R's nodes on their own
        # columns at uniform radial fractions of F - 1, no wall end, no fold): the node ordering's handedness, which no layout moves.
        # declared.check_cells judges det J against it, so a cell inverted at its centre is caught (osg alone follows the inversion)
        Xref = B.X.copy()
        for l_ in range(nl + 1):
            Xref[B.gb[:, l_]] = c[None] + (1.0 + (l_ / nl) * (F - 1.0)) * B.bn
        self.osg_ref = np.sign(np.linalg.det(np.einsum('enk,nd->ekd', Xref[self.vnR], dN0[0])))
        self.registry.update(_dc.check_cells(self))          # int3 (lead89): det J on every built R cell; the skin measured
        # rim triangles: 8 per rim face, owner sub-cell (cell, 4 sa + 2 sb + 1)
        rc = np.nonzero(self.cl == Kf - 1)[0]; tri, own = [], []
        for e in rc:
            for sa in range(2):
                for sb in range(2):
                    q = [self.vnR[e][9 * i + 3 * j + 2] for (i, j) in ((sa, sb), (sa + 1, sb), (sa + 1, sb + 1), (sa, sb + 1))]
                    P = self.XR[q]
                    for t in ((0, 1, 2), (0, 2, 3)):
                        tri.append(P[list(t)]); own.append((e, 4 * sa + 2 * sb + 1))
        self.tri = np.array(tri); self.tri_own = np.array(own)
        n = np.cross(self.tri[:, 1] - self.tri[:, 0], self.tri[:, 2] - self.tri[:, 0])
        sgn = np.sign(np.einsum('tk,tk->t', n, self.tri.mean(1) - c)); n *= sgn[:, None]
        self.tri_area = 0.5 * np.linalg.norm(n, axis=1); self.tri_n = n / (2 * self.tri_area[:, None])
        self.vis = float((np.einsum('tk,tk->t', self.tri_n, self.tri[:, 0] - c)).min())
        # frustum planes (keep n.x <= h): 3 side planes through c, and the triangle's plane (outer side kept)
        self.planes = []
        for t in range(len(self.tri)):
            A = self.tri[t]; pl = []
            for (p, q_, r) in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
                nn = np.cross(A[p] - c, A[q_] - c)
                if nn @ (A[r] - c) < 0:
                    nn = -nn
                pl.append((-nn, -nn @ c))
            pl.append((-self.tri_n[t], -self.tri_n[t] @ A[0]))
            self.planes.append(pl)
        dirs = (self.tri - c) / np.linalg.norm(self.tri - c, axis=2, keepdims=True); ct = dirs.mean(1); ct /= np.linalg.norm(ct, axis=1)[:, None]
        self.tri_dir = ct; self.tri_ang = np.arccos(np.clip(np.einsum('tk,tvk->tv', ct, dirs), -1, 1)).max(1)
        self.rin = float(np.einsum('tk,tk->t', self.tri_n, self.tri[:, 0] - c).min()); self.rout = float(np.linalg.norm(self.tri - c, axis=2).max())
        if getattr(M, 'kind', 'hex') == 'tet':          # r2t (wave 84, T1): M on straight P2 tetrahedra (engine.mtet), an arm
            from . import mtet as _mt
            _mt.geo_m(self, mcells); return
        # int5 (lead91, F0's brief W84_INT5 item 5): M's side (status, the cut cells' outside moments, the rim pieces) reads only the
        # rim triangles, c, M's cells, EXACT and mcells; a build with the same inputs in this process shares it (deep copies, keyed on
        # their bytes: the fast tier's two off builds, the default and the lift case, share one rim). m_side(fresh=True) recomputes it.
        self.m_side_key = _m_side_key(self, M, mcells); hit = _M_SIDE.get(self.m_side_key)
        if hit is not None:
            self.status, self.mu, self.vout, self.ntet, self.pieces = copy.deepcopy(hit); self.m_side_shared = True
        else:
            self.status, self.mu, self.vout, self.ntet, self.pieces = self.m_side(mcells); self.m_side_shared = False
            while len(_M_SIDE) >= _M_SIDE_KEEP:
                _M_SIDE.pop(next(iter(_M_SIDE)))
            _M_SIDE[self.m_side_key] = copy.deepcopy((self.status, self.mu, self.vout, self.ntet, self.pieces))
        put(stage='m_side', shared=self.m_side_shared, key=self.m_side_key[:16], ncut=len(self.mu), npieces=len(self.pieces), ok=True)

    def m_side(self, mcells=None):
        """M's side of the pose (computed, never shared): status (0 whole outside, 1 cut, 2 inside, -1 outside mcells), the cut cells'
        outside moments mu and volumes vout, the tet count ntet, the rim pieces"""
        M = self.M; c = self.c; save = getattr(self, 'ntet', None); self.ntet = 0
        # M cells: status 0 whole outside, 1 cut, 2 inside; outside moments of cut cells
        lo, hi = M.lo, M.hi; h = hi - lo
        near = np.clip(c, lo, hi); dmin = np.linalg.norm(near - c, axis=1)
        corners = np.stack([np.where(np.array([(b >> d) & 1 for d in range(3)])[None, :] == 1, hi, lo) for b in range(8)], 1)
        dmax = np.linalg.norm(corners - c, axis=2).max(1)
        status = np.zeros(M.ne, int); status[dmax <= self.rin] = 2
        cand = np.nonzero((dmin < self.rout) & (dmax > self.rin))[0]
        if mcells is not None:
            cand = np.intersect1d(cand, mcells)
        mus = {}; vout = {}
        for e in cand:
            mu, V = self.out_moments(e)
            Vb = np.prod(h[e])
            if (V == 0.0) if EXACT[0] else (V <= 1e-14 * Vb):
                status[e] = 2
            elif (not EXACT[0]) and V >= Vb * (1 - 1e-13):
                status[e] = 0
            else:
                status[e] = 1; mus[e] = mu; vout[e] = V
        if mcells is not None:
            rest = np.setdiff1d(np.arange(M.ne), mcells); status[rest] = -1
        pieces = self.rim_pieces(np.nonzero(status == 1)[0] if mcells is None else np.intersect1d(np.nonzero(status == 1)[0], mcells))
        ntet = self.ntet; self.ntet = save
        return status, mus, vout, ntet, pieces

    def tri_cand(self, e):
        M = self.M; bc = 0.5 * (M.lo[e] + M.hi[e]); hd = 0.5 * np.linalg.norm(M.hi[e] - M.lo[e]); v = bc - self.c; d = np.linalg.norm(v)
        if d <= hd * 1.01:
            return np.arange(len(self.tri))
        ang = np.arcsin(min(1.0, hd / d)); cosang = np.einsum('tk,k->t', self.tri_dir, v / d)
        return np.nonzero(np.arccos(np.clip(cosang, -1, 1)) <= ang + self.tri_ang + 1e-9)[0]

    def out_moments(self, e, inner=False):
        """exact reference moments (5,5,5) of (M cell e) minus H, by box x outer frustum of each rim triangle (positive tets)"""
        M = self.M; lo, hi = M.lo[e], M.hi[e]; mu = np.zeros((5, 5, 5)); V = 0.0
        for t in self.tri_cand(e):
            tets = g.box_tets(lo, hi)
            for (n, hh) in self.planes[t]:
                tets = g.clip_tets(tets, n, hh)
                if not tets:
                    break
            if tets:
                X, w = g.tets_rule(tets); self.ntet += len(tets)
                mu += g.moments(X, w, lo, hi - lo); V += float(w.sum())
        return mu, V

    def rim_pieces(self, cells):
        """(triangle, M cell, points, area weights) for every rim triangle against every cut M cell"""
        M = self.M; out = []
        cs = set(int(x) for x in cells)
        for t in range(len(self.tri)):
            A = self.tri[t]; bl, bh = A.min(0), A.max(0)
            ci = [np.arange(max(0, np.searchsorted(e_, bl[d], 'right') - 1), min(len(e_) - 1, np.searchsorted(e_, bh[d], 'left')))
                  for d, e_ in enumerate((M.xe, M.ye, M.ze))]
            for i in ci[0]:
                for j in ci[1]:
                    for k in ci[2]:
                        e = int(M.cidx(i, j, k))
                        if e not in cs:
                            continue
                        P = A.copy()
                        for d in range(3):
                            ed = np.eye(3)[d]
                            P = g.clip_poly(P, ed, M.hi[e][d]); P = g.clip_poly(P, -ed, -M.lo[e][d])
                            if len(P) == 0:
                                break
                        if len(P):
                            X, w = g.poly_rule(P)
                            if w.sum() > 0:
                                out.append((t, e, X, w))
        return out


def ref_faces():
    """the 48 sub-cell face incidences of a cell: (sub, d, side), 9 reference points each, weights, corner lattice ids"""
    out = []
    for s in range(8):
        ss = ((s >> 2) & 1, (s >> 1) & 1, s & 1)
        for d in range(3):
            d1, d2 = (d + 1) % 3, (d + 2) % 3
            for side in (0, 1):
                v = -1 + ss[d] + side
                P = np.zeros((9, 3)); P[:, d] = v
                t1, t2 = np.meshgrid(-1 + ss[d1] + (g.GL3x + 1) / 2, -1 + ss[d2] + (g.GL3x + 1) / 2, indexing='ij')
                P[:, d1] = t1.ravel(); P[:, d2] = t2.ravel()
                w = np.outer(g.GL3w, g.GL3w).ravel() / 4
                cor = []
                for a_ in (0, 1):
                    for b_ in (0, 1):
                        L = [0, 0, 0]; L[d] = v + 1; L[d1] = ss[d1] + a_; L[d2] = ss[d2] + b_; cor.append(9 * L[0] + 3 * L[1] + L[2])
                out.append((s, d, side, P, w, cor))
    return out


RF = ref_faces()


RFP = np.concatenate([f[3] for f in RF]); RFN, RFD = m.shape27(RFP)


def gram(G, gcells, arm, plant=None):
    """Gram sub-cells of R cells gcells (indices into G.fc): face sums Sig_k (nsub x nsc), V, closedness; rim triangles read m"""
    M = G.M; nM = M.nn; Kf, nl = G.Kf, G.nl; ng = len(gcells); nsub = 8 * ng
    pos = -np.ones(len(G.fc), int); pos[gcells] = np.arange(ng)
    Xs = G.XR[G.vnR[gcells]]
    x = np.einsum('pn,enk->epk', RFN, Xs); J = np.einsum('pnd,enk->epkd', RFD, Xs)       # (ng, 432, 3), (ng, 432, 3, 3)
    keys, sub, sign_side, typ, wn, xs = [], [], [], [], [], []
    for fi, (s, d, side, P, w, cor) in enumerate(RF):
        d1, d2 = (d + 1) % 3, (d + 2) % 3; sl = slice(9 * fi, 9 * fi + 9)
        nv = np.cross(J[:, sl, :, d1], J[:, sl, :, d2]) * ((1 if side else -1) * G.osg[gcells])[:, None, None] * w[None, :, None]
        wn.append(nv); xs.append(x[:, sl])
        keys.append(np.sort(G.vnR[gcells][:, cor], 1))
        isskin = (G.cl[gcells] == 0) & (d == 2) & (side == 0) & (((s >> 0) & 1) == 0)
        isrim = (G.cl[gcells] == Kf - 1) & (d == 2) & (side == 1) & ((s & 1) == 1)
        typ.append(np.where(isrim, 2, np.where(isskin, 1, 0)))
        sub.append(8 * np.arange(ng) + s)
    keys = np.stack(keys, 1).reshape(-1, 4); sub = np.stack(sub, 1).ravel(); typ = np.stack(typ, 1).ravel()
    wn = np.stack(wn, 1).reshape(-1, 9, 3); xs = np.stack(xs, 1).reshape(-1, 9, 3)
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
    # owner reads: R hats
    ow_w = wn[owner]; ow_x = xs[owner]; ow_c = cellof[owner]; ow_f = fidx[owner]; ow_t = typ[owner]
    NR = RFN.reshape(48, 9, 27)[ow_f]                                                  # (nF, 9, 27)
    nodes = G.vnR[gcells][ow_c]; lay = G.B.lay[nodes]; col = nM + G.ridx[nodes]
    mask = np.ones_like(lay, bool)
    rows_, cols_, vals_ = [[], [], []], [[], [], []], [[], [], []]
    FR = np.einsum('fpk,fpa->fak', ow_w, NR) * mask[:, :, None]
    for k in range(3):
        rows_[k].append(np.repeat(np.arange(nF), 27)); cols_[k].append(col.ravel()); vals_[k].append(FR[:, :, k].ravel())
    # rim triangles (faces nF + t), owner sub-cell, read m on the exact pieces
    tri_sub = []; ntr = len(G.tri)
    tsum = np.zeros((ntr, 3)); txs = np.zeros((ntr, 3, 3)); tx1 = np.zeros(ntr); tabs = np.zeros(ntr)
    for ip, (t, e, X, w) in enumerate(G.pieces):
        if plant is not None and ip == plant:
            w = w * (1 + 1e-6)
        if getattr(M, 'kind', 'hex') == 'tet':          # r2t: M's P2 hats on the piece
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
    # closedness per sub-cell (owner geometry, signed)
    fs = np.r_[ow_w.sum(1), tsum]; fxs = np.r_[np.einsum('fpk,fpl->fkl', ow_w, ow_x), txs]
    fx1 = np.r_[np.einsum('fpk,fpk->f', ow_w, ow_x), tx1]; fab = np.r_[np.linalg.norm(ow_w, axis=2).sum(1), tabs]
    Sw = Inc @ fs; Sx = (Inc @ fxs.reshape(-1, 9)).reshape(-1, 3, 3); V = (Inc @ fx1) / 3; Ab = abs(Inc) @ fab
    x0 = np.zeros((nsub, 3)); cntp = np.zeros(nsub)
    np.add.at(x0, sub[kidx], np.r_[ow_x.mean(1)][inv]); np.add.at(cntp, sub[kidx], 1.0); x0 /= np.maximum(cntp, 1)[:, None]
    dia = np.cbrt(np.abs(V)) + 1e-300
    c1 = np.linalg.norm(Sw, axis=1) / Ab
    c2 = np.abs(Sx - np.einsum('ck,cl->ckl', Sw, x0) - V[:, None, None] * np.eye(3)).max((1, 2)) / (Ab * dia)
    Sig = [(Inc @ Phi[k]).tocsr() for k in range(3)]
    return dict(Sig=Sig, V=V, c1=c1, c2=c2, Ab=Ab, nsub=nsub, nF=nF, unmatched=unmatched, gcells=gcells, Inc=Inc, Phi=Phi,
                rimsub=np.unique(tri_sub[okt]), skin_sub=np.unique(sub[kidx][typ[kidx] == 1]))


_CT = {}


_AG = {}


def absgrad(h):
    """int over a whole box of |d_k N_a| (Gauss 5): a hat's own gradient scale, for row-relative closure"""
    key = tuple(np.round(h, 12))
    if key not in _AG:
        Rr = m.rule(5); s_ = 2.0 / np.asarray(h); _AG[key] = np.einsum('q,qak->ak', Rr['W'] * np.prod(h) / 8, np.abs(Rr['D'] * s_[None, None, :]))
    return _AG[key]


def mcell_tab(G, e):
    M = G.M; h = M.hi[e] - M.lo[e]
    if G.status[e] == 0:
        key = tuple(np.round(h, 12))
        if key not in _CT:
            _CT[key] = g.cell_tables(g.box_moments(h), h)
        return _CT[key]
    return g.cell_tables(G.mu[e], h)


def assemble(G, arm, b, mco, plant=None, gneg=None, form=None):
    """K, Mass (z: 3 per scalar node, M then R), closure g (nsc, 3) and its scale; Dirichlet mask; form: the viscous form (None: set_form's)"""
    if hasattr(G, 'registry'):                                   # int (lead87): the rim rule, checked on every build (declared.check_rule)
        from . import declared as _dc, fold as _fd
        G.registry['rim_rule'] = _dc.check_rule(G, _fd.LIFT_SUB)
        G.registry['body_rule'] = _dc.check_body(G)                # onebody: the body's one description (R's skin), or a named control
        G.registry['layer_delta'] = _dc.check_layer(G, _dc.step_s(), mu=float(b[0]))   # int5: h1 <= 1.7 delta at the step's s (s = 0 exempt)
        if not getattr(G, '_registry_put', False):
            put(stage='registry', checks=G.registry, ok=True); G._registry_put = True
    M = G.M; nsc = G.nsc; nM = M.nn; nl = G.nl
    Pr = [[[] for _ in range(3)] for _ in range(3)]; Mr = []; gk = np.zeros((nsc, 3)); ga = np.zeros((nsc, 3))
    if getattr(M, 'kind', 'hex') == 'tet':              # r2t: M's P2 tetrahedra, whole (m84's tables) or cut (their outside part)
        from . import mtet as _mt
        WT = M.whole_tabs()
        for e in np.nonzero((G.status == 0) | (G.status == 1))[0]:
            T_ = _mt.tab_cell(M, G, e); vn = M.vn[e]; r_, c_ = np.repeat(vn, 10), np.tile(vn, 10)
            for k in range(3):
                for l in range(3):
                    Pr[k][l].append((T_['I'][k][l].ravel(), r_, c_))
            Mr.append((T_['Mm'].ravel() * mco, r_, c_)); np.add.at(gk, vn, T_['g']); np.add.at(ga, vn, WT['ag'][e])
    for e in np.nonzero(((G.status == 0) | (G.status == 1)) & (getattr(M, 'kind', 'hex') != 'tet'))[0]:
        I, Mm, gg, BQ = mcell_tab(G, e); vn = M.vn[e]; r_, c_ = np.repeat(vn, 27), np.tile(vn, 27)
        for k in range(3):
            for l in range(3):
                Pr[k][l].append((I[k][l].ravel(), r_, c_))
        Mr.append((Mm.ravel() * mco, r_, c_)); np.add.at(gk, vn, gg); np.add.at(ga, vn, absgrad(M.hi[e] - M.lo[e]))
    Rr = m.rule(5); TN, TD, TW = Rr['N'], Rr['D'], Rr['W']
    if arm != 'HY':
        raise ValueError('arm %r: the engine assembles HY only (SG retired, st81)' % (arm,))
    fold_ = getattr(G, 'rim', 'q2') == 'fold'
    fd = getattr(G, 'folded', G.cl == G.Kf - 1) if fold_ else (G.cl == G.Kf - 1)      # seam3d-h2: the cells on the fold's rule
    pc = np.nonzero(~fd)[0]
    for i0 in range(0, len(G.fc), 128):
        ce = np.arange(i0, min(i0 + 128, len(G.fc))); X = G.XR[G.vnR[ce]]; det, Ji = jac(X, TD); w0 = TW[None] * np.abs(det)
        nodes = nM + G.ridx[G.vnR[ce]]
        Me = np.einsum('eq,qa,qb->eab', w0, TN, TN) * mco
        if getattr(G, 'rim', 'q2') == 'fold':          # fold84: the outer cells' Mass comes from engine.fold below
            km = ~fd[ce]; Me = Me[km]; nodes_m = nodes[km]
        else:
            nodes_m = nodes
        Mr.append((Me.ravel(), np.repeat(nodes_m, 27, axis=1).ravel(), np.tile(nodes_m, (1, 27)).ravel()))
        cp = np.isin(ce, pc)
        if cp.any():
            dN = np.einsum('qnd,eqdk->eqnk', TD, Ji[cp]); wp = w0[cp]; nd = nodes[cp]
            for k in range(3):
                for l in range(3):
                    Pr[k][l].append((np.einsum('eq,eqa,eqb->eab', wp, dN[..., k], dN[..., l]).ravel(), np.repeat(nd, 27, axis=1).ravel(), np.tile(nd, (1, 27)).ravel()))
            gg = np.einsum('eq,eqak->eak', wp, dN); np.add.at(gk, nd, gg); np.add.at(ga, nd, np.einsum('eq,eqak->eak', wp, np.abs(dN)))
    if getattr(G, 'rim', 'q2') == 'fold':
        from . import fold as _fold
        Mr.append(_fold.mass_outer(G, mco)); gr = _fold.gram_fold(G, np.nonzero(fd)[0], arm, plant=plant)
    else:
        gr = gram(G, np.nonzero(G.cl == G.Kf - 1)[0], arm, plant=plant)
    Wd = 1.0 / gr['V']
    if gneg is not None:
        Wd = Wd.copy(); Wd[gneg] = -Wd[gneg]
    Wm = sp.diags(Wd)
    kpt = None; tie = None
    if getattr(G, 'rimtie', 'none') != 'none' and not (getattr(G, 'rim', 'q2') == 'fold' and getattr(G, 'kout', 'gram') == 'point'):
        raise ValueError('rimtie %r rides on the fold with kout point' % (G.rimtie,))
    if getattr(G, 'rim', 'q2') == 'fold' and getattr(G, 'kout', 'gram') == 'point':
        kpt, gpt, apt = _fold.k_outer(G, closure=True)            # fold85: the closure of the K assembled (the storage rule's)
        gk += gpt; ga += apt
        if getattr(G, 'rimtie', 'none') != 'none':                # fold86: the third rim rule (engine.fold.rim_tie)
            tie = _fold.rim_tie(G, viscous(b, form)); gk += tie['g']; ga += tie['ga']
            kpt = [[(kpt[k][l] + tie['P'][k][l]).tocsr() for l in range(3)] for k in range(3)]
    else:
        for k in range(3):
            gk[:, k] += np.asarray(gr['Sig'][k].sum(0)).ravel(); ga[:, k] += np.asarray(abs(gr['Sig'][k]).sum(0)).ravel()

    def tosp(lst):
        A = sp.csr_matrix((nsc, nsc))
        for it in lst:
            A = A + (it[0].tocsr() if len(it) == 1 else sp.csr_matrix((it[0], (it[1], it[2])), shape=(nsc, nsc)))
        return A
    P = [[None] * 3 for _ in range(3)]
    for k in range(3):
        for l in range(3):
            if l < k:
                P[k][l] = P[l][k].T.tocsr(); continue
            if kpt is not None:                         # fold84: the folded outer cells integrated pointwise (no Gram term)
                P[k][l] = (tosp(Pr[k][l]) + kpt[k][l]).tocsr()
            else:
                P[k][l] = (tosp(Pr[k][l]) + gr['Sig'][k].T @ Wm @ gr['Sig'][l]).tocsr()
    E = lambda i, j: sp.csr_matrix(([1.0], ([i], [j])), shape=(3, 3))
    cL, cT, cD = viscous(b, form); K = sp.kron(P[0][0] + P[1][1] + P[2][2], cL * sp.eye(3))
    for i in range(3):
        for j in range(3):
            K = K + cT * sp.kron(P[j][i], E(i, j)) + (cD * sp.kron(P[i][j], E(i, j)) if cD != 0 else 0)
    if tie is not None and tie['KP'] is not None:              # fold86: Nitsche's penalty (nodes, x I3)
        K = K + sp.kron(tie['KP'], sp.eye(3))
    K = K.tocsr(); Ms = sp.kron(tosp(Mr), sp.eye(3)).tocsr()
    dirn = np.zeros(nsc, bool); dirn[:nM] = M.wall; lr = G.layR
    dirn[nM:] = (lr == 0)
    return dict(K=K, Mass=Ms, g=gk, ga=ga, dir=np.repeat(dirn, 3), gr=gr, P=P, tie=tie)


K0_ROUTES = ('sub', 'pos', 'pos_own')
_K0_ROUTE = ['pos_own']     # v0.3 (F0, 10 Dec): the suite's route; the suite is m_surface_check's only caller, so the default follows it


def set_k0_route(route='pos_own'):
    """the route m_surface_check takes when its `route` keyword is left out: the process's arm, like geo.set_quad and set_form.
    'pos_own' (the build from v0.3, k0f wave 84): each face's part outside H summed directly, the moment sums about the cell's own
    rim pieces' centroid. Named arms: 'sub' (the build through v0.2): each box face less its parts inside H, moment sums about the
    origin; 'pos': the outside parts summed directly, moments as 'sub'. See m_surface_check."""
    if route not in K0_ROUTES:
        raise ValueError('route %r: one of %s' % (route, K0_ROUTES))
    _K0_ROUTE[0] = route; return route


def m_surface_check(G, plant=None, route=None):
    """K0 for M's cut cells by the surface route: the box faces' parts outside H plus the rim pieces (normal into H); against
    the volume route's V_out. Returns per cut cell (c1, c2, V_out, Ab): c1 = |sum w n| / Ab, c2 = |sum w n x - V I| / (Ab dia),
    Ab the cell's outside surface area by this route (c1's normalisation; the suite's Rule A draws on area / Ab, v0.3).
    route (None: set_k0_route's, 'pos_own' by default from v0.3):
    - 'sub' (the build through v0.2): a face's outside part is the whole face less (face x inner cone of each candidate
      triangle); moment sums about the origin.
    - 'pos' (k0f): a face's outside part is summed directly, face x cone_t x the outer side of t's plane (G.planes[t], the
      volume route's own partition) over the candidate triangles, so no whole face cancels against its inner parts.
    - 'pos_own': 'pos' with the moment sums about the cell's rim pieces' area centroid (a point of the outside region).
    k0f measured (off pose, small rung): 'sub' rounds each face at the whole face's scale times |x|, which the net
    normalisation lifts 8e3 x at a cell whose outside part is 2.6e-4 of its box."""
    route = _K0_ROUTE[0] if route is None else route
    if route not in K0_ROUTES:
        raise ValueError('route %r: one of %s' % (route, K0_ROUTES))
    M = G.M; res = {}
    pc = {}
    for ip, (t, e, X, w) in enumerate(G.pieces):
        if plant is not None and ip == plant:
            w = w * (1 + 1e-6)
        pc.setdefault(e, []).append((t, X, w))
    if getattr(M, 'kind', 'hex') == 'tet':              # r2t: the 'pos' routes on tetrahedra (engine.mtet)
        if route == 'sub':
            raise ValueError("route 'sub' is not built on tetrahedra")
        from . import mtet as _mt
        return _mt.surface_check(G, pc, route == 'pos_own')
    if route != 'sub':
        return _m_surface_pos(G, pc, route == 'pos_own')
    for e in G.mu:
        lo, hi = M.lo[e], M.hi[e]; Sw = np.zeros(3); Sx = np.zeros((3, 3)); Ab = 0.0
        for d in range(3):
            for side in (0, 1):
                n = np.zeros(3); n[d] = 1.0 if side else -1.0; v = hi[d] if side else lo[d]
                o1, o2 = (d + 1) % 3, (d + 2) % 3; R = np.zeros((4, 3)); R[:, d] = v
                R[:, o1] = [lo[o1], hi[o1], hi[o1], lo[o1]]; R[:, o2] = [lo[o2], lo[o2], hi[o2], hi[o2]]
                X, w = g.poly_rule(R); A = float(w.sum()); xm = w @ X
                for t in G.tri_cand(e):
                    P = _cone_part(R, G.planes[t])
                    P = g.clip_poly(P, G.tri_n[t], G.tri_n[t] @ G.tri[t][0])
                    if len(P):
                        X2, w2 = g.poly_rule(P); A -= float(w2.sum()); xm = xm - w2 @ X2
                Sw += n * A; Sx += np.outer(n, xm); Ab += abs(A)
        for (t, X, w) in pc.get(e, []):
            Sw -= G.tri_n[t] * w.sum(); Sx -= np.outer(G.tri_n[t], w @ X); Ab += w.sum()
        V = G.vout[e]; x0 = 0.5 * (lo + hi); dia = np.cbrt(V)
        res[int(e)] = (float(np.linalg.norm(Sw) / Ab), float(np.abs(Sx - np.outer(Sw, x0) - V * np.eye(3)).max() / (Ab * dia)), V, float(Ab))
    return res


def _cone_part(R, pl):
    """a face polygon R clipped to triangle t's cone (its three side planes pl[:3]); a face lying in a side plane (to 1e-13)
    is kept whole or dropped by the tie-break on the plane normal's first significant component (r1b's TS1)"""
    P = R.copy()
    for (nn, hh) in pl[:3]:
        if len(P) and np.abs(P @ nn - hh).max() <= 1e-13 * np.abs(nn).max() * (1 + np.abs(P).max()):
            P = P if (nn[np.nonzero(np.abs(nn) > 1e-14 * np.abs(nn).max())[0][0]] > 0) else np.zeros((0, 3))
            continue
        P = g.clip_poly(P, nn, hh)
    return P


def _m_surface_pos(G, pc, own):
    """m_surface_check's 'pos' and 'pos_own' routes (pc: the cells' rim pieces, plant applied)"""
    M = G.M; res = {}
    for e in G.mu:
        lo, hi = M.lo[e], M.hi[e]; Sw = np.zeros(3); Sx = np.zeros((3, 3)); Ab = 0.0; ps = pc.get(e, [])
        if own and ps:
            x0 = sum(w @ X for (_, X, w) in ps) / sum(float(w.sum()) for (_, X, w) in ps)
        else:
            x0 = 0.5 * (lo + hi)
        xr = x0 if own else np.zeros(3)                                   # the moment sums' origin
        for d in range(3):
            for side in (0, 1):
                n = np.zeros(3); n[d] = 1.0 if side else -1.0; v = hi[d] if side else lo[d]
                o1, o2 = (d + 1) % 3, (d + 2) % 3; R = np.zeros((4, 3)); R[:, d] = v
                R[:, o1] = [lo[o1], hi[o1], hi[o1], lo[o1]]; R[:, o2] = [lo[o2], lo[o2], hi[o2], hi[o2]]
                A = 0.0; xm = np.zeros(3)
                for t in G.tri_cand(e):
                    P = g.clip_poly(_cone_part(R, G.planes[t]), *G.planes[t][3])     # the outer side of t's plane
                    if len(P):
                        X2, w2 = g.poly_rule(P); A += float(w2.sum()); xm = xm + w2 @ (X2 - xr)
                Sw += n * A; Sx += np.outer(n, xm); Ab += A
        for (t, X, w) in ps:
            Sw -= G.tri_n[t] * w.sum(); Sx -= np.outer(G.tri_n[t], w @ (X - xr)); Ab += w.sum()
        V = G.vout[e]; dia = np.cbrt(V)
        R2 = (Sx - V * np.eye(3)) if own else (Sx - np.outer(Sw, x0) - V * np.eye(3))
        res[int(e)] = (float(np.linalg.norm(Sw) / Ab), float(np.abs(R2).max() / (Ab * dia)), V, float(Ab))
    return res


def node_classes(G, arm, A):
    M = G.M; nM = M.nn; nsc = G.nsc
    st = np.zeros((nM, 3)); 
    for s_ in (0, 1, 2):
        np.add.at(st[:, s_], M.vn[G.status == s_].ravel(), 1.0)
    cls = {}
    cls['M_out'] = np.r_[(st[:, 1] == 0) & (st[:, 2] == 0), np.zeros(G.nR, bool)]
    cls['M_cut'] = np.r_[st[:, 1] > 0, np.zeros(G.nR, bool)]
    cls['M_in'] = np.r_[(st[:, 0] == 0) & (st[:, 1] == 0), np.zeros(G.nR, bool)]
    lr = G.layR
    for nm, sel in (('R_skinlayer', (lr >= 1) & (lr <= 2)), ('R_mid', (lr > 2) & (lr < G.nl - 2)), ('R_rimlayer', (lr >= G.nl - 2) & (lr < G.nl)), ('R_rim', lr == G.nl)):
        cls[nm] = np.r_[np.zeros(nM, bool), sel]
    return cls


def cstat(r, s, sel, cls):
    out = {}
    for k, b in cls.items():
        q = b & sel & (s > 1e-300)
        out[k] = [int(q.sum()), float((np.abs(r[q]) / s[q]).max()) if q.any() else None]
    return out


def fld(kind, Xz, c0):
    x = Xz - c0; u = np.zeros_like(x)
    if kind == 'const': u[:, 0] = 1
    elif kind == 'rot': u[:, 0] = -x[:, 1]; u[:, 1] = x[:, 0]
    elif kind == 'shear': u[:, 0] = x[:, 1]
    elif kind == 'ext': u[:, 0] = x[:, 0]; u[:, 1] = -x[:, 1]
    return u


def build_B(G, A, arm, bco, gr=None, full=False):
    """divergence-form constraint: M's Q1 + P0 on the outside part (exact moments); R's Q1 + P0: pointwise cells by Gauss 5,
    Gram sub-cells as q(centroid of the reference sub-cell) tr(S_c u). Rows: M q1 | M p0 | R q1 | R p0; dead rows dropped."""
    M = G.M; nsc = G.nsc; nM = M.nn; gr = A['gr'] if gr is None else gr
    Rq = np.unique(G.vnR[:, m.CORN]); rq = -np.ones(G.B.nn, int); rq[Rq] = np.arange(len(Rq))
    o1 = M.npv; o2 = o1 + getattr(M, 'np0', M.ne); o3 = o2 + len(Rq); nr = o3 + len(G.fc)
    R_, C_, V_ = [], [], []
    tet = getattr(M, 'kind', 'hex') == 'tet'
    if tet:                                              # r2t: Taylor-Hood on M: P1 rows only (no P0)
        from . import mtet as _mt
        for e in np.nonzero((G.status == 0) | (G.status == 1))[0]:
            BQ = _mt.tab_cell(M, G, e)['BQ']; cols = (3 * M.vn[e][:, None] + np.arange(3)).ravel()
            R_.append(np.repeat(M.pn[e], 30)); C_.append(np.tile(cols, 4)); V_.append(BQ.reshape(4, 30).ravel())
    for e in np.nonzero(((G.status == 0) | (G.status == 1)) & (not tet))[0]:
        _, _, gg, BQ = mcell_tab(G, e); cols = (3 * M.vn[e][:, None] + np.arange(3)).ravel()
        R_.append(np.repeat(M.pn[e], 81)); C_.append(np.tile(cols, 8)); V_.append(BQ.reshape(8, 81).ravel())
        R_.append(np.full(81, o1 + e)); C_.append(cols); V_.append(gg.ravel())
    Rr = m.rule(5); TN, TD, TW, TP = Rr['N'], Rr['D'], Rr['W'], Rr['P']
    gsub = np.zeros(len(G.fc), bool); gsub[gr['gcells']] = True
    pcells = np.nonzero(~gsub)[0]
    if len(pcells):
        X = G.XR[G.vnR[pcells]]; det, Ji = jac(X, TD); w0 = TW[None] * np.abs(det); dN = np.einsum('qnd,eqdk->eqnk', TD, Ji)
        Bq = np.einsum('eq,qj,eqak->ejak', w0, TP, dN).reshape(len(pcells), 8, 81); Bp = np.einsum('eq,eqak->eak', w0, dN).reshape(len(pcells), 81)
        cols = (3 * (nM + G.ridx[G.vnR[pcells]])[:, :, None] + np.arange(3)).reshape(len(pcells), 81)
        rows = o2 + rq[G.vnR[pcells][:, m.CORN]]
        R_.append(np.repeat(rows, 81, axis=1).ravel()); C_.append(np.tile(cols, (1, 8)).ravel()); V_.append(Bq.ravel())
        R_.append(np.repeat(o3 + pcells, 81)); C_.append(cols.ravel()); V_.append(Bp.ravel())
    # Gram sub-cells: tr(S_c u) as a row over z
    Tr = sp.hstack([gr['Sig'][k] for k in range(3)]).tocsr()            # columns k * nsc + n
    perm = np.r_[[3 * n_ + k for k in range(3) for n_ in range(nsc)]]
    Tr = sp.csr_matrix((Tr.data, perm[Tr.indices], Tr.indptr), shape=Tr.shape)
    sub = np.arange(gr['nsub']); cell = gr['gcells'][sub // 8]; ss = np.stack([(sub >> 2) & 1, (sub >> 1) & 1, sub & 1], 1) - 0.5
    Q = m.shapeP(ss)[:, :8]; rows = o2 + rq[G.vnR[cell][:, m.CORN]]
    Wq = sp.csr_matrix((Q.ravel(), (rows.ravel(), np.repeat(sub, 8))), shape=(nr, gr['nsub'])) + sp.csr_matrix((np.ones(len(sub)), (o3 + cell, sub)), shape=(nr, gr['nsub']))
    Bm = (sp.csr_matrix((np.concatenate(V_), (np.concatenate(R_), np.concatenate(C_))), shape=(nr, 3 * nsc)) + Wq @ Tr) * bco
    Bm = Bm.tocsr(); live = np.asarray(abs(Bm).sum(1)).ravel() > 0
    if full:
        return Bm, live
    grp = np.r_[np.zeros(M.npv, int), np.ones(o2 - o1, int), np.full(len(Rq), 2), np.full(len(G.fc), 3)]
    pos = np.r_[M.X[M.qn], (0.5 * (M.lo + M.hi))[:o2 - o1], G.XR[Rq], G.XR[G.vnR[:, 13]]]
    return Bm[live], grp[live], pos[live], int((~live).sum())


def setup(pose):
    arm = dict(hM=float(JOB.get('hM', 1.0)), n=int(JOB.get('n', 2)), nM=4, kM=2, Rt=2.5, closed=True, kind='held', s=0.0, build='L4a', xbs=pose['xbs'], cy=pose['cy'], cz=pose['cz'])
    arm.update(JOB.get('h80', {}))     # eng83: a rung's own H80 keys (the smallest rung's); the record's jobs set none
    a = m.resolve(dict(arm, name='tl81')); T, B, sp3 = m.build(a)
    xe = T.xe
    if JOB.get('mx') is not None:       # fold87 (harness arm): M's x edges uniform over the tube's length, mx cells (the build: T.xe, graded)
        xe = np.linspace(float(T.xe[0]), float(T.xe[-1]), int(JOB['mx']) + 1)
    M = g.Duct(xe, a=2.5, ny=int(JOB.get('ny', 8)))
    return a, T, B, sp3, M


def zfields(G, arm, kind):
    """a linear field in z: M nodes at M's positions; R nodes (HY) hold u_R"""
    M = G.M; c0 = G.c; uM = fld(kind, M.X, c0); uR = fld(kind, G.XR[G.rn], c0)
    return np.r_[uM, uR].ravel()


def inside_H(G, Q):
    """point-in-H (vectorised): the rim triangle whose radial cone holds the direction, and its hit distance. c itself is in H
    (onebody: H is the rim's cones from c; at r = 0 the direction is undefined and the test read NaN, so callers added r < 1, the
    exact sphere, to cover c: that guard is gone, c is H's own centre)"""
    c = G.c; SN = np.array([[pl[k][0] for k in range(3)] for pl in G.planes]); SH = np.array([[pl[k][1] for k in range(3)] for pl in G.planes])
    out = np.zeros(len(Q), bool)
    for i0 in range(0, len(Q), 4000):
        U = Q[i0:i0 + 4000] - c; r = np.linalg.norm(U, axis=1); U = U / r[:, None]
        ok = (np.einsum('tjk,pk->ptj', SN, c + U) <= SH[None] + 1e-13).all(2)
        t = np.argmax(ok, 1)
        sdist = np.einsum('pk,pk->p', G.tri_n[t], G.tri[t, 0] - c) / np.einsum('pk,pk->p', G.tri_n[t], U)
        out[i0:i0 + 4000] = (r < sdist) | (r == 0)
    return out


def skin_gap(G, ng=65, chunk=64):
    """onebody (wave 84): the declared geometric error of the body's one description. The body is what R's Q2 skin bounds (the
    cl == 0 cells' face xi3 = -1, the map R's cells use); the exact sphere |x - c| = BODY_R is read only here and in comparisons
    with exact values. Sampled on an ng x ng grid of each skin face (both ends of every edge included, so the nine nodes are
    samples): dev = |x - c| - BODY_R. Returns d_geo = max |dev| (the Hausdorff distance between the skin and the sphere, the skin
    being a radial graph about c: then every point of either surface is within |dev| of the other along its ray), dev_out (max dev,
    the skin outside the sphere), dev_in (min dev), node_dev (max |dev| at the skin's nodes: the construction puts them on the
    sphere), and cos_min, the least |cos| between the ray from c and the skin's normal over the samples (the radial-graph premise
    of seam.inside_skin: > 0). A sampled maximum: it converges with ng (the report's sweep gives 33, 65, 129)."""
    from .declared import BODY_R
    sk = np.nonzero(G.cl == 0)[0]; c = np.asarray(G.c, float); gx = np.linspace(-1.0, 1.0, ng); a_, b_ = np.meshgrid(gx, gx, indexing='ij')
    N, dN = m.shape27(np.c_[a_.ravel(), b_.ravel(), -np.ones(ng * ng)])
    out = dict(d_geo=0.0, dev_out=-np.inf, dev_in=np.inf, cos_min=np.inf)
    for i0 in range(0, len(sk), chunk):
        Xs = G.XR[G.vnR[sk[i0:i0 + chunk]]]; x = np.matmul(N, Xs) - c                      # (e, q, 3): batched products (BLAS)
        n_ = np.cross(np.matmul(dN[:, :, 0], Xs), np.matmul(dN[:, :, 1], Xs))
        r = np.linalg.norm(x, axis=2); dev = r - BODY_R
        cs = np.abs(np.einsum('eqk,eqk->eq', x, n_)) / (r * np.linalg.norm(n_, axis=2))
        out['d_geo'] = max(out['d_geo'], float(np.abs(dev).max())); out['dev_out'] = max(out['dev_out'], float(dev.max()))
        out['dev_in'] = min(out['dev_in'], float(dev.min())); out['cos_min'] = min(out['cos_min'], float(cs.min()))
    nodes = np.unique(G.vnR[sk][:, [9 * i + 3 * j for i in range(3) for j in range(3)]])
    out.update(node_dev=float(np.abs(np.linalg.norm(G.XR[nodes] - c, axis=1) - BODY_R).max()), ng=int(ng), n_faces=int(len(sk)), R_exact=BODY_R)
    return out


def vout_supp(G, cells):
    M = G.M; vb = (lambda e: M.vol[e]) if getattr(M, 'kind', 'hex') == 'tet' else (lambda e: np.prod(M.hi[e] - M.lo[e]))   # r2t: tet volumes
    return float(sum(G.vout.get(e, 0.0) if G.status[e] == 1 else (vb(e) if G.status[e] == 0 else 0.0) for e in cells))


VISCOUS_FORMS = ('grad_dd', 'strain', 'grad')
_FORM = ['grad_dd']


def set_form(form='grad_dd'):
    """the viscous form that assemble, adjoint.kmat and the hold's scale (hold.dtab) use when their `form` keyword is left out:
    the process's arm, like geo.set_quad. 'grad_dd' (the build, for now; F0 10 Dec): grad u:grad v + div u div v, what every build
    through v0 assembled; its variational torque is the Newtonian one less 2 mu V_body (exactly correctable). 'strain' (the target
    operator): 2 mu eps(u):eps(v), H80's own element; not the default while the join under it under-resists rotation (the small
    rung's T-W about 6x low, eng84 10 Dec: INTERFACE, Known defects). 'grad': grad u:grad v alone (a measured arm: the grad-div
    coefficient 1 is an accident of the order, not a declared number). repro/r1b.py and repro/r1c.py select 'grad_dd' explicitly."""
    if form not in VISCOUS_FORMS:
        raise ValueError('form %r: one of %s' % (form, VISCOUS_FORMS))
    _FORM[0] = form; return form


def viscous(b, form=None):
    """calibrate's b, in its fit's order (L, DD, TG), to the coefficients (c_L, c_TG, c_DD) of grad u:grad v, (grad u)^T:grad v and
    div u div v. 'strain' puts the fit's TG on TG and its DD on DD; 'grad_dd' is the order v0 read b in, (L, TG, DD), so the fit's
    TG (1) went on DD and its DD (2e-16) on TG; 'grad' keeps L alone."""
    form = _FORM[0] if form is None else form
    if form == 'grad_dd':
        return b[0], b[1], b[2]
    if form == 'strain':
        return b[0], b[2], b[1]
    if form == 'grad':
        return b[0], 0.0, 0.0
    raise ValueError('form %r: one of %s' % (form, VISCOUS_FORMS))
