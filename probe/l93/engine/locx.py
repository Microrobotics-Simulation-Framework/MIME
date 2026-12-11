"""locx (ht85, wave 84 HT, the arm): the exact face test. Which side of a cell's faces (Q2 faces included) a point lies on, decided
with no Newton: the point's winding number about the cell's closed boundary, and about R's closed Q2 skin for the body.

The surface is a set of patches, each a polynomial map of degree <= 2 in each parameter on its rectangle (a Q2 face; a folded
outer cell's side halves; R's skin faces), plus flat triangles (the folded cell's top). Each patch is split into quarters until
the point lies outside every leaf's Bernstein box (the leaf lies in its net's convex hull; the box is inflated by the net's
rounding). Each leaf is then replaced by a fan from its centre through its boundary points, the points that finer neighbours place
on its edges included (found by midpoint keys, which are exact: every split is dyadic), so the polyhedral surface is closed.
The straight-line homotopy from each leaf to its fan stays in the leaf's hull, which does not hold the point, and agrees on shared
edges, so the polyhedral surface has the same winding number as the curved one. That number is the sum of the fans' solid angles
(van Oosterom and Strackee, exact to rounding) over 4 pi, an integer to rounding. A point that still lies in a leaf's box when
the leaf is at the rounding size is ON the surface (to rounding). Newton is used only after the face test, for xi inside a cell
the test has proven holds the point (engine.locate's verdict; a failure there stops)."""
import numpy as np
from . import locate as L
from .core import m

DEPTH = 44                 # declared: a leaf 2^-44 of its patch (about 6e-14 of it) is at the rounding size: the point is ON it
INT_TOL = 1e-6             # declared: the winding sum's distance from an integer that the arm accepts (rounding gives ~1e-13)
ON = 'on'
_T2 = L._T
# the cube's faces, outward: (fixed axis, value, u axis, v axis) with e_u x e_v outward
FACES = [(0, -1.0, 2, 1), (0, 1.0, 1, 2), (1, -1.0, 0, 2), (1, 1.0, 2, 0), (2, -1.0, 1, 0), (2, 1.0, 0, 1)]


def solid_angle(P, A, B, C):
    """signed solid angles of triangles (A, B, C) (n, 3) seen from P (3,)"""
    a = A - P; b = B - P; c = C - P; la = np.linalg.norm(a, axis=1); lb = np.linalg.norm(b, axis=1); lc = np.linalg.norm(c, axis=1)
    num = np.einsum('ij,ij->i', a, np.cross(b, c))
    den = la * lb * lc + np.einsum('ij,ij->i', a, b) * lc + np.einsum('ij,ij->i', a, c) * lb + np.einsum('ij,ij->i', b, c) * la
    return 2.0 * np.arctan2(num, den)


class Patch:
    """a polynomial patch of degree <= 2 in (u, v) on dom = (u0, u1, v0, v1): f(uv) -> x; key(u, v) a point's global key (shared
    with the neighbouring patch on a common edge); pos(keys, uv) the points' positions (canonical on shared edges)"""
    def __init__(self, f, dom, key, pos=None, sgn=1.0):
        self.f, self.dom, self.key, self.sgn = f, dom, key, sgn          # sgn: the map's orientation (det J's sign at the cell's centre)
        self.pos = pos if pos is not None else (lambda ks, uv: f(np.atleast_2d(uv)))


def _boxes(pa, lv):
    """Bernstein boxes (lo, hi) of leaves lv (n, 4) = (u0, u1, v0, v1) of patch pa"""
    u = np.stack([lv[:, 0], (lv[:, 0] + lv[:, 1]) / 2, lv[:, 1]], 1); v = np.stack([lv[:, 2], (lv[:, 2] + lv[:, 3]) / 2, lv[:, 3]], 1)
    uv = np.stack([np.repeat(u, 3, 1), np.tile(v, (1, 3))], 2).reshape(-1, 2)          # (n*9, 2), node (i, j) = 3 i + j
    X = pa.f(uv).reshape(-1, 3, 3, 3); B = np.einsum('ai,pijc->pajc', _T2, X); B = np.einsum('bj,pajc->pabc', _T2, B).reshape(-1, 9, 3)
    lo = B.min(1); hi = B.max(1); eps = np.finfo(float).eps
    p = 64 * eps * np.maximum(np.abs(lo), np.abs(hi)).max(1, keepdims=True)
    return lo - p, hi + p


def winding(P, patches, tris=None):
    """the winding number of the closed surface (patches + flat triangles tris (n, 3, 3)) about P: (w, status) with status
    'ok' (w an integer to INT_TOL), ON (P on the surface to rounding) or L.OPEN (the sum is not an integer: the surface is not
    closed or not consistent). Also the leaf count."""
    eps = np.finfo(float).eps; leaves = []
    for ip, pa in enumerate(patches):
        lv = np.array([pa.dom], float); d = 0
        while len(lv):
            lo, hi = _boxes(pa, lv); hit = ((P >= lo) & (P <= hi)).all(1)
            for x in lv[~hit]:
                leaves.append((ip, x))
            if not hit.any():
                break
            if d >= DEPTH:
                return 0, ON, len(leaves)
            h = lv[hit]; um = (h[:, 0] + h[:, 1]) / 2; vm = (h[:, 2] + h[:, 3]) / 2
            lv = np.concatenate([np.c_[h[:, 0], um, h[:, 2], vm], np.c_[um, h[:, 1], h[:, 2], vm], np.c_[h[:, 0], um, vm, h[:, 3]],
                                 np.c_[um, h[:, 1], vm, h[:, 3]]]); d += 1
    corners = set()
    for ip, x in leaves:
        pa = patches[ip]
        for (u, v) in ((x[0], x[2]), (x[1], x[2]), (x[1], x[3]), (x[0], x[3])):
            corners.add(pa.key(u, v))
    A, B, C, S = [], [], [], []

    def edge(pa, a, b, out):                                         # points strictly between a and b on the edge, in order
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        if pa.key(*mid) in corners:
            edge(pa, a, mid, out); out.append(mid); edge(pa, mid, b, out)
    for ip, x in leaves:
        pa = patches[ip]; cs = [(x[0], x[2]), (x[1], x[2]), (x[1], x[3]), (x[0], x[3])]; poly = []
        for e in range(4):
            poly.append(cs[e]); edge(pa, cs[e], cs[(e + 1) % 4], poly)
        uv = np.array(poly); Q = pa.pos([pa.key(*q) for q in poly], uv); c = pa.f(np.array([[(x[0] + x[1]) / 2, (x[2] + x[3]) / 2]]))[0]
        A.append(np.broadcast_to(c, Q.shape)); B.append(Q); C.append(np.roll(Q, -1, 0)); S.append(np.full(len(Q), pa.sgn))
    om = (np.concatenate(S) * solid_angle(P, np.concatenate(A), np.concatenate(B), np.concatenate(C))).sum() if A else 0.0
    if tris is not None and len(tris):
        for t in tris:                                                # P on a flat triangle (to rounding): ON
            n_ = np.cross(t[1] - t[0], t[2] - t[0]); nn = np.linalg.norm(n_); sc = np.abs(t).max() + np.abs(P).max()
            if abs(np.dot(P - t[0], n_)) <= 256 * eps * sc * nn:
                bb = [np.dot(np.cross(t[(k + 1) % 3] - t[k], P - t[k]), n_) for k in range(3)]
                if min(bb) >= -256 * eps * sc * nn * sc:
                    return 0, ON, len(leaves)
        om += solid_angle(P, tris[:, 0], tris[:, 1], tris[:, 2]).sum()
    w = om / (4 * np.pi); wi = int(np.rint(w))
    return (wi, 'ok', len(leaves)) if abs(w - wi) <= INT_TOL else (wi, L.OPEN, len(leaves))


# ------------------------------------------------------------------ R's cells and skin as patches
def cell_map(G, c):
    """the cell's map xi -> x: Q2, or the fold's (engine.fold) on an outer cell of a fold Geo"""
    Xs = G.XR[G.vnR[c]]
    if getattr(G, 'rim', 'q2') == 'fold' and getattr(G, 'folded', G.cl == G.Kf - 1)[c]:     # seam3d-h2: every folded cell, its own hats
        from . import fold as F
        return (lambda xi: np.einsum('pa,ak->pk', F.cell_hats(G, c, xi, F.tri_of(xi[:, 0], xi[:, 1]))[0], Xs)), True
    return (lambda xi: m.shape27(xi)[0] @ Xs), False


def _sgn(G, c):
    """the sign of det J at the cell's centre (R's cells come in both orientations: the winding number inside is that sign;
    each patch carries it, so a point inside any valid cell has winding number +1)"""
    Xs = G.XR[G.vnR[c]]; return float(np.sign(np.linalg.det(m.shape27(np.zeros((1, 3)))[1][0].T @ Xs)))


def cell_surface(G, c):
    """the cell's closed boundary, outward: 6 Q2 faces; a folded outer cell: its Q2 bottom, its sides in halves (the top's
    lattice splits each side at 0) and its top as the 8 flat triangles through the nine top nodes.
    seam3d-h2: an H2 cell (per-cell fold weights other than the standard outer cell's) is not ported to this arm: it stops"""
    f, folded = cell_map(G, c); pats = []; sg = _sgn(G, c)
    fw = getattr(G, 'foldw', None)
    if folded and fw is not None:
        from . import fold as F
        if not F.is_std(fw[0][c], fw[1][c]):
            raise NotImplementedError('locx (the exact arm): cell %d is an H2 cell (its bottom or its top below the rim kinks on the '
                                      'table diagonals); the patches are not ported (seam3d-h2): use the newton locate' % c)

    def mk(ax, val, ua, va, dom):
        def xi_of(uv):
            xi = np.empty((len(uv), 3)); xi[:, ax] = val; xi[:, ua] = uv[:, 0]; xi[:, va] = uv[:, 1]; return xi
        return Patch(lambda uv: f(xi_of(np.atleast_2d(uv))), dom, lambda u, v: tuple(xi_of(np.array([[u, v]]))[0]), sgn=sg)
    for ax, val, ua, va in FACES:
        if not folded:
            pats.append(mk(ax, val, ua, va, (-1.0, 1.0, -1.0, 1.0)))
        elif ax == 2 and val == -1.0:
            pats.append(mk(ax, val, ua, va, (-1.0, 1.0, -1.0, 1.0)))
        elif ax != 2:                                                 # a side: split along its lateral axis (u or v, the one not xi3)
            if ua != 2:
                pats += [mk(ax, val, ua, va, (-1.0, 0.0, -1.0, 1.0)), mk(ax, val, ua, va, (0.0, 1.0, -1.0, 1.0))]
            else:
                pats += [mk(ax, val, ua, va, (-1.0, 1.0, -1.0, 0.0)), mk(ax, val, ua, va, (-1.0, 1.0, 0.0, 1.0))]
    tris = None
    if folded:
        from . import fold as F
        Xs = G.XR[G.vnR[c]]; tris = np.array([[Xs[F.TOP[k][v]] for v in range(3)] for k in range(8)])
        o = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]); up = f(np.array([[0.0, 0.0, 1.0]]))[0] - f(np.array([[0.0, 0.0, 0.0]]))[0]
        flip = (o @ up) < 0; tris[flip] = tris[flip][:, ::-1]                # outward in x (the cell's +xi3 side): no sign needed
    return pats, tris


def skin_surface(G):
    """R's skin (the cl == 0 cells' xi3 = -1 faces), oriented out of the body (+xi3, (u, v) = (xi1, xi2)); keys: corner nodes by
    id, edge points by (end ids sorted, t from the lower id), interior points by (cell, u, v); edge positions from the edge's
    three nodes in canonical order (the same from both faces). Returns the patches and each edge's face count (2: closed)"""
    sk = np.nonzero(G.cl == 0)[0]; XR = G.XR; pats = []; ecount = {}; mids = {}
    EDG = ((0, 0, 2, 0), (2, 0, 2, 2), (2, 2, 0, 2), (0, 2, 0, 0))
    for c in sk:
        vn = G.vnR[c]
        for (i0, j0, i1, j1) in EDG:
            p_, q_ = int(vn[9 * i0 + 3 * j0]), int(vn[9 * i1 + 3 * j1]); e = (min(p_, q_), max(p_, q_))
            mids[e] = int(vn[9 * ((i0 + i1) // 2) + 3 * ((j0 + j1) // 2)]); ecount[e] = ecount.get(e, 0) + 1

    def pos(ks, uv, f):
        out = f(uv).copy()
        for r, k in enumerate(ks):
            if k[0] == 'n':
                out[r] = XR[k[1]]
            elif k[0] == 'e':
                a, b, t = k[1], k[2], k[3]
                out[r] = XR[a] * (t * (t - 1) / 2) + XR[mids[(a, b)]] * (1 - t * t) + XR[b] * (t * (t + 1) / 2)
        return out
    for c in sk:
        vn = G.vnR[c]; Xs = XR[vn]
        nd = (lambda i, j, vn=vn: int(vn[9 * i + 3 * j]))                # the skin node (xi1 index i, xi2 index j, xi3 = -1)
        f = (lambda uv, Xs=Xs: m.shape27(np.c_[np.atleast_2d(uv), -np.ones(len(np.atleast_2d(uv)))])[0] @ Xs)

        def key(u, v, c=c, nd=nd):
            iu = {-1.0: 0, 1.0: 2}.get(u); iv = {-1.0: 0, 1.0: 2}.get(v)
            if iu is not None and iv is not None:
                return ('n', nd(iu, iv))
            if iu is not None or iv is not None:                     # on an edge: u fixed (t = v) or v fixed (t = u)
                a, b, t = ((nd(iu, 0), nd(iu, 2), v) if iu is not None else (nd(0, iv), nd(2, iv), u))
                return ('e', a, b, t) if a < b else ('e', b, a, -t)
            return ('f', int(c), u, v)
        pats.append(Patch(f, (-1.0, 1.0, -1.0, 1.0), key, (lambda ks, uv, f=f: pos(ks, uv, f)), sgn=_sgn(G, c)))
    return pats, ecount


# ------------------------------------------------------------------ the arm's locate and body test
def rlocate_exact(G, P, k=48):
    """the arm's R locate: candidates as hold.rlocate (box, the k nearest by centre first, then the rest); each candidate's
    winding number decides in / on / out with no Newton; the first in or on candidate is the cell, and Newton (engine.locate)
    gives xi there (a failure stops: open). Returns cell, xi, res, V (as hold.rlocate's, plus the containing cells per point)"""
    from scipy.spatial import cKDTree
    from .hold import rbox, newton_q2, vrec
    n = len(P); cell = -np.ones(n, int); xi = np.zeros((n, 3)); res = np.full(n, np.inf); T = L.Tally(n)
    contain = [[] for _ in range(n)]; won = np.zeros(n, int); nleaf = []
    if not n:
        V = vrec(T, cell); V.update(contain=contain); return cell, xi, res, V
    lo, hi = rbox(G); cen = G.XR[G.vnR[:, 13]]; nc = len(G.fc)
    _, nb = cKDTree(cen).query(P, k=min(k, nc)); nb = np.asarray(nb).reshape(n, -1)
    ib = L.in_box(lo, hi, P)
    for i in range(n):
        first = [c for c in nb[i] if ib[i, c]]; rest = np.setdiff1d(np.nonzero(ib[i])[0], nb[i])
        order = first + list(rest[np.argsort(np.linalg.norm(cen[rest] - P[i], axis=1), kind='stable')])
        for c in order:
            pats, tris = cell_surface(G, c); w, st, nl = winding(P[i], pats, tris); nleaf.append(nl); T.tried[i] += 1
            if st == ON or (st == 'ok' and w == 1):
                contain[i].append(int(c)); won[i] += st == ON
            elif st == L.OPEN or w != 0:
                T.nopen[i] += 1; T.ocell[i] = c if T.ocell[i] < 0 else T.ocell[i]
        if contain[i]:
            c = contain[i][0]; _, folded = cell_map(G, c)
            Xs = G.XR[G.vnR[c]]
            if folded:
                from .fold import newton_fold, rescue_fold, point_w
                wc = point_w(G, np.array([c]))                        # seam3d-h2: the cell's own fold weights (None: the standard cell)
                x_, rs, okk, nop, nit, fl = newton_fold(Xs[None], P[[i]], w=wc); cv = okk
                if not cv[0]:                                         # the face test says it is here: restart until Newton says so too
                    st, x1, r1, n1, f1 = rescue_fold(Xs, P[i], w=None if wc is None else (wc[0][0], wc[1][0])); T.rescued[st] += 1
                    if st == L.IN:
                        cv[0] = True; x_[0] = x1; rs[0] = r1; nit[0] = n1; fl[0] = f1
            else:
                x_, rs, cv, nit, dead, fl = newton_q2(Xs[None], P[[i]]); cv = cv & (np.abs(x_).max(1) <= 1 + L.TIE)
                if not cv[0]:
                    st, x1, r1, n1, f1 = L.rescue(m.shape27, Xs, P[i], L.bern27(Xs[None])[0].reshape(3, 3, 3, 3), lambda z: np.abs(z).max() <= 1 + L.TIE)
                    T.rescued[st] += 1
                    if st == L.IN:
                        cv[0] = True; x_[0] = x1; rs[0] = r1; nit[0] = n1; fl[0] = f1
            T.nit.append(nit[cv]); T.ratio.append(rs[cv] / np.maximum(fl[cv], np.finfo(float).tiny))
            if cv[0]:
                cell[i] = c; xi[i] = x_[0]; res[i] = rs[0]
            else:
                T.nopen[i] += 1; T.ocell[i] = c; T.ores[i] = rs[0]
    V = vrec(T, cell); V.update(contain=contain, n_on=int((won > 0).sum()), n_multi=int(sum(len(cc) > 1 for cc in contain)),
                                leaves_max=int(max(nleaf)) if nleaf else 0, leaves_med=float(np.median(nleaf)) if nleaf else 0.0)
    return cell, xi, res, V


def inside_skin_exact(G, P):
    """the arm's body test: P's winding number about R's closed Q2 skin (oriented out of the body) is 1, or P is on it.
    Returns inside and V (verdict in / out / open; open when the skin is not closed or the sum is not an integer)"""
    from .hold import vrec
    n = len(P); T = L.Tally(n); out = np.zeros(n, bool); cell = -np.ones(n, int)
    pats, ec = skin_surface(G); closed = all(v == 2 for v in ec.values()); ws = []
    for i in range(n):
        T.tried[i] += 1
        if not closed:
            T.nopen[i] += 1; continue
        w, st, nl = winding(P[i], pats); ws.append(float(w))
        if st == ON or (st == 'ok' and w == 1):
            out[i] = True; cell[i] = 0
        elif st == L.OPEN or w != 0:
            T.nopen[i] += 1
    V = vrec(T, cell); V.update(skin_closed=bool(closed), n_skin_faces=len(pats), n_skin_edges=len(ec))
    return out, V
