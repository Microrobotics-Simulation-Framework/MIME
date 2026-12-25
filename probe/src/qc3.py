"""Cut a closed body of quadratic triangles by the unit lattice.  Own code (seat cv2att).

Every number of every cell is a sum over REGIONS of the patches' parameter triangles:
along v at a fixed u the break points (roots of coordinate = level) are sorted and each
interval between neighbours is given to ONE cell.  Modes say who decides that cell:
  reg     the interval's own mid point, half-open cells (k, k+1]          (region rule)
  regF    the same with cells [k, k+1)                                      (the mirrored shift)
  arc     as reg, but the numbers are differences of ONE number a curve point
  curveD  the lower break point, moved into the interval by Taylor signs   (owner rule)
  curveF  the lower break point, floor                                     (control)
  curveC  the lower break point, ceil - 1                                  (control)
Inner integral: 4 Gauss points (exact, degree 7).  Outer: Gauss in a cosine variable
between all events (edge cuts, turning points, crossings of two cut curves).
"""
import numpy as np

RT = 1e-12
RNG = np.random.default_rng(5)
STABLE = True   # False: the first form (library roots for every event), kept as the control
G3 = (np.array([-np.sqrt(0.6), 0.0, np.sqrt(0.6)]) + 1) / 2
W3 = np.array([5.0, 8.0, 5.0]) / 18
_x4, _w4 = np.polynomial.legendre.leggauss(4)
G4 = (_x4 + 1) / 2
W4 = _w4 / 2


def _quad(p):
    """roots of a x^2 + b x + c by the form that loses no digits when a is tiny (a cut of parabola kind)."""
    a, b, c = p
    if a == 0 and b == 0:
        return []
    disc = b * b - 4 * a * c
    if disc < 0:
        if a == 0:
            return []
        return [complex(-b / (2 * a), np.sqrt(-disc) / (2 * a)), complex(-b / (2 * a), -np.sqrt(-disc) / (2 * a))]
    q = -(b + np.copysign(np.sqrt(disc), b)) / 2
    out = []
    if a != 0:
        out.append(complex(q / a))
    if q != 0:
        out.append(complex(c / q))
    return [z for z in out if np.isfinite(z.real)]


def _rr(p):
    """real parts of all roots of a polynomial (highest power first); no tolerance."""
    p = np.asarray(p, float)
    nz = np.nonzero(p)[0]
    if len(nz) == 0 or nz[0] == len(p) - 1:
        return []
    if STABLE and len(p) == 3:
        return [z.real for z in _quad(p) if 0.0 < z.real < 1.0]
    r = np.roots(p[nz[0]:]).real
    if STABLE:
        dp = np.polyder(p)
        for _ in range(3):
            with np.errstate(all="ignore"):
                r2 = r - np.polyval(p, r) / np.polyval(dp, r)
            r = np.where(np.isfinite(r2), r2, r)
    return [x for x in r if 0.0 < x < 1.0]


def _all(p):
    if STABLE and len(p) == 3:
        return _quad(p)
    p = np.asarray(p, float)
    nz = np.nonzero(p)[0]
    if len(nz) == 0 or nz[0] == len(p) - 1:
        return []
    return list(np.roots(p[nz[0]:]))


def _grade(ev, Z):
    """halve every interval until each turning point of a cut curve (a branch point of the
    root in u, real or complex) is no nearer to it than its own length; a branch point AT an
    end is left to the cosine variable.  Ends when the mid point is no new number."""
    out = [ev[0]]
    stack = [(ev[i], ev[i + 1]) for i in range(len(ev) - 2, -1, -1)]
    while stack:
        a, b = stack.pop()
        re = np.minimum(np.maximum(Z.real, a), b)
        dist = np.abs(Z - re)
        dist = dist[~((Z.imag == 0) & ((Z.real == a) | (Z.real == b)))]
        m = (a + b) / 2
        if len(dist) and dist.min() < (b - a) and a < m < b:
            stack.append((m, b))
            stack.append((a, m))
        else:
            out.append(b)
    return out


def monomials(P6):
    """P6: (6,3) nodes c0,c1,c2,m01,m12,m20.  rho = r - c0 = a u + b v + c u^2 + d uv + e v^2."""
    D = P6[1:] - P6[0]
    D1, D2, D3, D4, D5 = D
    return 4 * D3 - D1, 4 * D5 - D2, 2 * D1 - 4 * D3, 4 * (D4 - D3 - D5), 2 * D2 - 4 * D5, D


def cut(nodes, tris, n=16, mode="reg", stats=None, box=None, local=False):
    """returns (W, area, origin): W[ix,iy,iz,f,c] = integral of f N_c over the wall in the cell,
    f in (1,x,y,z); cell (ix,iy,iz)+origin is the half-open cube (k, k+1]^3."""
    lo = np.floor(nodes.min(0)).astype(int) - 3
    hi = np.ceil(nodes.max(0)).astype(int) + 3
    if box is not None:
        lo, hi = box
    shape = tuple(hi - lo)
    W = np.zeros(shape + (10, 3))
    AR = np.zeros(shape)
    xs, ws = np.polynomial.legendre.leggauss(n)
    s = (xs + 1) / 2
    cu = (1 - np.cos(np.pi * s)) / 2
    cw = ws / 2 * np.pi * np.sin(np.pi * s) / 2
    npts = 0
    nsub = 0
    for t in tris:
        P6 = nodes[t]
        P0 = P6[0]
        a, b, c, d, e, D = monomials(P6)
        # Bezier hull of each coordinate, relative to the first corner
        hull = np.array([0 * D[0], D[0], D[1], 2 * D[2] - D[0] / 2, 2 * D[3] - (D[0] + D[1]) / 2, 2 * D[4] - D[1] / 2])
        cmin = hull.min(0) + P0
        cmax = hull.max(0) + P0
        curves = []
        for co in range(3):
            for k in range(int(np.ceil(cmin[co])), int(np.floor(cmax[co])) + 1):
                lam = k - P0[co]
                curves.append((co, k, e[co], b[co], d[co], -lam, a[co], c[co]))
        ev = [0.0, 1.0]
        sing = []
        for (co, k, A, B0, B1, C0, C1, C2) in curves:
            ev += _rr([C2, C1, C0])
            ev += _rr([A - B1 + C2, -2 * A + B1 - B0 + C1, A + B0 + C0])
            dq = [B1 * B1 - 4 * A * C2, 2 * B0 * B1 - 4 * A * C1, B0 * B0 - 4 * A * C0]
            ev += _rr(dq)
            ev += _rr(np.polyder(np.array(dq)))
            sing += _all(dq)
        for i1 in range(len(curves)):
            for i2 in range(i1 + 1, len(curves)):
                c1, c2 = curves[i1], curves[i2]
                if c1[0] == c2[0]:
                    continue
                A, Bp, Cp = c1[2], np.array([c1[4], c1[3]]), np.array([c1[7], c1[6], c1[5]])
                A2, Bq, Cq = c2[2], np.array([c2[4], c2[3]]), np.array([c2[7], c2[6], c2[5]])
                t1 = A * Cq - A2 * Cp
                res = np.polysub(np.polymul(t1, t1), np.polymul(A * Bq - A2 * Bp, np.polysub(np.polymul(Bp, Cq), np.polymul(Bq, Cp))))
                ev += _rr(res)
                ev += _rr(np.polyder(res))
                # the same crossing when both cuts are straight in v (flat or ruled patches)
                ev += _rr(np.polysub(np.polymul(Bp, Cq), np.polymul(Bq, Cp)))
        ev = np.unique(ev)
        if sing:
            ev = np.array(_grade(list(ev), np.array(sing)))
        h = np.diff(ev)
        U = (ev[:-1, None] + h[:, None] * cu[None, :]).ravel()
        WU = (h[:, None] * cw[None, :]).ravel()
        nsub += len(h)
        N_ = len(U)
        top = 1 - U
        L = len(curves)
        bp = np.zeros((N_, 2 * L + 2))
        own = np.full((N_, 2 * L + 2), -1)
        bp[:, -1] = top
        with np.errstate(all="ignore"):
            for j, (co, k, A, B0, B1, C0, C1, C2) in enumerate(curves):
                B = B0 + B1 * U
                C = C0 + (C1 + C2 * U) * U
                disc = B * B - 4 * A * C
                sq = np.sqrt(np.where(disc > 0, disc, 0.0))
                q = -(B + np.copysign(sq, B)) / 2
                for m, v in enumerate((q / A, C / q)):
                    if mode in ("reg", "regF", "regS", "arc", "rand"):
                        ok = np.isfinite(v) & (disc >= 0)
                        v = np.where(ok, v, 0.0)
                        v = np.minimum(np.maximum(v, 0.0), top)
                    else:
                        if mode == "curveD":
                            ok = np.isfinite(v) & (disc >= 0) & (v >= 0) & (v <= top)
                        else:
                            ok = np.isfinite(v) & (disc >= 0) & (v > 0) & (v < top)
                        v = np.where(ok, v, 0.0)
                        own[:, 1 + 2 * j + m] = np.where(ok, j, -1)
                    bp[:, 1 + 2 * j + m] = v
        order = np.argsort(bp, axis=1, kind="stable")
        bp = np.take_along_axis(bp, order, 1)
        own = np.take_along_axis(own, order, 1)
        vlo = bp[:, :-1]
        wid = bp[:, 1:] - vlo
        Uc = U[:, None]

        def rho(u, v):
            return (a * u[..., None] + b * v[..., None] + c * (u * u)[..., None] + d * (u * v)[..., None] + e * (v * v)[..., None])

        if mode in ("reg", "regF", "regS", "arc", "rand"):
            X = P0 + rho(Uc + 0 * vlo, vlo + wid / 2)
            idx = np.ceil(X).astype(int) - 1 if mode != "regF" else np.floor(X).astype(int)
            if mode == "regS":      # a region lying in a level goes to the side its normal points to
                um, vm = Uc + 0 * vlo, vlo + wid / 2
                nm = np.cross(a + 2 * c * um[..., None] + d * vm[..., None], b + d * um[..., None] + 2 * e * vm[..., None])
                idx = np.where(X == np.round(X), np.where(nm > 0, np.round(X).astype(int), np.round(X).astype(int) - 1), idx)
            if mode == "rand":      # test only: within RT of a level the side is drawn at random
                k_ = np.round(X)
                idx = np.where(abs(X - k_) < RT, k_.astype(int) - RNG.integers(0, 2, X.shape), idx)
        else:
            uu = Uc + 0 * vlo
            X = P0 + rho(uu, vlo)
            if mode == "curveF":
                idx = np.floor(X).astype(int)
            elif mode == "curveC":
                idx = np.ceil(X).astype(int) - 1
            else:
                # first and second derivative along v at the break point
                d1 = b + d * uu[..., None] + 2 * e * vlo[..., None]
                up = (d1 > 0) | ((d1 == 0) & (e > 0))
                isint = X == np.round(X)
                idx = np.where(isint, np.round(X).astype(int) - 1 + up, np.ceil(X).astype(int) - 1)
            if mode != "curveC" or True:
                # the break point's own coordinate sits on its level by definition
                for j, (co, k, A, B0, B1, C0, C1, C2) in enumerate(curves):
                    m = own[:, :-1] == j
                    if not m.any():
                        continue
                    d1 = B0 + B1 * uu + 2 * A * vlo
                    if mode == "curveD":
                        upj = (d1 > 0) | ((d1 == 0) & (A > 0))
                    else:
                        upj = d1 > 0
                    idx[..., co] = np.where(m, k - 1 + upj, idx[..., co])
        # inner Gauss: over each region ("reg"), or from v = 0 to each break point ("arc":
        # one number a curve point, used by the region below it with +, by the one above with -)
        def inner(v0, w):
            v = v0[:, :, None] + w[:, :, None] * G4
            u3 = Uc[:, :, None] + 0 * v
            R = P0 + rho(u3, v) - (idx[:, :, None, :] if local else 0)
            ru = a + 2 * c * u3[..., None] + d * v[..., None]
            rv = b + d * u3[..., None] + 2 * e * v[..., None]
            Nn = np.cross(ru, rv)
            wq = w[:, :, None] * W4
            x_, y_, z_ = R[..., 0], R[..., 1], R[..., 2]
            F = np.stack([1 + 0 * x_, x_, y_, z_, x_ * x_, y_ * y_, z_ * z_, x_ * y_, y_ * z_, z_ * x_], -1)
            return ((F[..., :, None] * Nn[..., None, :]) * wq[..., None, None]).sum(2), (np.linalg.norm(Nn, axis=-1) * wq).sum(2)
        if mode == "arc":
            I, _a = inner(0 * bp, bp)
            con = I[:, 1:] - I[:, :-1]
            ar = inner(vlo, wid)[1]
        else:
            con, ar = inner(vlo, wid)
        con = con * WU[:, None, None, None]
        ar = ar * WU[:, None]
        nact = int(((bp[:, 1:-1] > 0) & (bp[:, 1:-1] < top[:, None])).sum()) + N_
        ii = idx - lo
        np.add.at(W, (ii[..., 0].ravel(), ii[..., 1].ravel(), ii[..., 2].ravel()), con.reshape(-1, 10, 3))
        np.add.at(AR, (ii[..., 0].ravel(), ii[..., 1].ravel(), ii[..., 2].ravel()), ar.ravel())
        npts += nact
    if stats is not None:
        stats["points"] = npts
        stats["subints"] = nsub
    return W, AR, lo


def pieces(W, lo, local=False):
    """from the wall numbers: dry top faces, three volumes a cell, column sums."""
    out = {}
    V = []
    dry = []
    col = 0.0
    for c in range(3):
        w1 = W[..., 0, c]
        above = np.flip(np.cumsum(np.flip(w1, c), c), c) - w1
        dry.append(above)
        col = max(col, np.abs(w1.sum(c)).max())
        k = (np.arange(W.shape[c]) + lo[c]).reshape([-1 if i == c else 1 for i in range(3)])
        V.append(W[..., c + 1, c] - (0 if local else k) * w1 + above)
    out["V3"] = np.array(V)
    out["V"] = np.mean(V, 0)
    out["dry"] = np.array(dry)
    out["col"] = col
    out["spread"] = float((np.max(V, 0) - np.min(V, 0)).max())
    return out


# index of the product x_a x_c in W's second to last axis
PR = {(0, 0): 4, (1, 1): 5, (2, 2): 6, (0, 1): 7, (1, 0): 7, (1, 2): 8, (2, 1): 8, (0, 2): 9, (2, 0): 9}


def moments(W, lo):
    """integral of x_a over each cell's body part, three ways (from the wall numbers along c = x, y, z)."""
    M = np.zeros((3, 3) + W.shape[:3])
    for c in range(3):
        k = (np.arange(W.shape[c]) + lo[c]).reshape([-1 if i == c else 1 for i in range(3)])
        for a in range(3):
            if a != c:
                w = W[..., a + 1, c]
                ab = np.flip(np.cumsum(np.flip(w, c), c), c) - w
                M[c, a] = W[..., PR[a, c], c] - k * w + ab
            else:
                w = W[..., 0, c]
                ab = np.flip(np.cumsum(np.flip(w, c), c), c) - w
                M[c, a] = (W[..., PR[a, a], c] - k * k * w) / 2 + ab * (2 * k + 1) / 2
    return M.mean(0), float((M.max(0) - M.min(0)).max())
