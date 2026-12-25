"""2-D cut-cell Stokes model with a nested (cluster by cluster) direct elimination.

Unit box, n x n lattice, Q2 lattice functions times a weight that vanishes on a tilted
wall line and on a disc.  Rows 1, x, y on the wet part of each cell.  Backward-Euler Stokes.
The saddle system is eliminated without pivoting in the order given by the quadtree of cells.
"""
import sys, json, math
from fractions import Fraction
import numpy as np
import scipy.linalg

GL = {}
def gauss(ng):
    if ng not in GL:
        x, w = np.polynomial.legendre.leggauss(ng)
        GL[ng] = (0.5 * (x + 1.0), 0.5 * w)
    return GL[ng]

C1 = np.array([[1, -3, 2], [0, 4, -4], [0, -1, 2]])   # Lagrange (nodes 0, 1/2, 1) in monomials
TN = np.kron(C1, C1)                                   # nodal (p,q) -> monomial (a,b), index 3p+q / 3a+b


class Geo:
    def __init__(s, n, lam, gap, R=0.2, slope=0.5, fx=0.47, two=False, side=False):
        s.n = n; s.h = 1.0 / n; s.lam = lam; s.l = lam * s.h
        s.iv = n // 2; s.jv = 3 * n // 8               # the vertex V = (0.5, 0.375)
        nn = math.hypot(slope, 1.0)
        s.nx = -slope / nn; s.ny = 1.0 / nn
        s.R = R
        fy = 0.375 + (fx - 0.5) * slope
        s.cx = fx + (R + gap) * s.nx; s.cy = fy + (R + gap) * s.ny
        s.U = (-s.nx, -s.ny)                            # disc pushed at the wall
        if two:                                         # disc with the same gap to the tilted wall and to the box's top
            s.R = 0.65 / (1.0 + nn) - gap; s.cx = 0.45; s.cy = 1.0 - s.R - gap
        if side:
            s.U = (1.0, 0.0)

    def d1corner(s, i, j):                              # signed distance of lattice vertex (i,j) to the wall
        return s.nx * ((i - s.iv) * s.h) + s.ny * ((j - s.jv) * s.h) + s.l * s.ny


def clip(geo, i, j, oi, oj):
    """Wet polygon of cell (i,j) above the wall, coordinates relative to corner (oi,oj)."""
    h = geo.h
    cs = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
    P = [np.array([(a - oi) * h, (b - oj) * h]) for a, b in cs]
    d = [geo.d1corner(a, b) for a, b in cs]
    out = []
    for k in range(4):
        a, b = k, (k + 1) % 4
        if d[a] > 0:
            out.append(P[a])
        if (d[a] > 0) != (d[b] > 0):
            if abs(d[a]) <= abs(d[b]):
                t = d[a] / (d[a] - d[b]); out.append(P[a] + t * (P[b] - P[a]))
            else:
                t = d[b] / (d[b] - d[a]); out.append(P[b] + t * (P[a] - P[b]))
    return out


def tri_quad(A, B, C, ng=8):
    u, wu = gauss(ng)
    uu, vv = np.meshgrid(u, u, indexing="ij")
    ww = np.outer(wu, wu) * uu
    e1 = B - A; e2 = C - B
    ar2 = abs(e1[0] * e2[1] - e1[1] * e2[0])
    x = A[0] + uu * e1[0] + uu * vv * e2[0]
    y = A[1] + uu * e1[1] + uu * vv * e2[1]
    return np.stack([x.ravel(), y.ravel()], 1), (ww * ar2).ravel()


def poly_yrange(P, x):
    ys = []
    m = len(P)
    for k in range(m):
        a = P[k]; b = P[(k + 1) % m]
        if (a[0] - x) * (b[0] - x) <= 0 and a[0] != b[0]:
            t = (x - a[0]) / (b[0] - a[0]); ys.append(a[1] + t * (b[1] - a[1]))
    return min(ys), max(ys)


def disc_quad(P, c, R, ng=10):
    """Quadrature on polygon P minus the disc (centre c in P's frame), by slabs in x."""
    xs = [p[0] for p in P]
    xa, xb = min(xs), max(xs)
    br = set(xs)
    sing = []
    for e in (c[0] - R, c[0] + R):
        if xa < e < xb:
            br.add(e); sing.append(e)
    m = len(P)
    for k in range(m):
        a = P[k]; b = P[(k + 1) % m]
        dv = b - a; f = a - c
        qa = dv @ dv; qb = 2 * (f @ dv); qc = f @ f - R * R
        disc = qb * qb - 4 * qa * qc
        if disc > 0:
            for sg in (-1, 1):
                t = (-qb + sg * math.sqrt(disc)) / (2 * qa)
                if 0 < t < 1:
                    br.add(a[0] + t * dv[0])
    br = sorted(br)
    g, wg = gauss(ng)
    pts = []; wts = []
    for k in range(len(br) - 1):
        a, b = br[k], br[k + 1]
        if b - a <= 1e-15 * max(1.0, abs(b)):
            continue
        if a in sing:
            xq = a + (b - a) * g * g; wq = (b - a) * 2 * g * wg
        elif b in sing:
            xq = b - (b - a) * g * g; wq = (b - a) * 2 * g * wg
        else:
            xq = a + (b - a) * g; wq = (b - a) * wg
        for x, wx in zip(xq, wq):
            lo, hi = poly_yrange(P, x)
            iv = [(lo, hi)]
            r2 = R * R - (x - c[0]) ** 2
            if r2 > 0:
                sq = math.sqrt(r2); dl, dh = c[1] - sq, c[1] + sq
                iv = []
                if dl > lo: iv.append((lo, min(dl, hi)))
                if dh < hi: iv.append((max(dh, lo), hi))
            for (y0, y1) in iv:
                if y1 > y0:
                    pts.append(np.stack([np.full(ng, x), y0 + (y1 - y0) * g], 1))
                    wts.append(wx * (y1 - y0) * wg)
    if not pts:
        return np.zeros((0, 2)), np.zeros(0)
    return np.concatenate(pts), np.concatenate(wts)


def cell_quad_at(geo, i, j, oi, oj):
    h = geo.h
    P = clip(geo, i, j, oi, oj)
    if len(P) < 3:
        return None
    c = np.array([geo.cx - oi * h, geo.cy - oj * h])
    inside = [np.hypot(*(p - c)) < geo.R for p in P]
    cross = False
    m = len(P)
    for k in range(m):
        a = P[k]; b = P[(k + 1) % m]; dv = b - a; f = a - c
        qa = dv @ dv
        if qa == 0: continue
        t = min(1.0, max(0.0, -(f @ dv) / qa))
        if np.hypot(*(f + t * dv)) < geo.R: cross = True
    if all(inside):
        return None
    if cross or any(inside):
        pts, wts = disc_quad(P, c, geo.R)
    else:
        pp = []; ww = []
        for k in range(1, m - 1):
            p_, w_ = tri_quad(P[0], P[k], P[k + 1]); pp.append(p_); ww.append(w_)
        pts = np.concatenate(pp); wts = np.concatenate(ww)
    if len(wts) == 0 or wts.sum() <= 0:
        return None
    sx = 1 if oi == i else -1; sy = 1 if oj == j else -1
    return dict(oi=oi, oj=oj, sx=sx, sy=sy, pts=pts, wts=wts)


def cell_quad(geo, i, j, corner="wet"):
    """Returns None (dry) or dict: corner (oi,oj), points relative to it, weights.
    The corner is the lattice corner nearest the centroid of the wet part (corner='wet')."""
    h = geo.h
    q = cell_quad_at(geo, i, j, i, j)
    if q is None:
        return None
    if corner == "wet":
        cen = (q["wts"] @ q["pts"]) / q["wts"].sum()
    else:
        cen = np.mean(clip(geo, i, j, i, j), 0)
    oi = i + (1 if cen[0] > 0.5 * h else 0); oj = j + (1 if cen[1] > 0.5 * h else 0)
    if (oi, oj) == (i, j):
        return q
    return cell_quad_at(geo, i, j, oi, oj)


def echelon(To, order):
    """Exact row echelon of integer matrix To (rows = functions) with monomial columns taken in 'order'."""
    M = [[Fraction(int(v)) for v in row] for row in To]
    r = 0
    for cidx in order:
        if r >= len(M): break
        pr = next((k for k in range(r, len(M)) if M[k][cidx] != 0), None)
        if pr is None: continue
        M[r], M[pr] = M[pr], M[r]
        for k in range(r + 1, len(M)):
            if M[k][cidx] != 0:
                f = M[k][cidx] / M[r][cidx]
                M[k] = [a - f * b for a, b in zip(M[k], M[r])]
        r += 1
    return np.array([[float(v) for v in row] for row in M])


def build(geo, sigma=3.5e4, mu=1.0, writing="own", plant=None, kap=None):
    n, h = geo.n, geo.h
    cells = {}
    for i in range(n):
        for j in range(n):
            q = cell_quad(geo, i, j, corner=("wall" if writing == "v1" else "wet"))
            if q is not None:
                cells[(i, j)] = q
    # which wet cells touch each lattice node (2n+1 nodes a side)
    touch = {}
    for (i, j), q in cells.items():
        for p in range(3):
            for r in range(3):
                gi = 2 * q["oi"] + q["sx"] * p; gj = 2 * q["oj"] + q["sy"] * r
                if 0 < gi < 2 * n and 0 < gj < 2 * n:
                    touch.setdefault((gi, gj), []).append((i, j))
    dofs = []          # (kind, key, comp, cells)
    index = {}
    for nd, cl in touch.items():
        if len(cl) > 1:
            for comp in (0, 1):
                index[("s", nd, comp)] = len(dofs); dofs.append(("s", nd, comp, tuple(cl)))
    rows = []
    elems = []
    Egg = 0.0
    Ux, Uy = geo.U
    for (i, j), q in cells.items():
        d = q["pts"]; W = q["wts"]; sx, sy = q["sx"], q["sy"]
        xi0 = sx * d[:, 0] / h; et0 = sy * d[:, 1] / h
        x0 = float(xi0.min()) if writing != "v1" else 0.0; y0 = float(et0.min()) if writing != "v1" else 0.0
        xi = xi0 - x0; et = et0 - y0                          # coordinates in the wet part's own box
        X = q["oi"] * h + d[:, 0]; Y = q["oj"] * h + d[:, 1]
        w1 = geo.nx * d[:, 0] + geo.ny * d[:, 1] + geo.d1corner(q["oi"], q["oj"])
        rx = X - geo.cx; ry = Y - geo.cy
        w2 = (rx * rx + ry * ry - geo.R ** 2) / (2 * geo.R)
        w2x = rx / geo.R; w2y = ry / geo.R
        w = w1 * w2; wx = geo.nx * w2 + w1 * w2x; wy = geo.ny * w2 + w1 * w2y
        px = [np.ones_like(xi), xi, xi * xi]; pe = [np.ones_like(et), et, et * et]
        dx_ = [np.zeros_like(xi), np.ones_like(xi), 2 * xi]; de_ = [np.zeros_like(et), np.ones_like(et), 2 * et]
        M = np.stack([px[a] * pe[b] for a in range(3) for b in range(3)], 1)
        Mx = np.stack([dx_[a] * pe[b] * (sx / h) for a in range(3) for b in range(3)], 1)
        My = np.stack([px[a] * de_[b] * (sy / h) for a in range(3) for b in range(3)], 1)
        F = w[:, None] * M; Fx = wx[:, None] * M + w[:, None] * Mx; Fy = wy[:, None] * M + w[:, None] * My
        WF = W[:, None] * F; WFx = W[:, None] * Fx; WFy = W[:, None] * Fy
        mass = sigma * (F.T @ WF)
        K = np.zeros((18, 18))
        K[:9, :9] = mass + mu * (2 * Fx.T @ WFx + Fy.T @ WFy)
        K[9:, 9:] = mass + mu * (2 * Fy.T @ WFy + Fx.T @ WFx)
        K[:9, 9:] = mu * (Fy.T @ WFx); K[9:, :9] = K[:9, 9:].T
        # lift: disc velocity times g = a / (a + w2), a = w1 * box bubble
        bb = 16 * X * (1 - X) * Y * (1 - Y)
        bbx = 16 * (1 - 2 * X) * Y * (1 - Y); bby = 16 * X * (1 - X) * (1 - 2 * Y)
        a = w1 * bb; ax = geo.nx * bb + w1 * bbx; ay = geo.ny * bb + w1 * bby
        den = a + w2
        g = a / den; gx = (ax * w2 - a * w2x) / den ** 2; gy = (ay * w2 - a * w2y) / den ** 2
        sh = Ux * gy + Uy * gx
        r = np.concatenate([sigma * Ux * (WF.T @ g) + mu * (2 * Ux * (WFx.T @ gx) + WFy.T @ sh),
                            sigma * Uy * (WF.T @ g) + mu * (2 * Uy * (WFy.T @ gy) + WFx.T @ sh)])
        Egg += float(W @ (sigma * (Ux * Ux + Uy * Uy) * g * g + mu * (2 * (Ux * gx) ** 2 + 2 * (Uy * gy) ** 2 + sh * sh)))
        # rows 1, x, y about the wet part's centroid, scaled by its box
        bx = np.max(np.abs(xi)); by = np.max(np.abs(et))
        A = W.sum(); xc = (W @ xi) / A; yc = (W @ et) / A
        Q = np.stack([np.ones_like(xi), (xi - xc) / bx, (et - yc) / by], 1)
        def lag(z):                                            # Lagrange functions about z, in powers of (xi - z)
            return np.array([[(1 - z) * (1 - 2 * z), 4 * z - 3, 2.0], [4 * z * (1 - z), 4 - 8 * z, -4.0], [z * (2 * z - 1), 4 * z - 1, 2.0]])
        TNs = np.kron(lag(x0), lag(y0))
        Bv = np.concatenate([Q.T @ WFx, Q.T @ WFy], 1)                     # volume form, 3 x 18
        Bp = np.zeros((3, 18))                                              # by parts (functions with no wet face)
        Bp[1, :9] = -(sx / (h * bx)) * WF.sum(0); Bp[2, 9:] = -(sy / (h * by)) * WF.sum(0)
        bl = Q.T @ (W * (Ux * gx + Uy * gy))
        # local functions: shared lattice nodes, and the cell's own
        sh_rows = []; own_rows = []; sh_keys = []
        for p in range(3):
            for rr in range(3):
                gi = 2 * q["oi"] + sx * p; gj = 2 * q["oj"] + sy * rr
                if not (0 < gi < 2 * n and 0 < gj < 2 * n): continue
                if len(touch[(gi, gj)]) > 1:
                    sh_rows.append(TNs[3 * p + rr]); sh_keys.append((gi, gj))
                else:
                    own_rows.append(TNs[3 * p + rr])
        Pm = [np.array(sh_rows, float).reshape(-1, 9)]
        no = len(own_rows)
        if no:
            To = np.array(own_rows, float)
            scale = np.array([bx ** a_ * by ** b_ for a_ in range(3) for b_ in range(3)])
            if writing == "own":
                # the span of the own functions in box-scaled monomials, by a pivoted QR with rows sorted by size
                Cs = (To * scale[None, :]).T                   # 9 x no
                rn = np.argsort(-np.max(np.abs(Cs), axis=1), kind="stable")
                Qm, Rm, pv = scipy.linalg.qr(Cs[rn], mode="economic", pivoting=True)
                Qf = np.zeros_like(Qm); Qf[rn] = Qm
                Eo = Qf.T / scale[None, :]
            elif writing == "v1":
                order = list(np.argsort(-scale, kind="stable"))
                Eo = echelon(np.array(own_rows), order)
            else:
                Eo = To
            dg = np.einsum("ij,jk,ik->i", Eo, K[:9, :9], Eo)
            Eo = Eo / np.sqrt(dg)[:, None]
            Pm.append(Eo)
        Pm = np.concatenate(Pm, 0); ns = len(sh_keys); nl = ns + no
        Pc = np.zeros((2 * nl, 18)); Pc[:nl, :9] = Pm; Pc[nl:, 9:] = Pm
        Kl = Pc @ K @ Pc.T; rl = Pc @ r
        Bl = Bv @ Pc.T
        ownmask = np.zeros(2 * nl, bool); ownmask[ns:nl] = True; ownmask[nl + ns:] = True
        Bl[:, ownmask] = (Bp @ Pc.T)[:, ownmask]
        gl = []
        for comp in (0, 1):
            for k in sh_keys: gl.append(index[("s", k, comp)])
            for k in range(no):
                index[("o", (i, j), k, comp)] = len(dofs); gl.append(len(dofs)); dofs.append(("o", (i, j, k), comp, ((i, j),)))
        elems.append(((i, j), np.array(gl), Kl, Bl, rl, bl, float(A / (h * h))))
    nv = len(dofs)
    # one row "1" is no equation (the pressure datum):
    drop = max(elems, key=lambda t: t[6])[0]                   # the largest wet part's
    rowid = {}
    for (c, gl, Kl, Bl, rl, bl, A) in elems:
        for k in range(3):
            if c == drop and k == 0: continue
            rowid[(c, k)] = nv + len(rows); rows.append((c, k))
    N = nv + len(rows)
    Amat = np.zeros((N, N)); rhs = np.zeros(N)
    for (c, gl, Kl, Bl, rl, bl, A) in elems:
        Amat[np.ix_(gl, gl)] += Kl; rhs[gl] -= rl
        for k in range(3):
            if (c, k) in rowid:
                rr = rowid[(c, k)]
                bk = Bl[k].copy()
                if plant is not None and plant == (c, k):
                    m_ = np.argmax(np.abs(bk)); bk[m_] *= 1 + 1e-6
                Amat[rr, gl] += bk; Amat[gl, rr] += bk; rhs[rr] -= bl[k]
                if kap is not None:
                    Amat[rr, rr] -= A * geo.h ** 2 / kap          # compliance of the row's law (volume over stiffness)
    info = dict(n=n, cells=cells, dofs=dofs, rows=rows, nv=nv, N=N, Egg=Egg,
                areas={c: A for (c, gl, Kl, Bl, rl, bl, A) in elems},
                celldofs={c: gl for (c, gl, Kl, Bl, rl, bl, A) in elems}, rowid=rowid)
    return Amat, rhs, info


def nested_order(info, control=False):
    """Blocks (indices, sign) cluster by cluster up the quadtree."""
    n = info["n"]; dofs = info["dofs"]; nv = info["nv"]
    done_v = np.zeros(nv, bool); done_r = set()
    bycell = {}
    for k, dd in enumerate(dofs):
        for c in dd[3]: bycell.setdefault(c, []).append(k)
    blocks = []; info["block_sz"] = []

    def visit(i0, j0, sz):
        if sz > 1:
            hs = sz // 2
            for (a, b) in ((i0, j0), (i0 + hs, j0), (i0, j0 + hs), (i0 + hs, j0 + hs)):
                visit(a, b, hs)
        cl = [(i, j) for i in range(i0, i0 + sz) for j in range(j0, j0 + sz) if (i, j) in info["cells"]]
        if not cl: return
        cand = sorted({k for c in cl for k in bycell.get(c, [])})
        vs = [k for k in cand if not done_v[k] and all(i0 <= ci < i0 + sz and j0 <= cj < j0 + sz for (ci, cj) in dofs[k][3])]
        if vs:
            blocks.append((np.array(vs), +1)); done_v[vs] = True; info["block_sz"].append(sz)
        rs = []
        for c in cl:
            if control or all(done_v[k] for k in info["celldofs"][c]):
                for k in range(3):
                    if (c, k) in info["rowid"] and (c, k) not in done_r:
                        rs.append(info["rowid"][(c, k)]); done_r.add((c, k))
        if rs:
            blocks.append((np.array(rs), -1)); info["block_sz"].append(sz)
    visit(0, 0, n)
    assert sum(len(b) for b, s in blocks) == info["N"]
    return blocks


def factor(Amat, blocks):
    perm = np.concatenate([b for b, s in blocks])
    A = Amat[np.ix_(perm, perm)].copy()
    N = len(perm); pos = 0; fac = []; kept = 0; minrel = np.inf
    for b, s in blocks:
        m = len(b); e = pos + m
        D = s * A[pos:e, pos:e]
        dg = np.sqrt(np.abs(np.diag(D)))
        if np.any(dg == 0) or np.any(np.diag(D) <= 0):
            return None, dict(fail=(pos, s, float(np.min(np.diag(D)))))
        try:
            Lc = np.linalg.cholesky(D / np.outer(dg, dg))
        except np.linalg.LinAlgError:
            return None, dict(fail=(pos, s, "not definite"))
        minrel = min(minrel, float(np.min(np.diag(Lc)) ** 2))
        Lc = Lc * dg[:, None]
        if e < N:
            nz = e + np.flatnonzero(np.any(A[pos:e, e:] != 0, axis=0))
            Y = scipy.linalg.solve_triangular(Lc, A[pos:e, nz], lower=True) if len(nz) else np.zeros((m, 0))
            A[np.ix_(nz, nz)] -= s * (Y.T @ Y)
            kept += Y.size
        else:
            nz = np.zeros(0, int); Y = np.zeros((m, 0))
        kept += m * (m + 1) // 2
        fac.append((pos, e, s, Lc, Y, nz))
        pos = e
    return (perm, fac), dict(kept=kept, minrel=minrel)


def solve(F, b):
    perm, fac = F
    y = b[perm].astype(float).copy()
    zs = []
    for (pos, e, s, Lc, Y, nz) in fac:
        z = scipy.linalg.solve_triangular(Lc, y[pos:e], lower=True); zs.append(z)
        if Y.shape[1]: y[nz] -= s * (Y.T @ z)
    x = np.zeros_like(y)
    for (pos, e, s, Lc, Y, nz), z in zip(reversed(fac), reversed(zs)):
        t = z
        if Y.shape[1]: t = z - Y @ x[nz]
        x[pos:e] = s * scipy.linalg.solve_triangular(Lc.T, t, lower=False)
    out = np.zeros_like(x); out[perm] = x
    return out


def skeleton_loop(Amat, rhs, info, blocks, m, Egg, rtol=1e-10, maxiter=20000):
    """The rule applied to clusters of at most m cells a side only; the rest solved by MINRES with a diagonal
    preconditioner.  m = 0: the loop on the whole system.  Returns steps, size left, and the read E."""
    import scipy.sparse.linalg as spla
    sz = info["block_sz"]
    first = [b for b, z in zip(blocks, sz) if z <= m]
    rest = np.concatenate([b for (b, s_), z in zip(blocks, sz) if z > m]) if any(z > m for z in sz) else np.zeros(0, int)
    nv = info["nv"]
    if first:
        perm = np.concatenate([b for b, s_ in first] + [rest])
        A = Amat[np.ix_(perm, perm)].copy(); y = rhs[perm].copy(); pos = 0; fac = []
        for b, s_ in first:
            e = pos + len(b)
            D = s_ * A[pos:e, pos:e]; dg = np.sqrt(np.diag(D)); Lc = np.linalg.cholesky(D / np.outer(dg, dg)) * dg[:, None]
            nz = e + np.flatnonzero(np.any(A[pos:e, e:] != 0, axis=0))
            Y = scipy.linalg.solve_triangular(Lc, A[pos:e, nz], lower=True) if len(nz) else np.zeros((len(b), 0)); A[np.ix_(nz, nz)] -= s_ * (Y.T @ Y)
            z = scipy.linalg.solve_triangular(Lc, y[pos:e], lower=True); y[nz] -= s_ * (Y.T @ z)
            fac.append((pos, e, s_, Lc, Y, nz, z)); pos = e
        T = A[pos:, pos:]; r = y[pos:]
    else:
        perm = rest; T = Amat[np.ix_(perm, perm)].copy(); r = rhs[perm].copy(); pos = 0; fac = []
    isv = perm[pos:] < nv
    d = np.abs(np.diag(T)).copy()
    dv = np.where(isv, d, 1.0)
    est = (T[:, isv] ** 2 / dv[isv][None, :]).sum(1)
    d = np.where(isv, d, d + est); d[d == 0] = 1.0
    sd = np.sqrt(d)
    Ts = T / np.outer(sd, sd); rs = r / sd                 # scaled explicitly: the loop sees numbers of order one
    cnt = [0]
    def cb(xk): cnt[0] += 1
    try:
        ys, flag = spla.minres(Ts, rs, rtol=rtol, maxiter=maxiter, callback=cb)
    except TypeError:
        ys, flag = spla.minres(Ts, rs, tol=rtol, maxiter=maxiter, callback=cb)
    xs = ys / sd
    x = np.zeros(len(perm)); x[pos:] = xs
    for (p0, e, s_, Lc, Y, nz, z) in reversed(fac):
        x[p0:e] = s_ * scipy.linalg.solve_triangular(Lc.T, z - Y @ x[nz], lower=False)
    xo = np.zeros_like(x); xo[perm] = x
    return dict(steps=cnt[0], flag=int(flag), left=int(len(perm) - pos), E=Egg - float(rhs @ xo))


def exact_solve(Amat, rhs):
    """Exact rational solve of the assembled (double) system; returns rhs . x as a Fraction."""
    N = len(rhs)
    M = [[Fraction(float(v)) for v in Amat[i]] + [Fraction(float(rhs[i]))] for i in range(N)]
    for k in range(N):
        p = next(i for i in range(k, N) if M[i][k] != 0)
        M[k], M[p] = M[p], M[k]
        pk = M[k]; inv = 1 / pk[k]
        for i in range(k + 1, N):
            if M[i][k] != 0:
                f = M[i][k] * inv; Mi = M[i]
                for c in range(k, N + 1):
                    if pk[c] != 0: Mi[c] -= f * pk[c]
    x = [Fraction(0)] * N
    for k in range(N - 1, -1, -1):
        sacc = M[k][N] - sum(M[k][c] * x[c] for c in range(k + 1, N) if M[k][c] != 0)
        x[k] = sacc / M[k][k]
    return sum(Fraction(float(rhs[i])) * x[i] for i in range(N))


def run(n, lam, gap, mode="nested", writing="own", plant=False, ref="ld", sigma=3.5e4, lapack=True, fx=0.47, two=False, side=False, kap=None, stop=None):
    geo = Geo(n, lam, gap, fx=float(fx), two=two, side=side)
    pl = None
    if plant:
        pl = ((geo.iv, geo.jv - 1), 0)
    Amat, rhs, info = build(geo, sigma=sigma, writing=writing, plant=pl, kap=kap)
    Egg = info["Egg"]
    out = dict(kap=kap, two=two, side=side, sigma=sigma, fx=float(fx), n=n, lam=lam, gap=gap, mode=mode, writing=writing, plant=plant, N=info["N"], nv=info["nv"],
               ncell=len(info["cells"]), min_area=min(info["areas"].values()), Egg=Egg)
    blocks = nested_order(info, control=(mode == "control"))
    F, st = factor(Amat, blocks)
    out.update({k: (v if not isinstance(v, tuple) else list(map(str, v))) for k, v in st.items()})
    sc = np.sqrt(np.abs(np.diag(Amat))); sc[sc == 0] = 1.0
    if F is not None:
        x0 = solve(F, rhs)
        x1 = x0 + solve(F, rhs - Amat @ x0)
        out["E0"] = Egg - float(rhs @ x0); out["E1"] = Egg - float(rhs @ x1)
        res = rhs - Amat @ x1
        out["res_v"] = float(np.max(np.abs(res[:info["nv"]]) / sc[:info["nv"]]) / max(1e-300, np.max(np.abs(x1[:info["nv"]] * sc[:info["nv"]]))))
        rown = np.sqrt((Amat[info["nv"]:, :info["nv"]] ** 2 / sc[None, :info["nv"]] ** 2).sum(1))
        out["res_rows"] = float(np.max(np.abs(res[info["nv"]:]) / rown) / max(1e-300, np.max(np.abs(x1[:info["nv"]] * sc[:info["nv"]]))))
        if ref == "ld":
            Ald = Amat.astype(np.longdouble); bld = rhs.astype(np.longdouble); x = x1.astype(np.longdouble)
            last = None
            for it in range(12):
                r = bld - Ald @ x
                rn = float(np.max(np.abs(r) / sc))
                if last is not None and rn > 0.5 * last: break
                x = x + solve(F, r.astype(float)).astype(np.longdouble); last = rn
            out["Eref"] = float(np.longdouble(Egg) - bld @ x); out["ref_iters"] = it; out["ref_res"] = rn
    if stop is not None and F is not None:
        out["skeleton"] = {str(m): skeleton_loop(Amat, rhs, info, blocks, m, Egg) for m in [0] + [int(v) for v in str(stop).split("+")]}
    if ref == "exact":
        ex = exact_solve(Amat, rhs)
        out["Eref"] = float(Fraction(Egg) - ex)
    out["nnzA"] = int(np.count_nonzero(Amat))
    if lapack:
        try:
            xl = np.linalg.solve(Amat, rhs); out["E_lapack"] = Egg - float(rhs @ xl)
        except np.linalg.LinAlgError:
            out["E_lapack"] = None
        try:                                               # the same pivoted solve after symmetric scaling by the diagonal
            dsc = np.sqrt(np.abs(np.diag(Amat))); dsc[dsc == 0] = 1.0
            rs_ = np.sqrt((Amat[info["nv"]:, :info["nv"]] ** 2 / dsc[None, :info["nv"]] ** 2).sum(1)); dsc[info["nv"]:] = np.where(rs_ > 0, rs_, 1.0)
            xs = np.linalg.solve(Amat / np.outer(dsc, dsc), rhs / dsc) / dsc; out["E_lapack_scaled"] = Egg - float(rhs @ xs)
        except np.linalg.LinAlgError:
            out["E_lapack_scaled"] = None
    if "Eref" in out and "E1" in out:
        out["err0"] = abs(out["E0"] - out["Eref"]) / abs(out["Eref"]); out["err1"] = abs(out["E1"] - out["Eref"]) / abs(out["Eref"])
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    kw = dict(n=int(a[0]), lam=float(a[1]), gap=float(a[2]))
    for t in a[3:]:
        k, v = t.split("="); kw[k] = (v == "1") if k == "plant" else v
    o = run(**kw)
    print(json.dumps(o))
