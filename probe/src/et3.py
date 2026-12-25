"""CHANGED COPY of et.py (band functions on a cut at the end's level; see band=, tipcut='local').
2-D Stokes on a fixed Q2 lattice with weighted functions; thin axis-aligned solids; tip enrichment.

Space: lattice Q2 function times w = 1/(1 + h*Phi), Phi = sum over wall segments of
(1/2) int n.(x-y)/|x-y|^3 ds (signed). Rows 1, x, y on each cell (rows='cell') or each
connected fluid part of a cell (rows='part'); row 1 as fluxes over wet faces.
funcs='shared': one unknown a node; 'split': one for each connected fluid part of the node's support.
lift='plain': Phi_b/Phi; 'hw': h*Phi_b*w; chamber=True: lift zero in fluid regions the body does not touch.
enr: None or dict(R1, R2, R1p, R2p) in cells: a side function E = S*c(r) for every tip, extra unknowns
N*w*(E-const) and extra rows (1,x,y)*(E-const) where E is not constant on the part.
Solids: rectangles (x0, x1, y0, y1, piece); piece 0 is fixed, pieces 1.. move rigidly (translation only).
Tips: (xc, yt, up) with up=+1 if the wall extends to larger y from the tip, -1 otherwise; x-extent from the solid.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

_G = {}


def gauss(n):
    if n not in _G:
        x, w = np.polynomial.legendre.leggauss(n)
        _G[n] = (0.5 * (x + 1), 0.5 * w)
    return _G[n]


def rule1(a, b, lo, hi, L, n):
    e = {0.0, 1.0}
    if lo:
        e |= {0.5 ** k for k in range(1, L + 1)}
    if hi:
        e |= {1 - 0.5 ** k for k in range(1, L + 1)}
    e = sorted(e)
    gx, gw = gauss(n)
    X = [a + (b - a) * (p + (q - p) * gx) for p, q in zip(e[:-1], e[1:])]
    W = [(b - a) * (q - p) * gw for p, q in zip(e[:-1], e[1:])]
    return np.concatenate(X), np.concatenate(W)


def segphi(seg, x, y):
    px, py, tx, ty, L, nx, ny = seg
    d = nx * (x - px) + ny * (y - py)
    s1 = tx * (px - x) + ty * (py - y)
    s2 = s1 + L
    r1 = np.hypot(d, s1)
    r2 = np.hypot(d, s2)
    same = s1 * s2 > 0
    with np.errstate(divide='ignore', invalid='ignore'):
        q = (s2 * s2 - s1 * s1) / (r1 * r2 * (s2 * r1 + s1 * r2))     # = A/d^2 when same
        A = s2 / r2 - s1 / r1
        phi = np.where(same, 0.5 * d * q, 0.5 * A / d)
        Ad2 = np.where(same, q, A / (d * d))
        dd = -0.5 * Ad2 - 0.5 * (s2 / r2 ** 3 - s1 / r1 ** 3)
        ds = 0.5 * d * (1 / r2 ** 3 - 1 / r1 ** 3)
    return phi, nx * dd - tx * ds, ny * dd - ty * ds


def q2(xi):
    return (np.array([2 * (xi - .5) * (xi - 1), 4 * xi * (1 - xi), 2 * xi * (xi - .5)]),
            np.array([4 * xi - 3, 4 - 8 * xi, 4 * xi - 1]))


def sm7(v):
    v = np.clip(v, 0, 1)
    return v ** 4 * (35 - 84 * v + 70 * v * v - 20 * v ** 3), 140 * v ** 3 * (1 - v) ** 3


class UF:
    def __init__(s, items):
        s.p = {i: i for i in items}

    def find(s, i):
        while s.p[i] != i:
            s.p[i] = s.p[s.p[i]]
            i = s.p[i]
        return i

    def union(s, i, j):
        s.p[s.find(i)] = s.find(j)


class Rig:
    def __init__(s, N, Lx, solids, tips=(), funcs='split', rows='part', lift='hw', chamber=False, enr=None,
                 n=7, mu=1.0, Lmin=6, planted=False, tipcut=False, tipbreak=True, band=False):
        s.N, s.h, s.Nx, s.Ny = N, 1.0 / N, int(round(Lx * N)), N
        s.Lx = s.Nx * s.h
        s.solids = [tuple(q) for q in solids]
        s.nb = max([q[4] for q in s.solids] + [0])
        s.funcs, s.rows, s.lift, s.chamber, s.enr, s.n, s.mu = funcs, rows, lift, chamber, enr, n, mu
        s.tips = list(tips) if enr else []
        s.planted = planted
        s.tipcut = tipcut
        s.tipbreak = tipbreak
        s.band = band
        s.alltips = list(tips)
        h = s.h
        tmin = min([min(q[1] - q[0], q[3] - q[2]) for q in s.solids] + [h])
        s.L = int(min(44, max(Lmin, np.ceil(np.log2(h / tmin)) + 3)))
        # wall segments: (px,py,tx,ty,L,nx,ny), n into the fluid
        sg = [(0, 0, 1, 0, s.Lx, 0, 1, 0), (0, 1, 1, 0, s.Lx, 0, -1, 0), (0, 0, 0, 1, 1, 1, 0, 0), (s.Lx, 0, 0, 1, 1, -1, 0, 0)]
        for (x0, x1, y0, y1, b) in s.solids:
            sg += [(x0, y0, 1, 0, x1 - x0, 0, -1, b), (x0, y1, 1, 0, x1 - x0, 0, 1, b),
                   (x0, y0, 0, 1, y1 - y0, -1, 0, b), (x1, y0, 0, 1, y1 - y0, 1, 0, b)]
        s.segs = sg
        s._geom()
        s._number()

    # ---------- geometry
    def _geom(s):
        h, Nx, Ny = s.h, s.Nx, s.Ny
        xl = [i / s.N for i in range(Nx + 1)]
        yl = [j / s.N for j in range(Ny + 1)]
        s.xl, s.yl = xl, yl
        sx = sorted({v for q in s.solids for v in q[0:2]} | ({t[0] for t in s.alltips} if s.tipbreak else set()))
        sy = {v for q in s.solids for v in q[2:4]}
        sx = set(sx)
        if s.enr:
            for t in s.tips:
                for R in (s.enr['R1'], s.enr['R2'], s.enr['R1p'], s.enr['R2p']):
                    if R > 0:
                        sx |= {t[0] - R * h, t[0] + R * h}
                        sy |= {t[1] - R * h, t[1] + R * h}
        # cut at the end's level, only in the cell(s) holding the end; band = distance to the nearer lattice line
        s.tipcells, s.pseg, s.alpha = {}, [], {}
        if s.tipcut == 'local' or s.tipcut == 'share' or s.band:
            for t in s.alltips:
                xc, yt, up = t
                x0, x1 = s._tipgeo(t)
                j = min(max(int(np.floor(yt * s.N)), 0), Ny - 1)
                while yl[j] >= yt:
                    j -= 1
                while yl[j + 1] < yt:
                    j += 1
                if yl[j + 1] == yt:
                    continue
                dlo, dhi = yt - yl[j], yl[j + 1] - yt
                if dlo <= dhi:
                    ylo, yhi = yl[j], yt + dlo
                else:
                    ylo, yhi = yt - dhi, yl[j + 1]
                if s.tipcut == 'share':
                    # only where the wall lies inside one column; the piece under the end is shared by weights al, 1 - al
                    ii = [i for i in range(Nx) if xl[i] < x0 and x1 < xl[i + 1]]
                    if not ii:
                        continue
                    i = ii[0]
                    al = (x0 - xl[i]) / ((x0 - xl[i]) + (xl[i + 1] - x1))
                    tau = min(dlo, dhi)
                    s.tipcells[(i, j)] = yt
                    s.alpha[(i, j)] = (al, x0, x1)
                    if s.band:
                        tl, tr = tau * (1 - al), tau * al
                        sy |= {yt - tl, yt + tl, yt - tr, yt + tr}
                        s.pseg.append((xl[i], x0, yt - tl, yt, yt + tl))
                        s.pseg.append((x1, xl[i + 1], yt - tr, yt, yt + tr))
                    continue
                if s.band:
                    sy |= {ylo, yhi}
                for i in range(Nx):
                    if xl[i] < x1 and xl[i + 1] > x0:
                        s.tipcells[(i, j)] = yt
                        if x0 > xl[i]:
                            s.pseg.append((xl[i], min(x0, xl[i + 1]), ylo, yt, yhi))
                        if x1 < xl[i + 1]:
                            s.pseg.append((max(x1, xl[i]), xl[i + 1], ylo, yt, yhi))
        # band='all': also the lattice face of each piece between a face of the fixed thin wall and a lattice line
        s.vseg = []
        if s.band == 'all':
            for (x0, x1, y0, y1, bd) in s.solids[2:]:
                for side, xf in ((0, x0), (1, x1)):
                    i = min(max(int(np.floor(xf * s.N)), 0), Nx - 1)
                    while xl[i] >= xf:
                        i -= 1
                    while xl[i + 1] < xf:
                        i += 1
                    if xl[i + 1] == xf:
                        continue
                    if side == 0:
                        sw, xm = xf - xl[i], xl[i]
                        xlo, xhi = (xm - sw, xf) if sw <= h - sw else (xm - (h - sw), xm + (h - sw))
                    else:
                        sw, xm = xl[i + 1] - xf, xl[i + 1]
                        xlo, xhi = (xf, xm + sw) if sw <= h - sw else (xm - (h - sw), xm + (h - sw))
                    sx |= {xlo, xhi}
                    for j in range(Ny):
                        ya, yb_ = max(yl[j], y0), min(yl[j + 1], y1)
                        if yb_ > ya:
                            s.vseg.append((ya, yb_, xlo, xm, xhi))
        sx, sy = sorted(sx), sorted(sy)
        xb = [[xl[i]] + [v for v in sx if xl[i] < v < xl[i + 1]] + [xl[i + 1]] for i in range(Nx)]
        yb = [[yl[j]] + [v for v in sy if yl[j] < v < yl[j + 1]] + [yl[j + 1]] for j in range(Ny)]
        rects, cell_r, edges = [], {}, {}
        for i in range(Nx):
            for j in range(Ny):
                ids = []
                for a, b in zip(xb[i][:-1], xb[i][1:]):
                    for c, d in zip(yb[j][:-1], yb[j][1:]):
                        cx, cy = .5 * (a + b), .5 * (c + d)
                        if any(q[0] < cx < q[1] and q[2] < cy < q[3] for q in s.solids):
                            continue
                        r = len(rects)
                        rects.append((i, j, a, b, c, d))
                        ids.append(r)
                        for key, side in ((('v', a, c, d), 0), (('v', b, c, d), 1), (('h', c, a, b), 2), (('h', d, a, b), 3)):
                            edges.setdefault(key, []).append((r, side))
                cell_r[(i, j)] = ids
        s.rects, s.cell_r, s.edges = rects, cell_r, edges
        adj = {r: [] for r in range(len(rects))}
        for key, lst in edges.items():
            if len(lst) == 2:
                adj[lst[0][0]].append(lst[1][0])
                adj[lst[1][0]].append(lst[0][0])
        s.adj = adj
        u = UF(range(len(rects)))
        for r, nb in adj.items():
            for q in nb:
                u.union(r, q)
        roots = sorted({u.find(r) for r in range(len(rects))})
        s.chamber_of = [roots.index(u.find(r)) for r in range(len(rects))]
        s.nch = len(roots)
        # parts of cells
        s.part_of, s.parts = {}, []
        for (i, j), ids in cell_r.items():
            if not ids:
                continue
            if s.rows == 'cell':
                groups = [ids]
            elif s.rows == 'p0' and s.tipcut:
                groups = s._groups(ids, cuts=[t[1] for t in s.alltips])
            elif s.tipcut == 'share':
                groups = s._groups(ids, cuts=[s.tipcells[(i, j)]]) if (i, j) in s.tipcells else s._groups(ids)
            elif s.tipcut == 'local':
                groups = s._groups(ids, cuts=[s.tipcells[(i, j)]]) if (i, j) in s.tipcells else s._groups(ids)
            elif s.tipcut:
                groups = s._groups(ids, cuts=[t[1] for t in s.alltips])
            else:
                groups = s._groups(ids)
            for g in groups:
                for r in g:
                    s.part_of[r] = len(s.parts)
                s.parts.append(g)
        # which bodies touch which chamber; solid sides of rects
        s.touch = np.zeros((s.nb + 1, s.nch), bool)
        s.wallsides = []            # (rect, side, body)
        for key, lst in edges.items():
            if len(lst) != 1:
                continue
            r, side = lst[0]
            i, j, a, b, c, d = rects[r]
            for (x0, x1, y0, y1, bd) in s.solids:
                hit = ((side == 0 and a == x1 and c >= y0 and d <= y1) or (side == 1 and b == x0 and c >= y0 and d <= y1) or
                       (side == 2 and c == y1 and a >= x0 and b <= x1) or (side == 3 and d == y0 and a >= x0 and b <= x1))
                if hit:
                    s.touch[bd, s.chamber_of[r]] = True
                    if bd > 0:
                        s.wallsides.append((r, side, bd))
                    break

    def _groups(s, ids, cuts=()):
        u = UF(ids)
        st = set(ids)
        for r in ids:
            for q in s.adj[r]:
                if cuts and any((s.rects[r][5] == c and s.rects[q][4] == c) or (s.rects[r][4] == c and s.rects[q][5] == c) for c in cuts):
                    continue
                if q in st:
                    u.union(r, q)
        g = {}
        for r in ids:
            g.setdefault(u.find(r), []).append(r)
        return list(g.values())

    def _tipgeo(s, t):
        xc, yt, up = t
        for (x0, x1, y0, y1, b) in s.solids:
            if abs(.5 * (x0 + x1) - xc) < 1e-14 and (yt == (y0 if up > 0 else y1)):
                return x0, x1
        raise ValueError('tip without solid')

    def _econst(s, g, t, R1, R2):
        """Is E constant on the set of rects g? Returns (dof?, Eref)."""
        xc, yt, up = t
        x0, x1 = s._tipgeo(t)
        far, near, sides, behind, inner = True, True, set(), True, False
        for r in g:
            i, j, a, b, c, d = s.rects[r]
            dx = max(a - xc, 0, xc - b)
            dy = max(c - yt, 0, yt - d)
            dmin = max(dx, dy)
            dmax = max(abs(a - xc), abs(b - xc), abs(c - yt), abs(d - yt))
            bh = (c >= yt) if up > 0 else (d <= yt)
            if dmin < R2:
                far = False
            if dmax > R1:
                near = False
            if dmin < R1:
                inner = True
            behind = behind and bh
            sides.add(-1 if b <= x0 else (1 if a >= x1 else 0))
        one = len(sides) == 1 and 0 not in sides        # all on one side of the wall's line, behind the tip or ahead of it
        if far or (near and one and behind):
            return False, 0.0
        return True, (float(sides.pop()) if (one and inner) else 0.0)

    def _number(s):
        h, Nx, Ny = s.h, s.Nx, s.Ny
        s.ncomp = {}     # (I, J, rect) -> uid
        s.necomp = {}    # (tip, I, J, rect) -> (uid, Eref)
        nu = 0
        ecount = 0
        elist = []
        for I in range(2 * Nx + 1):
            ci = [I // 2 - 1, I // 2] if I % 2 == 0 else [I // 2]
            for J in range(2 * Ny + 1):
                cj = [J // 2 - 1, J // 2] if J % 2 == 0 else [J // 2]
                ids = [r for i in ci for j in cj if 0 <= i < Nx and 0 <= j < Ny for r in s.cell_r[(i, j)]]
                if not ids:
                    continue
                groups = s._groups(ids) if s.funcs == 'split' else [ids]
                for g in groups:
                    for r in g:
                        s.ncomp[(I, J, r)] = nu
                    nu += 1
                    for k, t in enumerate(s.tips):
                        R1, R2 = s.enr['R1'] * h, s.enr['R2'] * h
                        if s.planted:
                            yes, ref = s._econst(g, t, R1, R2)
                            yes = yes and min(max(max(s.rects[r][2] - t[0], 0, t[0] - s.rects[r][3]),
                                                       max(s.rects[r][4] - t[1], 0, t[1] - s.rects[r][5])) for r in g) < 1e-12
                        else:
                            yes, ref = s._econst(g, t, R1, R2)
                        if yes:
                            for r in g:
                                s.necomp[(k, I, J, r)] = (ecount, ref)
                            ecount += 1
        # band functions: on each wet stretch of the cut, two profiles of a hat across the cut and a bubble on each side
        s.pf = []
        if s.band:
            for (xa, xb_, ylo, ym, yhi) in s.pseg:
                s.pf += [('h', xa, xb_, 0, 'hat', ylo, ym, yhi), ('h', xa, xb_, 1, 'hat', ylo, ym, yhi),
                         ('h', xa, xb_, 0, 'bub', ylo, ym, ym), ('h', xa, xb_, 0, 'bub', ym, yhi, yhi)]
            for (ya, yb_, xlo, xm, xhi) in s.vseg:
                s.pf += [('v', ya, yb_, 0, 'hat', xlo, xm, xhi), ('v', ya, yb_, 1, 'hat', xlo, xm, xhi),
                         ('v', ya, yb_, 0, 'bub', xlo, xm, xm), ('v', ya, yb_, 0, 'bub', xm, xhi, xhi)]
        s.ne0 = ecount
        ecount += len(s.pf)
        s.nU, s.nE = nu, ecount
        for key in s.necomp:
            s.necomp[key] = (s.necomp[key][0] + nu, s.necomp[key][1])
        s.nS = nu + ecount + s.nb          # scalar functions; lifts last
        # rows
        s.prow = []       # part -> list of (row0, tip or -1, Eref)
        nr = 0
        s.ew = 1 if s.rows == 'p0' else 3      # rows in a set: 'p0' = row 1 for each part, rows x, y for each cell
        s.cellxy = {}
        s.pwt, s.pbox, cellrows = {}, {}, {}
        for p, g in enumerate(s.parts):
            ij = s.rects[g[0]][:2]
            if s.tipcut == 'share' and ij in s.tipcells and len([q for q in range(len(s.parts)) if s.rects[s.parts[q][0]][:2] == ij]) == 3:
                yt = s.tipcells[ij]
                al, x0, x1 = s.alpha[ij]
                if ij not in cellrows:
                    cellrows[ij] = (nr, nr + 3)
                    nr += 6
                rA, rB = cellrows[ij]
                r0 = s.rects[g[0]]
                if all(s.rects[r][5] <= yt for r in g):
                    lst, s.pwt[p] = [(rA, -1, 0.0), (rB, -1, 0.0)], [al, 1 - al]
                elif r0[3] <= x0:
                    lst, s.pwt[p] = [(rA, -1, 0.0)], [1.0]
                else:
                    lst, s.pwt[p] = [(rB, -1, 0.0)], [1.0]
                s.pbox[p] = (s.xl[ij[0]], s.xl[ij[0] + 1], s.yl[ij[1]], s.yl[ij[1] + 1])
                s.prow.append(lst)
                continue
            lst = [(nr, -1, 0.0)]
            nr += s.ew
            if s.rows == 'p0':
                ij = s.rects[g[0]][:2]
                if ij not in s.cellxy:
                    s.cellxy[ij] = nr
                    nr += 2
            for k, t in enumerate(s.tips):
                yes, ref = s._econst(g, t, s.enr['R1p'] * h, s.enr['R2p'] * h)
                if s.planted:
                    yes = False
                if yes:
                    lst.append((nr, k, ref))
                    nr += s.ew
            s.prow.append(lst)
        s.nR = nr

    # ---------- pointwise
    def Efun(s, k, r, x, y, R1, R2, ref=0.0, disc=False):
        """E - ref and its gradient on rect r."""
        xc, yt, up = s.tips[k]
        x0, x1 = s._tipgeo(s.tips[k])
        i, j, a, b, c, d = s.rects[r]
        dx, dy = x - xc, y - yt
        rr = np.hypot(dx, dy)
        behind = (c >= yt) if up > 0 else (d <= yt)
        if behind:
            S = np.full_like(x, -1.0 if b <= x0 else 1.0)
            Sx = np.zeros_like(x)
            Sy = np.zeros_like(x)
        else:
            S = dx / rr if not disc else np.zeros_like(x)
            Sx = dy * dy / rr ** 3 if not disc else np.zeros_like(x)
            Sy = -dx * dy / rr ** 3 if not disc else np.zeros_like(x)
        # cutoff: product of one-dimensional cutoffs, so the zone is a square with lattice-parallel sides
        ax, ay = np.abs(dx), np.abs(dy)
        vx, dvx = sm7((ax - R1) / (R2 - R1))
        vy, dvy = sm7((ay - R1) / (R2 - R1))
        cx, cy = 1 - vx, 1 - vy
        if ref != 0:      # E - ref = ref*((|S| - 1)*c + (c - 1)), c - 1 = -(vx + vy - vx*vy), |S| - 1 = -dy^2/(r(r+|dx|)) ahead
            cm1 = -(vx + vy - vx * vy)
            if behind:
                return ref * cm1, ref * (-dvx / (R2 - R1) * np.sign(dx) * cy), ref * (-dvy / (R2 - R1) * np.sign(dy) * cx)
            sm1 = -dy * dy / (rr * (rr + ax))
            cfull = cx * cy
            g = ref * (sm1 * cfull + cm1)
            dcx_ = -dvx / (R2 - R1) * np.sign(dx) * cy
            dcy_ = -dvy / (R2 - R1) * np.sign(dy) * cx
            return g, cfull * Sx + S * dcx_, cfull * Sy + S * dcy_
        cc = sm7(1 - (ax - R1) / (R2 - R1))[0] * sm7(1 - (ay - R1) / (R2 - R1))[0]
        dcx = -dvx / (R2 - R1) * np.sign(dx) * cy
        dcy = -dvy / (R2 - R1) * np.sign(dy) * cx
        return S * cc, cc * Sx + S * dcx, cc * Sy + S * dcy

    def phis(s, x, y):
        P = np.zeros((s.nb + 1,) + x.shape)
        Px = np.zeros_like(P)
        Py = np.zeros_like(P)
        for sg in s.segs:
            p, px, py = segphi(sg[:7], x, y)
            P[sg[7]] += p
            Px[sg[7]] += px
            Py[sg[7]] += py
        return P, Px, Py

    def table(s, r, x, y, lifts=True):
        """Scalar functions on rect r at points: ids, f, fx, fy; and w."""
        h = s.h
        i, j, a, b, c, d = s.rects[r]
        lx, dlx = q2((x - s.xl[i]) / h)
        ly, dly = q2((y - s.yl[j]) / h)
        P, Px, Py = s.phis(x, y)
        Pt, Ptx, Pty = P.sum(0), Px.sum(0), Py.sum(0)
        w = 1 / (1 + h * Pt)
        wx, wy = -h * w * w * Ptx, -h * w * w * Pty
        ids, F, FX, FY = [], [], [], []
        Es = {}
        for kx in range(3):
            for ky in range(3):
                I, J = 2 * i + kx, 2 * j + ky
                Nn = lx[kx] * ly[ky]
                f = Nn * w
                fx = dlx[kx] / h * ly[ky] * w + Nn * wx
                fy = lx[kx] * dly[ky] / h * w + Nn * wy
                ids.append(s.ncomp[(I, J, r)])
                F.append(f); FX.append(fx); FY.append(fy)
                for k in range(len(s.tips)):
                    e = s.necomp.get((k, I, J, r))
                    if e is None:
                        continue
                    if (k, e[1]) not in Es:
                        Es[(k, e[1])] = s.Efun(k, r, x, y, s.enr['R1'] * h, s.enr['R2'] * h, e[1])
                    g, Ex, Ey = Es[(k, e[1])]
                    ids.append(e[0])
                    F.append(f * g); FX.append(fx * g + f * Ex); FY.append(fy * g + f * Ey)
        for k, (ori, xa, xb_, m, kind, y0, y1, y2) in enumerate(s.pf):
            if ori == 'h':
                al, ac, a_, b_, c_, d_ = x, y, a, b, c, d
            else:
                al, ac, a_, b_, c_, d_ = y, x, c, d, a, b
            if a_ < xa or b_ > xb_:
                continue
            if c_ < y0 or d_ > (y2 if kind == 'hat' else y1):
                continue
            xi = (al - xa) / (xb_ - xa)
            bx = 4 * xi * (1 - xi)
            bxd = 4 * (1 - 2 * xi) / (xb_ - xa)
            if m:
                bxd = bxd * (xi - .5) + bx / (xb_ - xa)
                bx = bx * (xi - .5)
            if kind == 'hat':
                if d_ <= y1:
                    Y = (ac - y0) / (y1 - y0); Yd = np.full_like(ac, 1 / (y1 - y0))
                else:
                    Y = (y2 - ac) / (y2 - y1); Yd = np.full_like(ac, -1 / (y2 - y1))
            else:
                ze = (ac - y0) / (y1 - y0)
                Y = 4 * ze * (1 - ze); Yd = 4 * (1 - 2 * ze) / (y1 - y0)
            ids.append(s.nU + s.ne0 + k)
            F.append(bx * Y)
            if ori == 'h':
                FX.append(bxd * Y); FY.append(bx * Yd)
            else:
                FX.append(bx * Yd); FY.append(bxd * Y)
        if lifts:
            for bd in range(1, s.nb + 1):
                on = (not s.chamber) or s.touch[bd, s.chamber_of[r]]
                if not on:
                    continue
                if s.lift == 'hw':
                    f = h * P[bd] * w
                    fx = h * Px[bd] * w + h * P[bd] * wx
                    fy = h * Py[bd] * w + h * P[bd] * wy
                else:
                    f = P[bd] / Pt
                    fx = Px[bd] / Pt - P[bd] * Ptx / Pt ** 2
                    fy = Py[bd] / Pt - P[bd] * Pty / Pt ** 2
                ids.append(s.nU + s.nE + bd - 1)
                F.append(f); FX.append(fx); FY.append(fy)
        return np.array(ids), np.array(F), np.array(FX), np.array(FY)

    def psis(s, r, x, y):
        """Row test functions of rect r's part at points: list of (row, psi, psix, psiy)."""
        p = s.part_of[r]
        g = s.parts[p]
        a = min(s.rects[q][2] for q in g); b = max(s.rects[q][3] for q in g)
        c = min(s.rects[q][4] for q in g); d = max(s.rects[q][5] for q in g)
        if p in s.pbox:
            a, b, c, d = s.pbox[p]
        base = [(np.ones_like(x), np.zeros_like(x), np.zeros_like(x)),
                ((x - .5 * (a + b)) / (b - a), np.full_like(x, 1 / (b - a)), np.zeros_like(x)),
                ((y - .5 * (c + d)) / (d - c), np.zeros_like(x), np.full_like(x, 1 / (d - c)))]
        out = []
        if s.rows == 'p0':
            i, j = s.rects[r][:2]
            h = s.h
            rxy = s.cellxy[(i, j)]
            out.append((rxy, (x - s.xl[i]) / h - .5, np.full_like(x, 1 / h), np.zeros_like(x)))
            out.append((rxy + 1, (y - s.yl[j]) / h - .5, np.zeros_like(x), np.full_like(x, 1 / h)))
            base = base[:1]
        for n_, (row0, k, ref) in enumerate(s.prow[p]):
            if k < 0:
                wg = s.pwt[p][n_] if p in s.pwt else 1.0
                for m, (q, qx, qy) in enumerate(base):
                    out.append((row0 + m, wg * q, wg * qx, wg * qy))
            else:
                E, Ex, Ey = s.Efun(k, r, x, y, s.enr['R1p'] * s.h, s.enr['R2p'] * s.h, ref, disc=s.enr.get('disc', False))
                for m, (q, qx, qy) in enumerate(base):
                    out.append((row0 + m, q * E, qx * E + q * Ex, qy * E + q * Ey))
        return out

    def _flags(s, a, b, c, d):
        dx, dy = .5 * (b - a), .5 * (d - c)
        f = [False] * 4
        for (x0, x1, y0, y1, bd) in s.solids:
            yn = (y0 - dy <= d) and (y1 + dy >= c)
            xn = (x0 - dx <= b) and (x1 + dx >= a)
            if yn:
                f[0] = f[0] or abs(x0 - a) <= dx or abs(x1 - a) <= dx
                f[1] = f[1] or abs(x0 - b) <= dx or abs(x1 - b) <= dx
            if xn:
                f[2] = f[2] or abs(y0 - c) <= dy or abs(y1 - c) <= dy
                f[3] = f[3] or abs(y0 - d) <= dy or abs(y1 - d) <= dy
        return f

    def quad(s, r):
        i, j, a, b, c, d = s.rects[r]
        f = s._flags(a, b, c, d)
        X, WX = rule1(a, b, f[0], f[1], s.L, s.n)
        Y, WY = rule1(c, d, f[2], f[3], s.L, s.n)
        return np.repeat(X, len(Y)), np.tile(Y, len(X)), np.repeat(WX, len(Y)) * np.tile(WY, len(X))

    def sidequad(s, r, side):
        i, j, a, b, c, d = s.rects[r]
        f = s._flags(a, b, c, d)
        if side < 2:
            Y, W = rule1(c, d, f[2], f[3], s.L, s.n)
            # flags along the face must be the same from both sides: use proximity of solids to the end points only
            return np.full_like(Y, a if side == 0 else b), Y, W, (-1.0 if side == 0 else 1.0, 0.0)
        X, W = rule1(a, b, f[0], f[1], s.L, s.n)
        return X, np.full_like(X, c if side == 2 else d), W, (0.0, -1.0 if side == 2 else 1.0)

    def facequad(s, key):
        """One rule a face, the same seen from both sides: graded to both ends."""
        p, q = key[2], key[3]
        dl = .5 * (q - p)
        f = [False, False]
        for (x0, x1, y0, y1, bd) in s.solids:
            (u0, u1, v0, v1) = (y0, y1, x0, x1) if key[0] == 'v' else (x0, x1, y0, y1)
            if v0 - dl <= key[1] <= v1 + dl:
                f[0] = f[0] or abs(u0 - p) <= dl or abs(u1 - p) <= dl
                f[1] = f[1] or abs(u0 - q) <= dl or abs(u1 - q) <= dl
        T, W = rule1(p, q, f[0], f[1], s.L, s.n)
        if key[0] == 'v':
            return np.full_like(T, key[1]), T, W
        return T, np.full_like(T, key[1]), W

    # ---------- assembly
    def assemble(s, mass=False):
        nV = 2 * s.nS
        KI, KJ, KV, BI, BJ, BV, MI, MJ, MV = [], [], [], [], [], [], [], [], []
        mu = s.mu
        for r in range(len(s.rects)):
            x, y, W = s.quad(r)
            ids, F, FX, FY = s.table(r, x, y)
            Gxx = (FX * W) @ FX.T
            Gyy = (FY * W) @ FY.T
            Gyx = (FY * W) @ FX.T
            ii = np.repeat(ids, len(ids)); jj = np.tile(ids, len(ids))
            for cI, cJ, blk in ((0, 0, mu * (2 * Gxx + Gyy)), (1, 1, mu * (Gxx + 2 * Gyy)), (0, 1, mu * Gyx), (1, 0, mu * Gyx.T)):
                KI.append(2 * ii + cI); KJ.append(2 * jj + cJ); KV.append(blk.ravel())
            if mass:
                Mm = (F * W) @ F.T
                for cI in (0, 1):
                    MI.append(2 * ii + cI); MJ.append(2 * jj + cI); MV.append(Mm.ravel())
            for (row, q, qx, qy) in s.psis(r, x, y):
                BI.append(np.full(len(ids), row)); BJ.append(2 * ids); BV.append(-(F * (W * qx)).sum(1))
                BI.append(np.full(len(ids), row)); BJ.append(2 * ids + 1); BV.append(-(F * (W * qy)).sum(1))
        # wet faces between different parts (faces inside one part cancel)
        for key, lst in s.edges.items():
            if len(lst) != 2:
                continue
            (r1, s1), (r2, s2) = lst
            if s.part_of[r1] == s.part_of[r2]:
                continue
            x, y, W = s.facequad(key)
            for r, side in lst:
                nx, ny = ((-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0))[side]
                ids, F, FX, FY = s.table(r, x, y)
                for (row, q, qx, qy) in s.psis(r, x, y):
                    v = (F * (W * q)).sum(1)
                    if nx:
                        BI.append(np.full(len(ids), row)); BJ.append(2 * ids); BV.append(nx * v)
                    else:
                        BI.append(np.full(len(ids), row)); BJ.append(2 * ids + 1); BV.append(ny * v)
        # walls of moving bodies: the lift is 1 there
        for (r, side, bd) in s.wallsides:
            x, y, W, (nx, ny) = s.sidequad(r, side)
            lid = s.nU + s.nE + bd - 1
            for (row, q, qx, qy) in s.psis(r, x, y):
                v = (W * q).sum()
                BI.append([row]); BJ.append([2 * lid + (0 if nx else 1)]); BV.append([(nx + ny) * v])
        cat = np.concatenate
        K = sp.coo_matrix((cat(KV), (cat(KI), cat(KJ))), shape=(nV, nV)).tocsr()
        B = sp.coo_matrix((cat([np.asarray(v, float).ravel() for v in BV]), (cat([np.asarray(v).ravel() for v in BI]),
                                                                          cat([np.asarray(v).ravel() for v in BJ]))), shape=(s.nR, nV)).tocsr()
        M = sp.coo_matrix((cat(MV), (cat(MI), cat(MJ))), shape=(nV, nV)).tocsr() if mass else None
        # null vectors of the rows: one constant a chamber
        Z = np.zeros((s.nR, s.nch))
        for p, g in enumerate(s.parts):
            Z[s.prow[p][0][0], s.chamber_of[g[0]]] = 1.0
        return K, B, M, Z

    def solve(s, rho_dt=0.0, old=None, parts=None, svd=False, ridge=None, dual=True, gam=1e-10):
        """Resistance of the lift dofs. old: (Rig, coefficient vector over its 2*nS) for one unsteady step."""
        K, B, M, Z = parts if parts is not None else s.assemble(mass=rho_dt > 0)
        nV = 2 * s.nS
        nf = 2 * (s.nU + s.nE)
        A = K + rho_dt * M if rho_dt > 0 else K
        Aff, Afl, All = A[:nf, :nf], A[:nf, nf:], A[nf:, nf:]
        Bf, Bl = B[:, :nf], B[:, nf:]
        dg = Aff.diagonal()
        zero = dg == 0                      # a function that is zero at every integration point: pinned
        dg[zero] = 1.0
        dscale = 1 / np.sqrt(dg)
        D = sp.diags(dscale)
        As = D @ Aff @ D
        if zero.any():
            zi = np.where(zero)[0]
            As = As + sp.csr_matrix((np.ones(len(zi)), (zi, zi)), shape=As.shape)
        Bs = Bf @ D
        rs = np.sqrt(np.asarray(Bs.multiply(Bs).sum(1)).ravel())
        dead = rs == 0
        rs[dead] = 1.0
        erow = np.zeros(s.nR, bool)
        for lst in s.prow:
            for (row0, k, ref) in lst:
                if k >= 0:
                    erow[row0:row0 + s.ew] = True
        erow &= ~dead
        if dual and erow.any():
            # side rows: scaled by their true strength sqrt(b K^-1 b'), not by the size of their entries
            luA = spl.splu((As + 1e-14 * sp.identity(As.shape[0])).tocsc())
            ei = np.where(erow)[0]
            Wd = luA.solve(Bs[ei].T.toarray())
            dn = np.einsum('ij,ji->i', Bs[ei].toarray(), Wd)
            rs[ei] = np.sqrt(np.maximum(dn, 1e-300))
        Rr = sp.diags(1 / rs)
        Bs = Rr @ Bs
        Zs = sp.csr_matrix(Z * rs[:, None])
        Zs = Zs @ sp.diags(1 / np.sqrt(np.asarray(Zs.multiply(Zs).sum(0)).ravel()))
        nz = Z.shape[1]
        if ridge is None:
            ridge = 1e-13 if s.enr else 0.0
        C22 = None
        if dead.any() or ridge:
            C22 = sp.csr_matrix((dead.astype(float) - np.where(erow, gam if dual else ridge, ridge) * (~dead), (np.arange(s.nR), np.arange(s.nR))), shape=(s.nR, s.nR))
            C22.eliminate_zeros()
        if ridge:
            As = As + ridge * sp.identity(As.shape[0], format='csr')
        KKT = sp.bmat([[As, Bs.T, None], [Bs, C22, Zs], [None, Zs.T, None]], format='csc')
        KKT_old = sp.bmat([[As, Bs.T, None], [Bs, (sp.csr_matrix((np.ones(int(dead.sum())), (np.where(dead)[0], np.where(dead)[0])), shape=(s.nR, s.nR)) if dead.any() else None), Zs], [None, Zs.T, None]], format='csc')
        lu = spl.splu(KKT)
        nl = nV - nf
        out = {'nU': s.nU, 'nE': s.nE, 'nR': s.nR, 'dead': int(dead.sum()), 'zero': int(zero.sum())}
        rhs = np.zeros((KKT.shape[0], nl))
        rhs[:nf] = -(D @ Afl.toarray())
        rhs[nf:nf + s.nR] = -(Rr @ Bl.toarray())
        sol = lu.solve(rhs)
        uf = D @ sol[:nf]
        lam = Rr @ sol[nf:nf + s.nR]
        S = All.toarray() + Afl.T @ uf + Bl.T @ lam
        out['S'] = S
        out['uf'] = uf
        out['res'] = float(np.abs(KKT @ sol - rhs).max())
        if svd:
            sv = np.linalg.svd(Bs.toarray(), compute_uv=False)
            out['sv'] = sv
        if old is not None:
            # one backward-Euler step: load rho_dt * (old field, test function)
            m_old, U = old           # m_old: int of old field against each new vector dof; U: new lift velocities
            rh = np.zeros(KKT.shape[0])
            rh[:nf] = D @ (rho_dt * m_old[:nf] - Afl @ U)
            rh[nf:nf + s.nR] = -(Rr @ (Bl @ U))
            so = lu.solve(rh)
            u1 = D @ so[:nf]
            l1 = Rr @ so[nf:nf + s.nR]
            out['Fstep'] = All @ U + Afl.T @ u1 + Bl.T @ l1 - rho_dt * m_old[nf:]
            out['u1'] = u1
        return out

    # ---------- old field at new points
    def moment_of(s, new, coef, U):
        """int over new's fluid of (this rig's field) times each of new's vector functions.
        coef: this rig's free coefficients (2*(nU+nE)); U: this rig's lift velocities (2*nb)."""
        full = np.concatenate([coef, U])
        m = np.zeros(2 * new.nS)
        bycell = {}
        for r, q in enumerate(s.rects):
            bycell.setdefault((q[0], q[1]), []).append(r)
        for r in range(len(new.rects)):
            x, y, W = new.quad(r)
            ids, F, FX, FY = new.table(r, x, y)
            ux = np.zeros_like(x); uy = np.zeros_like(x)
            got = np.zeros(x.shape, bool)
            i, j = new.rects[r][0], new.rects[r][1]
            for ro in bycell.get((i, j), []):
                _, _, a, b, c, d = s.rects[ro]
                inn = (x >= a) & (x <= b) & (y >= c) & (y <= d) & ~got
                if not inn.any():
                    continue
                io, Fo, _, _ = s.table(ro, x[inn], y[inn])
                ux[inn] = full[2 * io] @ Fo
                uy[inn] = full[2 * io + 1] @ Fo
                got |= inn
            for (x0, x1, y0, y1, bd) in s.solids:      # points that were inside a moving solid
                if bd > 0:
                    inn = (~got) & (x > x0) & (x < x1) & (y > y0) & (y < y1)
                    ux[inn] = U[2 * (bd - 1)]; uy[inn] = U[2 * (bd - 1) + 1]
            m[2 * ids] += (F * (W * ux)).sum(1)
            m[2 * ids + 1] += (F * (W * uy)).sum(1)
        return m


VAR = {'P': dict(funcs='shared', rows='cell', lift='plain'),
       'H': dict(funcs='split', rows='part', lift='hw'),
       'HC': dict(funcs='split', rows='part', lift='hw', chamber=True),
       'X': dict(funcs='split', rows='part', lift='hw', enr=dict(R1=2.5, R2=4.0, R1p=1.5, R2p=2.5)),
       'XC': dict(funcs='split', rows='part', lift='hw', chamber=True, enr=dict(R1=2.5, R2=4.0, R1p=1.5, R2p=2.5)),
       'Xv': dict(funcs='split', rows='part', lift='hw', enr=dict(R1=2.5, R2=4.0, R1p=2.5, R2p=4.0)),
       'Xs': dict(funcs='split', rows='part', lift='hw', enr=dict(R1=3.0, R2=3.75, R1p=1.5, R2p=2.0)),
       'XW': dict(funcs='split', rows='part', lift='hw', enr=dict(R1=2.5, R2=4.0, R1p=1.5, R2p=2.5), planted=True)}
VAR['Xf'] = dict(funcs='split', rows='part', lift='hw', enr=dict(R1=2.5, R2=4.0, R1p=0.0, R2p=0.0))
VAR['Xd'] = dict(funcs='split', rows='part', lift='hw', enr=dict(R1=2.5, R2=4.0, R1p=1.5, R2p=2.5, disc=True))
VAR['Xt'] = dict(funcs='split', rows='part', lift='hw', enr=dict(R1=3.0, R2=4.5, R1p=1.5, R2p=1.5001))
VAR['Xc'] = dict(funcs='split', rows='cell', lift='hw', enr=dict(R1=2.5, R2=4.0, R1p=0.0, R2p=0.0))
VAR['Hc'] = dict(funcs='split', rows='cell', lift='hw')
VAR['Xb'] = dict(funcs='split', rows='part', lift='hw', tipcut=True, enr=dict(R1=2.5, R2=4.0, R1p=0.0, R2p=0.0))
VAR['Hb'] = dict(funcs='split', rows='part', lift='hw', tipcut=True)
VAR['XfC'] = dict(funcs='split', rows='part', lift='hw', chamber=True, enr=dict(R1=2.5, R2=4.0, R1p=0.0, R2p=0.0))
VAR['H1'] = dict(funcs='split', rows='p0', lift='hw')
VAR['H1C'] = dict(funcs='split', rows='p0', lift='hw', chamber=True)
VAR['X1'] = dict(funcs='split', rows='p0', lift='hw', enr=dict(R1=2.5, R2=4.0, R1p=2.5, R2p=4.0))
VAR['X1f'] = dict(funcs='split', rows='p0', lift='hw', enr=dict(R1=2.5, R2=4.0, R1p=0.0, R2p=0.0))
VAR['Hb2'] = dict(funcs='split', rows='part', lift='hw', tipcut='local')
VAR['Hbp'] = dict(funcs='split', rows='part', lift='hw', tipcut='local', band=True)
VAR['Xb2'] = dict(funcs='split', rows='part', lift='hw', tipcut='local', enr=dict(R1=2.5, R2=4.0, R1p=0.0, R2p=0.0))
VAR['Xbp'] = dict(funcs='split', rows='part', lift='hw', tipcut='local', band=True, enr=dict(R1=2.5, R2=4.0, R1p=0.0, R2p=0.0))
VAR['Xfp'] = dict(funcs='split', rows='part', lift='hw', band=True, enr=dict(R1=2.5, R2=4.0, R1p=0.0, R2p=0.0))
VAR['Xbq'] = dict(funcs='split', rows='part', lift='hw', tipcut='local', band='all', enr=dict(R1=2.5, R2=4.0, R1p=0.0, R2p=0.0))
VAR['Hq'] = dict(funcs='split', rows='part', lift='hw', tipcut='local', band='all')
VAR['HqC'] = dict(funcs='split', rows='part', lift='hw', tipcut='local', band='all', chamber=True)
VAR['Xbr'] = dict(funcs='split', rows='part', lift='hw', tipcut='share', band='all', enr=dict(R1=2.5, R2=4.0, R1p=0.0, R2p=0.0))
VAR['Xbr0'] = dict(funcs='split', rows='part', lift='hw', tipcut='share', enr=dict(R1=2.5, R2=4.0, R1p=0.0, R2p=0.0))
VAR['Hr'] = dict(funcs='split', rows='part', lift='hw', tipcut='share', band='all')
VAR['Hv'] = dict(funcs='split', rows='part', lift='hw', band='all')
