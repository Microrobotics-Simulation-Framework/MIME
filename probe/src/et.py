"""2-D Stokes on a fixed Q2 lattice with weighted functions; thin axis-aligned solids; tip enrichment.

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
                 n=7, mu=1.0, Lmin=6, planted=False, tipcut=False, tipbreak=True, xch=None):
        s.N, s.h, s.Nx, s.Ny = N, 1.0 / N, int(round(Lx * N)), N
        s.Lx = s.Nx * s.h
        s.solids = [tuple(q) for q in solids]
        s.nb = max([q[4] for q in s.solids] + [0])
        s.funcs, s.rows, s.lift, s.chamber, s.enr, s.n, s.mu = funcs, rows, lift, chamber, enr, n, mu
        s.tips = list(tips) if enr else []
        s.planted = planted
        s.tipcut = tipcut
        s.xch = xch
        s.tipbreak = tipbreak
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
        s.tipcells = {}
        for (i, j), ids in cell_r.items():
            if not ids:
                continue
            tk = s._tipcell(i, j) if s.xch else None
            if s.rows == 'cell':
                groups = [ids]
            elif tk is not None:
                groups = s._groups(ids, xcuts=[s.alltips[tk][0]])
                yt_ = s.alltips[tk][1]
                if len(groups) == 2 and all(any(rects[r][4] >= yt_ for r in g) for g in groups):
                    s.tipcells[(i, j)] = tk       # a strip of fluid beside the wall on both sides, joined under the tip
                else:
                    groups = s._groups(ids)
            elif s.rows == 'p0' and s.tipcut:
                groups = s._groups(ids, cuts=[t[1] for t in s.alltips])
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

    def _tipcell(s, i, j):
        for k, (xc, yt, up) in enumerate(s.alltips):
            if up > 0 and s.xl[i] < xc < s.xl[i + 1] and s.yl[j] < yt < s.yl[j + 1]:
                return k
        return None

    def _groups(s, ids, cuts=(), xcuts=()):
        u = UF(ids)
        st = set(ids)
        for r in ids:
            for q in s.adj[r]:
                if xcuts and any((s.rects[r][3] == c and s.rects[q][2] == c) or (s.rects[r][2] == c and s.rects[q][3] == c) for c in xcuts):
                    continue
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
        s.nU, s.nE = nu, ecount
        for key in s.necomp:
            s.necomp[key] = (s.necomp[key][0] + nu, s.necomp[key][1])
        s.nS = nu + ecount + s.nb          # scalar functions; lifts last
        # rows
        s.prow = []       # part -> list of (row0, tip or -1, Eref)
        nr = 0
        s.ew = 1 if s.rows == 'p0' else 3      # rows in a set: 'p0' = row 1 for each part, rows x, y for each cell
        s.cellxy = {}
        for p, g in enumerate(s.parts):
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
        s.pairs, s.cdiag, s.ties = [], np.zeros(nr), []
        if s.xch and s.xch.get('flux'):
            s._ties()
        elif s.xch:
            s._exchange()

    def _exchange(s):
        """Row pairs (a, b) -> (a + b hard, a - b with a compliance), and compliances of single rows."""
        h, X = s.h, s.xch
        area = lambda g: sum((s.rects[r][3] - s.rects[r][2]) * (s.rects[r][5] - s.rects[r][4]) for r in g)
        bycell = {}
        for p, g in enumerate(s.parts):
            bycell.setdefault(s.rects[g[0]][:2], []).append(p)
        unit = h * h / s.mu
        used = set()
        for (i, j), k in s.tipcells.items():
            pa, pb = bycell[(i, j)]
            xc, yt, up = s.alltips[k]
            f = (yt - s.yl[j]) / h
            fa, fb = (area([r for r in s.parts[p] if s.rects[r][4] >= yt]) for p in (pa, pb))    # the strips beside the wall
            phi = 4 * fa * fb / (fa + fb) ** 2 if X.get('phifac') else 1.0
            if X.get('hard'):
                c = 0.0
            else:
                with np.errstate(divide='ignore'):
                    c = min(X['kap'] * f ** X['m'] / (1 - f) ** X['nn'] / phi, 1e200)
            used |= {pa, pb}
            for m in range(3):
                ra, rb = s.prow[pa][0][0] + m, s.prow[pb][0][0] + m
                s.pairs.append((ra, rb))
                s.cdiag[rb] = c * unit
        k3 = X.get('kap3', 0.0)
        if k3:
            for (i, j), ps in bycell.items():
                if len(ps) < 2 or (i, j) in s.tipcells:
                    continue
                tot = sum(area(s.parts[p]) for p in ps)
                for p in ps:
                    g = s.parts[p]
                    c = min(k3 * (tot / area(g) - 1), 1e200)
                    r0 = s.prow[p][0][0]
                    s.cdiag[r0 + 1] = s.cdiag[r0 + 2] = c * unit
                    lo = min(s.rects[r][2] for r in g) == s.xl[i]
                    hi = max(s.rects[r][3] for r in g) == s.xl[i + 1]
                    if lo == hi:
                        continue
                    xf = s.xl[i] if lo else s.xl[i + 1]
                    pn = None
                    for key, lst in s.edges.items():
                        if key[0] == 'v' and key[1] == xf and len(lst) == 2:
                            q1, q2_ = lst[0][0], lst[1][0]
                            if s.part_of[q1] == p or s.part_of[q2_] == p:
                                pn = s.part_of[q2_] if s.part_of[q1] == p else s.part_of[q1]
                                break
                    if pn is None or pn in used or len(bycell[s.rects[s.parts[pn][0]][:2]]) > 1:
                        continue
                    used |= {p, pn}
                    s.pairs.append((s.prow[pn][0][0], r0))
                    s.cdiag[r0] = c * unit

    def _ties(s):
        """Exchange volumes: ties (row a, row b or -1, c) meaning row a + g = 0, row b - g = 0, energy g^2 / (2 c h^2 / mu)."""
        h, X = s.h, s.xch
        area = lambda g: sum((s.rects[r][3] - s.rects[r][2]) * (s.rects[r][5] - s.rects[r][4]) for r in g)
        bycell = {}
        for p, g in enumerate(s.parts):
            bycell.setdefault(s.rects[g[0]][:2], []).append(p)
        k3 = X.get('kap3', 0.0)

        def side_ties(p, i, c):
            g = s.parts[p]
            r0 = s.prow[p][0][0]
            lo = min(s.rects[r][2] for r in g) == s.xl[i]
            hi = max(s.rects[r][3] for r in g) == s.xl[i + 1]
            pn = None
            if lo != hi:
                xf = s.xl[i] if lo else s.xl[i + 1]
                for key, lst in s.edges.items():
                    if key[0] == 'v' and key[1] == xf and len(lst) == 2:
                        q1, q2_ = lst[0][0], lst[1][0]
                        if s.part_of[q1] == p or s.part_of[q2_] == p:
                            pn = s.part_of[q2_] if s.part_of[q1] == p else s.part_of[q1]
                            break
            if pn is not None:
                s.ties.append((r0, s.prow[pn][0][0], c))
            s.ties.append((r0 + 1, -1, c))
            s.ties.append((r0 + 2, -1, c))

        for (i, j), ps in bycell.items():
            if (i, j) in s.tipcells:
                xc, yt, up = s.alltips[s.tipcells[(i, j)]]
                f = (yt - s.yl[j]) / h
                st = [area([r for r in s.parts[p] if s.rects[r][4] >= yt]) for p in ps]
                phi = [v / sum(st) for v in st]
                rho = [v / area(s.parts[p]) for v, p in zip(st, ps)]
                with np.errstate(divide='ignore'):
                    cT = 0.0 if X.get('hard') else X['kap'] / 4 * f ** X['m'] / (1 - f) ** X['nn'] / (4 * phi[0] * phi[1] if X.get('phifac') else 1.0)
                for m in range(3):
                    s.ties.append((s.prow[ps[0]][0][0] + m, s.prow[ps[1]][0][0] + m, cT))
                if k3 and X.get('sep'):
                    tot = sum(area(s.parts[p]) for p in ps)
                    for p in ps:      # a side's own softness only as far as the side is separate from the other
                        side_ties(p, i, k3 * (tot / area(s.parts[p]) - 1) / (1 + 4 * cT) ** 2)
                elif k3:
                    for p, ph, rh in zip(ps, phi, rho):
                        side_ties(p, i, k3 * (1 / ph - 1) * rh ** X.get('p', 3))
            elif len(ps) >= 2 and k3:
                tot = sum(area(s.parts[p]) for p in ps)
                for p in ps:
                    side_ties(p, i, k3 * (tot / area(s.parts[p]) - 1))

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
        if s.xch:
            ci, cj = s.rects[r][:2]
            a, b, c, d = s.xl[ci], s.xl[ci + 1], s.yl[cj], s.yl[cj + 1]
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
        for (row0, k, ref) in s.prow[p]:
            if k < 0:
                for m, (q, qx, qy) in enumerate(base):
                    out.append((row0 + m, q, qx, qy))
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
        if s.pairs:
            T = sp.lil_matrix((s.nR, s.nR))
            T.setdiag(1.0)
            for ra, rb in s.pairs:
                T[ra, rb] = 1.0
                T[rb, ra] = 1.0
                T[rb, rb] = -1.0
            T = T.tocsr()
            B = (T @ B).tocsr()
            for ra, rb in s.pairs:
                za, zb = Z[ra].copy(), Z[rb].copy()
                Z[ra], Z[rb] = .5 * (za + zb), .5 * (za - zb)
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
        if dead.any() or ridge or s.cdiag.any():
            C22 = sp.csr_matrix((dead.astype(float) - (np.where(erow, gam if dual else ridge, ridge) + np.minimum(s.cdiag / rs ** 2, 1e200)) * (~dead), (np.arange(s.nR), np.arange(s.nR))), shape=(s.nR, s.nR))
            C22.eliminate_zeros()
        if ridge:
            As = As + ridge * sp.identity(As.shape[0], format='csr')
        if s.ties:
            ng = len(s.ties)
            ei, ej, ev, gd = [], [], [], np.zeros(ng)
            unit = s.h * s.h / s.mu
            for e, (ra, rb, c) in enumerate(s.ties):
                sc = min(rs[ra], rs[rb]) if rb >= 0 else rs[ra]
                ei.append(ra); ej.append(e); ev.append(sc / rs[ra])
                if rb >= 0:
                    ei.append(rb); ej.append(e); ev.append(-sc / rs[rb])
                with np.errstate(divide='ignore', over='ignore'):
                    gd[e] = min(sc * sc / (c * unit), 1e200) if c > 0 else 1e200
            Es = sp.csr_matrix((ev, (ei, ej)), shape=(s.nR, ng))
            KKT = sp.bmat([[As, Bs.T, None, None], [Bs, C22, Zs, Es], [None, Zs.T, None, None], [None, Es.T, None, sp.diags(gd)]], format='csc')
        else:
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

_X = dict(R1=2.5, R2=4.0, R1p=0.0, R2p=0.0)
VAR['W'] = dict(funcs='split', rows='part', lift='hw', enr=_X, xch=dict(kap=1.0, m=2, nn=2))
VAR['W1'] = dict(funcs='split', rows='part', lift='hw', enr=_X, xch=dict(kap=1.0, m=1, nn=1))
VAR['Wa'] = dict(funcs='split', rows='part', lift='hw', enr=_X, xch=dict(kap=0.1, m=2, nn=2))
VAR['Wb'] = dict(funcs='split', rows='part', lift='hw', enr=_X, xch=dict(kap=10.0, m=2, nn=2))
VAR['Wh'] = dict(funcs='split', rows='part', lift='hw', enr=_X, xch=dict(hard=True))
VAR['WC'] = dict(funcs='split', rows='part', lift='hw', chamber=True, enr=_X, xch=dict(kap=1.0, m=2, nn=2))
VAR['V'] = dict(funcs='split', rows='part', lift='hw', enr=_X, xch=dict(kap=1.0, m=2, nn=2, kap3=1.0, phifac=True))
VAR['VC'] = dict(funcs='split', rows='part', lift='hw', chamber=True, enr=_X, xch=dict(kap=1.0, m=2, nn=2, kap3=1.0, phifac=True))
VAR['Vn'] = dict(funcs='split', rows='part', lift='hw', xch=dict(kap=1.0, m=2, nn=2, kap3=1.0, phifac=True))

VAR['Uw'] = dict(funcs='split', rows='part', lift='hw', enr=_X, xch=dict(flux=True, kap=1.0, m=2, nn=2))
VAR['U'] = dict(funcs='split', rows='part', lift='hw', enr=_X, xch=dict(flux=True, kap=1.0, m=2, nn=2, kap3=1.0, phifac=True))
VAR['UC'] = dict(funcs='split', rows='part', lift='hw', chamber=True, enr=_X, xch=dict(flux=True, kap=1.0, m=2, nn=2, kap3=1.0, phifac=True))
VAR['Ua'] = dict(funcs='split', rows='part', lift='hw', enr=_X, xch=dict(flux=True, kap=0.1, m=2, nn=2, kap3=0.1, phifac=True))
VAR['Ub'] = dict(funcs='split', rows='part', lift='hw', enr=_X, xch=dict(flux=True, kap=10.0, m=2, nn=2, kap3=10.0, phifac=True))
VAR['U2'] = dict(funcs='split', rows='part', lift='hw', enr=_X, xch=dict(flux=True, kap=1.0, m=2, nn=2, kap3=1.0, phifac=True, p=2))
VAR['Un'] = dict(funcs='split', rows='part', lift='hw', xch=dict(flux=True, kap=1.0, m=2, nn=2, kap3=1.0, phifac=True))
VAR['Uh'] = dict(funcs='split', rows='part', lift='hw', enr=_X, xch=dict(flux=True, hard=True, kap3=1.0, phifac=True))
VAR['T'] = dict(funcs='split', rows='part', lift='hw', enr=_X, xch=dict(flux=True, kap=1.0, m=2, nn=2, kap3=1.0, phifac=True, sep=True))
VAR['TC'] = dict(funcs='split', rows='part', lift='hw', chamber=True, enr=_X, xch=dict(flux=True, kap=1.0, m=2, nn=2, kap3=1.0, phifac=True, sep=True))
VAR['Th'] = dict(funcs='split', rows='part', lift='hw', enr=_X, xch=dict(flux=True, hard=True, kap3=1.0, phifac=True, sep=True))
