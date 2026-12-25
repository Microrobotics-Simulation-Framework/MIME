"""2-D cut-lattice Stokes model: Q2 lattice functions times a linear weight, rows 1, x, y a piece,
one optional normal function on each wet face.  One code in doubles ('d'), 80-bit ('l'), decimals ('m').

Fluid: n1 x + n2 y < c inside [-2,2]^2 (n1, n2 positive integers).  For small c > 0 a corner triangle T
(cell (0,0)) exists with legs c/n1, c/n2.  A superset system is assembled once; arms select parts of it.
"""
import sys, json
import numpy as np
from decimal import Decimal, getcontext

getcontext().prec = 60
NG = 8


class Num:
    def __init__(s, kind):
        s.kind = kind
        s.dt = {'d': np.float64, 'l': np.longdouble, 'm': object}[kind]

    def __call__(s, x):
        if s.kind == 'd':
            return float(x)
        if s.kind == 'l':
            return np.longdouble(str(x))
        return Decimal(str(x))

    def sqrt(s, x):
        if s.kind == 'm':
            return x.sqrt()
        return np.sqrt(x)

    def arr(s, lst):
        return np.array(lst, dtype=s.dt)

    def zeros(s, shape):
        z = np.empty(shape, dtype=s.dt)
        z[...] = s(0)
        return z


def gauss01(N, n=NG):
    x0, _ = np.polynomial.legendre.leggauss(n)
    xs, ws = [], []
    one = N(1)
    for xf in x0:
        x = N(repr(float(xf)))
        for _ in range(7):
            p0, p1 = one, x
            for k in range(2, n + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / N(k)
            dp = n * (x * p1 - p0) / (x * x - one)
            x = x - p1 / dp
        p0, p1 = one, x
        for k in range(2, n + 1):
            p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / N(k)
        dp = n * (x * p1 - p0) / (x * x - one)
        xs.append((x + one) / N(2))
        ws.append(one / ((one - x * x) * dp * dp))
    return N.arr(xs), N.arr(ws)


def L(a, xi):
    if a == 0:
        return 1 - 3 * xi + 2 * xi * xi, -3 + 4 * xi
    if a == 1:
        return 4 * xi - 4 * xi * xi, 4 - 8 * xi
    return 2 * xi * xi - xi, 4 * xi - 1


class Lat:
    def __init__(s, i, j, a, b):
        s.i, s.j, s.a, s.b = i, j, a, b

    def ev(s, X, Y):
        la, da = L(s.a, X - s.i)
        lb, db = L(s.b, Y - s.j)
        return la * lb, da * lb, la * db


class Own:
    """own functions of T in its box: xi eta times a bilinear Bernstein function"""
    def __init__(s, k, bx, by):
        s.k, s.bx, s.by = k, bx, by

    def ev(s, X, Y):
        xi, et = X / s.bx, Y / s.by
        fx, dfx = (xi, 1) if s.k % 2 else (1 - xi, -1)
        fy, dfy = (et, 1) if s.k // 2 else (1 - et, -1)
        v = xi * et * fx * fy
        dx = (et * fx * fy + xi * et * dfx * fy) / s.bx
        dy = (xi * fx * fy + xi * et * fx * dfy) / s.by
        return v, dx, dy


class Face:
    """normal function of a wet face: 4t(1-t) along the hull [a, a+l], profile across with depth l"""
    def __init__(s, orient, pos, a, l, side, prof):
        s.o, s.pos, s.a, s.l, s.side, s.prof = orient, pos, a, l, side, prof

    def ev(s, X, Y):
        T, S = (X, Y) if s.o == 'H' else (Y, X)
        t = (T - s.a) / s.l
        sg = s.side * (S - s.pos) / s.l
        P, dP = 4 * t * (1 - t), 4 * (1 - 2 * t) / s.l
        if s.prof == 'h':
            pr, dpr = 1 - sg, -1 + 0 * sg
        else:
            pr, dpr = (1 - sg) ** 3, -3 * (1 - sg) ** 2
        v, dT, dS = P * pr, dP * pr, P * dpr * s.side / s.l
        return (v, dT, dS) if s.o == 'H' else (v, dS, dT)


def clip(xa, xb, ya, yb, n1, n2, c):
    pts = [(xa, ya), (xb, ya), (xb, yb), (xa, yb)]
    g = [n1 * p[0] + n2 * p[1] - c for p in pts]
    out = []
    for k in range(4):
        p, q, gp, gq = pts[k], pts[(k + 1) % 4], g[k], g[(k + 1) % 4]
        if gp <= 0:
            out.append(p)
        if (gp < 0 and gq > 0) or (gp > 0 and gq < 0):
            t = gp / (gp - gq)
            out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return out


class Model:
    def __init__(s, kind, cstr, n=(2, 3), load=0, whole_extra=False):
        N = s.N = Num(kind)
        s.c = c = N(cstr)
        s.n1, s.n2 = n
        s.gx, s.gw = gauss01(N)
        s.load = load
        n1, n2 = n
        s.small = (c > 0) and (c < N(1) / N(4))
        s.T = (0, 0)
        # cells with fluid
        s.cells = [(i, j) for i in range(-2, 2) for j in range(-2, 2) if n1 * i + n2 * j < c]
        # edges: wet interval (a, l)
        s.edges = {}
        for i in range(-2, 2):
            for j0 in (-1, 0, 1):
                xs = (c - n2 * j0) / N(n1)
                if xs > i:
                    s.edges[('H', i, j0)] = (N(i), (xs - i) if xs < i + 1 else N(1))
        for i0 in (-1, 0, 1):
            for j in range(-2, 2):
                ys = (c - n1 * i0) / N(n2)
                if ys > j:
                    s.edges[('V', i0, j)] = (N(j), (ys - j) if ys < j + 1 else N(1))
        s.whole_extra = whole_extra
        # scalar shapes
        s.ids = {}
        s.comps = []
        s.assemble()

    def sid(s, key, comps):
        if key not in s.ids:
            s.ids[key] = len(s.comps)
            s.comps.append(comps)
        return s.ids[key]

    def cell_edges(s, i, j):
        return [(('H', i, j), (0, -1)), (('H', i, j + 1), (0, 1)), (('V', i, j), (-1, 0)), (('V', i + 1, j), (1, 0))]

    def local_shapes(s, i, j):
        """list of (shape, key, comps, rect or None)"""
        N = s.N
        res = []
        isT = s.small and (i, j) == s.T
        for a in range(3):
            for b in range(3):
                p, q = 2 * i + a, 2 * j + b
                if abs(p) == 4 or abs(q) == 4:
                    continue
                if isT and a >= 1 and b >= 1:
                    continue
                res.append((Lat(i, j, a, b), ('L', p, q), (0, 1), None))
        if isT:
            bx, by = s.c / N(s.n1), s.c / N(s.n2)
            for k in range(4):
                res.append((Own(k, bx, by), ('O', k), (0, 1), None))
        for (ek, nrm) in s.cell_edges(i, j):
            if ek not in s.edges:
                continue
            a, l = s.edges[ek]
            variants = [('h', l), ('c', l), ('cS', l * (2 - l)), ('hS', l * (2 - l))]
            if s.whole_extra and l != 1:
                variants.append(('cW', N(1)))
            for (pr, ll) in variants:
                if ek[0] == 'H':
                    side = 1 if ek[2] == j else -1
                    rect = (a, a + ll, N(j), j + ll) if side == 1 else (a, a + ll, (j + 1) - ll, N(j + 1))
                    sh = Face('H', ek[2], a, ll, side, pr[0])
                    comps = (1,)
                else:
                    side = 1 if ek[1] == i else -1
                    rect = (N(i), i + ll, a, a + ll) if side == 1 else ((i + 1) - ll, N(i + 1), a, a + ll)
                    sh = Face('V', ek[1], a, ll, side, pr[0])
                    comps = (0,)
                res.append((sh, ('F', ek, pr), comps, rect))
        return res

    def quad_poly(s, poly):
        N = s.N
        X, Y, W = [], [], []
        gx, gw = s.gx, s.gw
        U = np.repeat(gx, NG)
        V = np.tile(gx, NG)
        WW = np.repeat(gw, NG) * np.tile(gw, NG) * U
        p0 = poly[0]
        for k in range(1, len(poly) - 1):
            p1, p2 = poly[k], poly[k + 1]
            ax, ay, bx, by = p1[0] - p0[0], p1[1] - p0[1], p2[0] - p1[0], p2[1] - p1[1]
            det = ax * by - ay * bx
            X.append(p0[0] + U * ax + U * V * bx)
            Y.append(p0[1] + U * ay + U * V * by)
            W.append(WW * det)
        return np.concatenate(X), np.concatenate(Y), np.concatenate(W)

    def assemble(s):
        N = s.N
        n1, n2, c = s.n1, s.n2, s.c
        loc = {cell: s.local_shapes(*cell) for cell in s.cells}
        for cell in s.cells:
            for (sh, key, comps, rect) in loc[cell]:
                s.sid(key, comps)
        S = len(s.comps)
        s.Mxx, s.Mxy, s.Myy = N.zeros((S, S)), N.zeros((S, S)), N.zeros((S, S))
        s.Lf = N.zeros((S, 2))
        s.vol = {}
        s.FT = {}
        s.area = {}
        s.dv = {}
        lo = s.load
        for cell in s.cells:
            i, j = cell
            sh_list = loc[cell]
            xs, ys = [N(i), N(i + 1)], [N(j), N(j + 1)]
            for (sh, key, comps, rect) in sh_list:
                if rect is not None:
                    xs += [rect[0], rect[1]]
                    ys += [rect[2], rect[3]]
            xs = sorted(set(x for x in xs if i <= x <= i + 1))
            ys = sorted(set(y for y in ys if j <= y <= j + 1))
            vol = N.zeros(S)
            dvx, dvy = N.zeros(S), N.zeros(S)
            area = N(0)
            for kx in range(len(xs) - 1):
                for ky in range(len(ys) - 1):
                    xa, xb, ya, yb = xs[kx], xs[kx + 1], ys[ky], ys[ky + 1]
                    poly = clip(xa, xb, ya, yb, n1, n2, c)
                    if len(poly) < 3:
                        continue
                    X, Y, W = s.quad_poly(poly)
                    area = area + W.sum()
                    w = c - n1 * X - n2 * Y
                    idx, Gv, Gx, Gy = [], [], [], []
                    for (sh, key, comps, rect) in sh_list:
                        if rect is not None and not (xa >= rect[0] and xb <= rect[1] and ya >= rect[2] and yb <= rect[3]):
                            continue
                        v, dx, dy = sh.ev(X, Y)
                        idx.append(s.ids[key])
                        Gv.append(w * v)
                        Gx.append(w * dx - n1 * v)
                        Gy.append(w * dy - n2 * v)
                    idx = np.array(idx)
                    Gv, Gx, Gy = np.array(Gv, dtype=N.dt), np.array(Gx, dtype=N.dt), np.array(Gy, dtype=N.dt)
                    ii = np.ix_(idx, idx)
                    s.Mxx[ii] += (Gx * W) @ Gx.T
                    s.Mxy[ii] += (Gx * W) @ Gy.T
                    s.Myy[ii] += (Gy * W) @ Gy.T
                    if lo == 0:
                        fx, fy = 1 + 2 * Y, N(3) / N(10) - X
                    elif lo == 1:
                        fx, fy = Y, 1 + X / N(2)
                    else:
                        fx, fy = 1 - Y, X + Y
                    s.Lf[idx, 0] += Gv @ (W * fx)
                    s.Lf[idx, 1] += Gv @ (W * fy)
                    vol[idx] += Gv @ W
                    dvx[idx] += Gx @ W
                    dvy[idx] += Gy @ W
            s.vol[cell] = vol
            s.dv[cell] = (dvx, dvy)
            s.area[cell] = area
            # face terms: int over the wet part of q psi, q in 1, (x-x0)/bx, (y-y0)/by
            x0, y0, bx, by = s.box(cell)
            for (ek, nrm) in s.cell_edges(i, j):
                if ek not in s.edges or (ek[0] == 'H' and abs(ek[2]) == 2) or (ek[0] == 'V' and abs(ek[1]) == 2):
                    continue
                a, l = s.edges[ek]
                tt = a + l * s.gx
                if ek[0] == 'H':
                    X, Y = tt, N(ek[2]) + 0 * tt
                else:
                    X, Y = N(ek[1]) + 0 * tt, tt
                W = l * s.gw
                w = c - n1 * X - n2 * Y
                ft = N.zeros((3, S))
                for (sh, key, comps, rect) in sh_list:
                    if key[0] == 'O':
                        continue
                    if key[0] == 'F' and key[1] != ek:
                        continue
                    v, dx, dy = sh.ev(X, Y)
                    psi = w * v
                    k = s.ids[key]
                    ft[0, k] = (psi * W).sum()
                    ft[1, k] = (psi * W * (X - x0)).sum() / bx
                    ft[2, k] = (psi * W * (Y - y0)).sum() / by
                s.FT[(cell, ek)] = (ft, nrm)

    def box(s, cell):
        N = s.N
        if s.small and cell == s.T:
            return N(0), N(0), s.c / N(s.n1), s.c / N(s.n2)
        return N(cell[0]), N(cell[1]), N(1), N(1)

    # ---------- arms
    def wet_edges(s):
        return [e for e in s.edges if not ((e[0] == 'H' and abs(e[2]) == 2) or (e[0] == 'V' and abs(e[1]) == 2))]

    def solve(s, faces, R=True, O=True, uncounted=(), rows_out=(), check=False):
        """faces: list of (edge, prof) keys included. R, O: rows and own functions of T. uncounted: edges left out of rows."""
        N = s.N
        dofs = []
        for key, k in s.ids.items():
            if key[0] == 'O' and not O:
                continue
            if key[0] == 'F' and (key[1], key[2]) not in faces:
                continue
            for a in s.comps[k]:
                dofs.append((k, a))
        nd = len(dofs)
        ks = np.array([d[0] for d in dofs])
        as_ = np.array([d[1] for d in dofs])
        K = N.zeros((nd, nd))
        ix = np.ix_(ks, ks)
        Mxx, Mxy, Myy = s.Mxx[ix], s.Mxy[ix], s.Myy[ix]
        a0, a1 = (as_ == 0), (as_ == 1)
        m00, m11, m01, m10 = np.outer(a0, a0), np.outer(a1, a1), np.outer(a0, a1), np.outer(a1, a0)
        K[m00] = (2 * Mxx + Myy)[m00]
        K[m11] = (Mxx + 2 * Myy)[m11]
        K[m01] = (Mxy.T)[m01]
        K[m10] = Mxy[m10]
        F = N.arr([s.Lf[k, a] for (k, a) in dofs])
        rows = []
        tags = []
        for cell in s.cells:
            if s.small and cell == s.T and not R:
                continue
            if cell in rows_out:
                continue
            x0, y0, bx, by = s.box(cell)
            r = N.zeros((3, nd))
            nface = 0
            for (ek, nrm) in s.cell_edges(*cell):
                if (cell, ek) not in s.FT or ek in uncounted:
                    continue
                nface += 1
                ft, nrm = s.FT[(cell, ek)]
                a = 0 if nrm[0] != 0 else 1
                sgn = nrm[a]
                sel = (as_ == a)
                r[:, sel] += sgn * ft[:, ks[sel]]
            vol = s.vol[cell]
            r[1, a0] -= vol[ks[a0]] / bx
            r[2, a1] -= vol[ks[a1]] / by
            for q in range(3):
                if q == 0 and (cell == (-2, -2) or nface == 0):
                    continue
                rows.append(r[q])
                tags.append((cell, q))
        B = np.array(rows, dtype=N.dt)
        nr = B.shape[0]
        d = N.arr([1 / N.sqrt(K[k, k]) for k in range(nd)])
        Ks = K * np.outer(d, d)
        Bs = B * d
        rn = N.arr([1 / N.sqrt((Bs[k] * Bs[k]).sum()) for k in range(nr)])
        Bs = Bs * rn[:, None]
        A = N.zeros((nd + nr, nd + nr))
        A[:nd, :nd] = Ks
        A[:nd, nd:] = Bs.T
        A[nd:, :nd] = Bs
        rhs = N.zeros(nd + nr)
        rhs[:nd] = F * d
        x = lu_solve(A, rhs, N)
        u = x[:nd] * d
        E = (F * u).sum()
        out = dict(E=E, nd=nd, nr=nr)
        if check:
            out['rowres'] = max(abs(v) for v in (Bs @ x[:nd]))
            out['sym'] = max(abs(v) for v in (Ks - Ks.T).ravel())
            out['B'], out['dofs'], out['tags'], out['u'] = B, dofs, tags, u
        return out


def lu_solve(A, b, N):
    if N.kind == 'd':
        return np.linalg.solve(A, b)
    A = A.copy()
    b = b.copy()
    n = len(b)
    for k in range(n):
        col = A[k:, k]
        p = k + max(range(len(col)), key=lambda t: abs(col[t]))
        if p != k:
            A[[k, p]] = A[[p, k]]
            b[[k, p]] = b[[p, k]]
        f = A[k + 1:, k] / A[k, k]
        nz = np.nonzero(f != 0)[0]
        if len(nz):
            rr = k + 1 + nz
            A[rr, k:] -= np.outer(f[nz], A[k, k:])
            b[rr] -= f[nz] * b[k]
    x = N.zeros(n)
    for k in range(n - 1, -1, -1):
        x[k] = (b[k] - (A[k, k + 1:] * x[k + 1:]).sum()) / A[k, k]
    return x


def arms_pos(m):
    """c > 0: flips at the newborn T. returns dict name -> result"""
    f1, f2 = ('H', 0, 0), ('V', 0, 0)
    wet = m.wet_edges()
    allc = [(e, 'c') for e in wet]
    part = [(e, 'h') for e in wet if m.edges[e][1] != 1]
    no12 = lambda fs: [f for f in fs if f[0] not in (f1, f2)]
    no2 = lambda fs: [f for f in fs if f[0] != f2]
    A = {}
    A['present_in'] = m.solve([], True, True)
    A['present_out'] = m.solve([], False, False)
    A['v2_in'] = m.solve(allc, True, True)
    A['v2_out'] = m.solve(no12(allc), False, False)
    A['v2_plant'] = m.solve(no12(allc), True, True)
    A['v2_noR'] = m.solve(allc, False, True)
    A['v2_Fonly'] = m.solve(allc, False, False)
    A['v2_noO'] = m.solve(allc, True, False)
    A['v2_oneF_rowwhole'] = m.solve(no2(allc), True, True)
    A['v2_oneF_uncounted'] = m.solve(no2(allc), True, True, uncounted=(f2,))
    A['v2_noF_uncounted'] = m.solve(no12(allc), True, True, uncounted=(f1, f2))
    A['v2_Oonly'] = m.solve(no12(allc), False, True)
    alls = [(e, 'cS') for e in wet]
    A['v2s_in'] = m.solve(alls, True, True)
    A['v2s_out'] = m.solve(no12(alls), False, False)
    A['v2s_plant'] = m.solve(no12(alls), True, True)
    parts = [(e, 'hS') for e in wet if m.edges[e][1] != 1]
    A['v1s_in'] = m.solve(parts, True, True)
    A['v1s_out'] = m.solve(no12(parts), False, False)
    A['v1s_plant'] = m.solve(no12(parts), True, True)
    A['v1_in'] = m.solve(part, True, True)
    A['v1_out'] = m.solve(no12(part), False, False)
    A['v1_plant'] = m.solve(no12(part), True, True)
    return A


def arms_neg(m):
    """c < 0: the two nearly whole faces at the origin"""
    g1, g2 = ('H', -1, 0), ('V', 0, -1)
    wet = m.wet_edges()
    allc = [(e, 'c') for e in wet]
    part = [(e, 'h') for e in wet if m.edges[e][1] != 1]
    A = {}
    A['present'] = m.solve([])
    A['v2'] = m.solve(allc)
    if m.whole_extra:
        A['v2_aswhole'] = m.solve([(e, 'cW') if e in (g1, g2) else (e, 'c') for e in wet])
    A['v2s'] = m.solve([(e, 'cS') for e in wet])
    A['v2_dropwhole'] = m.solve([(e, 'c') for e in wet if e not in (g1, g2)])
    parts = [(e, 'hS') for e in wet if m.edges[e][1] != 1]
    A['v1s'] = m.solve(parts)
    A['v1s_wout'] = m.solve([f for f in parts if f[0] not in (g1, g2)])
    A['v1'] = m.solve(part)
    A['v1_wout'] = m.solve([f for f in part if f[0] not in (g1, g2)])
    return A


def main():
    kind, cstr = sys.argv[1], sys.argv[2]
    n = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (2, 3)
    load = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    neg = cstr.startswith('-')
    m = Model(kind, cstr, n, load, whole_extra=neg)
    A = arms_neg(m) if neg else arms_pos(m)
    for name, r in A.items():
        print(json.dumps(dict(kind=kind, c=cstr, n=n, load=load, arm=name, nd=r['nd'], nr=r['nr'], E=str(r['E']))))


if __name__ == '__main__':
    main()
