"""2-D Stokes on a fixed square lattice with cut cells: velocity = weight x Q2, own code.
Weight W = 1/(1 + h Phi), Phi = sum over walls of 1/distance. Bodies: convex polygons (counter-clockwise), boxes, plates, many-sided discs.
Every cell is cut into trapezoids by the polygons' edges (exact); integrals by Gauss points on them.
Pressure forms: 'P' three rows on each connected bit; 'F' one constant a bit, one gradient a cell, whole jump tied across wet faces."""
import numpy as np, numba as nb, scipy.sparse as sp, scipy.sparse.linalg as sla
G = {n: tuple(0.5 * (1 + np.array(a)) if i == 0 else 0.5 * np.array(a) for i, a in enumerate(np.polynomial.legendre.leggauss(n))) for n in range(1, 25)}

# ---------- shapes
def disc(c, r, n=64, ph=0.0, a=None):
    t = ph + 2 * np.pi * np.arange(n) / n
    return np.c_[c[0] + r * np.cos(t), c[1] + (r if a is None else a) * np.sin(t)]
def box(c, hx, hy, ang=0.0):
    q = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]], float)
    if ang: q = q @ np.array([[np.cos(ang), np.sin(ang)], [-np.sin(ang), np.cos(ang)]])
    return q + np.asarray(c, float)
def rot(p, c, ang):
    return (p - c) @ np.array([[np.cos(ang), np.sin(ang)], [-np.sin(ang), np.cos(ang)]]) + c

@nb.njit(cache=True)
def dist(P, off, b, x, y):
    """distance of (x,y) from polygon b and its gradient; b = -1..-4 the box walls"""
    best = 1e300; bx = by = 0.0
    i0, i1 = off[b], off[b + 1]
    for i in range(i0, i1):
        j = i + 1 if i + 1 < i1 else i0
        ax, ay = P[i, 0], P[i, 1]; ex, ey = P[j, 0] - ax, P[j, 1] - ay
        L2 = ex * ex + ey * ey; t = ((x - ax) * ex + (y - ay) * ey) / L2
        if 0.0 < t < 1.0:
            L = np.sqrt(L2); s = ((x - ax) * ey - (y - ay) * ex) / L   # outward distance, exact near the edge
            d = abs(s); gx = ey / L; gy = -ex / L
            if s < 0: continue
        else:
            t = 0.0 if t <= 0 else 1.0
            px, py = ax + t * ex, ay + t * ey; d = np.hypot(x - px, y - py)
            if d == 0: gx = gy = 0.0
            else: gx, gy = (x - px) / d, (y - py) / d
        if d < best: best, bx, by = d, gx, gy
    return best, bx, by

@nb.njit(cache=True)
def weight(P, off, x, y, h, L, D, Gx, Gy, hs):
    """W, its gradient; D, Gx, Gy: distances to every wall (bodies, then the 4 sides)"""
    m = len(off) - 1
    for b in range(m): D[b], Gx[b], Gy[b] = dist(P, off, b, x, y)
    D[m] = x; Gx[m] = 1; Gy[m] = 0; D[m + 1] = L - x; Gx[m + 1] = -1; Gy[m + 1] = 0
    D[m + 2] = y; Gx[m + 2] = 0; Gy[m + 2] = 1; D[m + 3] = L - y; Gx[m + 3] = 0; Gy[m + 3] = -1
    s = 1.0; sx = 0.0; sy = 0.0
    for b in range(m + 4):
        d = max(D[b], 1e-300); s += h / d
    W = 1.0 / s
    for b in range(m + 4):
        d = max(D[b], 1e-300); q = W / d; sx += h * q * q * Gx[b]; sy += h * q * q * Gy[b]
    return W, sx, sy

@nb.njit(cache=True)
def lift(b, W, D, Gx, Gy, h):
    """h Phi_b W and its gradient, without cancelling terms"""
    d = max(D[b], 1e-300); q = W / d
    o = 1.0; tx = 0.0; ty = 0.0
    for c in range(len(D)):
        if c != b:
            e = max(D[c], 1e-300); o += h / e; tx += h * Gx[c] * (q / e) * (W / e) * h; ty += h * Gy[c] * (q / e) * (W / e) * h
    return h * q, -h * q * q * o * Gx[b] + tx, -h * q * q * o * Gy[b] + ty

@nb.njit(cache=True)
def q2(x, y, x0, y0, hx, hy, N, Nx, Ny):
    a = (x - x0) / hx; c = (y - y0) / hy
    A = (( 1 - a) * (1 - 2 * a), 4 * a * (1 - a), a * (2 * a - 1)); dA = (4 * a - 3, 4 - 8 * a, 4 * a - 1)
    C = (( 1 - c) * (1 - 2 * c), 4 * c * (1 - c), c * (2 * c - 1)); dC = (4 * c - 3, 4 - 8 * c, 4 * c - 1)
    for j in range(3):
        for i in range(3):
            k = 3 * j + i; N[k] = A[i] * C[j]; Nx[k] = dA[i] * C[j] / hx; Ny[k] = A[i] * dC[j] / hy

@nb.njit(cache=True)
def vol_bit(T, P, off, h, L, x0, y0, hx, hy, mv, cen, gx, gw, xc, yc, ax, ay):
    """T: trapezoids (xl, xr, bl, br, tl, tr) of one bit. Local functions: 9 x-parts, 9 y-parts, then 3 rigid motions of each body in mv.
    Returns K (2 eps:eps), mass matrix, and - int u.grad q for q = 1, (x-xc)/ax, (y-yc)/ay"""
    n = 18 + 3 * len(mv); K = np.zeros((n, n)); Mm = np.zeros((n, n)); B = np.zeros((3, n))
    m = len(off) - 1; D = np.zeros(m + 4); Gx = np.zeros(m + 4); Gy = np.zeros(m + 4)
    N = np.zeros(9); Nx = np.zeros(9); Ny = np.zeros(9)
    u = np.zeros((n, 2)); e = np.zeros((n, 3)); r2 = np.sqrt(2.0)
    for t in range(len(T)):
        xl, xr, bl, br, tl, tr = T[t]
        for i in range(len(gx)):
            s = gx[i]; x = xl + (xr - xl) * s; yb = bl + (br - bl) * s; yt = tl + (tr - tl) * s
            for j in range(len(gx)):
                y = yb + (yt - yb) * gx[j]; w = gw[i] * gw[j] * (xr - xl) * (yt - yb)
                if w <= 0: continue
                W, Wx, Wy = weight(P, off, x, y, h, L, D, Gx, Gy, None)
                q2(x, y, x0, y0, hx, hy, N, Nx, Ny)
                for k in range(9):
                    v = W * N[k]; vx = Wx * N[k] + W * Nx[k]; vy = Wy * N[k] + W * Ny[k]
                    u[k, 0] = v; u[k, 1] = 0; u[k + 9, 0] = 0; u[k + 9, 1] = v
                    e[k, 0] = r2 * vx; e[k, 1] = 0; e[k, 2] = vy
                    e[k + 9, 0] = 0; e[k + 9, 1] = r2 * vy; e[k + 9, 2] = vx
                for q in range(len(mv)):
                    s_, sx, sy = lift(mv[q], W, D, Gx, Gy, h); k = 18 + 3 * q; rx = x - cen[q, 0]; ry = y - cen[q, 1]
                    u[k, 0] = s_; u[k, 1] = 0; e[k, 0] = r2 * sx; e[k, 1] = 0; e[k, 2] = sy
                    u[k + 1, 0] = 0; u[k + 1, 1] = s_; e[k + 1, 0] = 0; e[k + 1, 1] = r2 * sy; e[k + 1, 2] = sx
                    u[k + 2, 0] = -s_ * ry; u[k + 2, 1] = s_ * rx
                    e[k + 2, 0] = -r2 * sx * ry; e[k + 2, 1] = r2 * sy * rx; e[k + 2, 2] = -sy * ry + sx * rx
                for a in range(n):
                    B[1, a] -= w * u[a, 0] / ax; B[2, a] -= w * u[a, 1] / ay
                    for c in range(a + 1):
                        K[a, c] += w * (e[a, 0] * e[c, 0] + e[a, 1] * e[c, 1] + e[a, 2] * e[c, 2])
                        Mm[a, c] += w * (u[a, 0] * u[c, 0] + u[a, 1] * u[c, 1])
    for a in range(n):
        for c in range(a): K[c, a] = K[a, c]; Mm[c, a] = Mm[a, c]
    return K, Mm, B

@nb.njit(cache=True)
def face_int(ax_, xf, s0, s1, P, off, h, L, x0, y0, hx, hy, mv, cen, gx, gw, xc, yc, ax, ay):
    """int over the wet stretch [s0,s1] of face (ax_=0: x = xf) of q u_n for the cell with corner x0,y0 (n = +axis); also the points"""
    n = 18 + 3 * len(mv); B = np.zeros((3, n)); m = len(off) - 1
    D = np.zeros(m + 4); Gx = np.zeros(m + 4); Gy = np.zeros(m + 4); N = np.zeros(9); Nx = np.zeros(9); Ny = np.zeros(9)
    for i in range(len(gx)):
        s = s0 + (s1 - s0) * gx[i]; w = gw[i] * (s1 - s0)
        x, y = (xf, s) if ax_ == 0 else (s, xf)
        W, Wx, Wy = weight(P, off, x, y, h, L, D, Gx, Gy, None); q2(x, y, x0, y0, hx, hy, N, Nx, Ny)
        q = (1.0, (x - xc) / ax, (y - yc) / ay)
        for a in range(3):
            for k in range(9): B[a, k + 9 * ax_] += w * q[a] * W * N[k]
            for z in range(len(mv)):
                s_, sx, sy = lift(mv[z], W, D, Gx, Gy, h); k = 18 + 3 * z
                B[a, k + ax_] += w * q[a] * s_
                B[a, k + 2] += w * q[a] * s_ * ((x - cen[z, 0]) if ax_ else -(y - cen[z, 1]))
    return B

@nb.njit(cache=True)
def face_W(ax_, xf, s0, s1, P, off, h, L, gx):
    m = len(off) - 1; D = np.zeros(m + 4); Gx = np.zeros(m + 4); Gy = np.zeros(m + 4); o = np.zeros(len(gx))
    for i in range(len(gx)):
        s = s0 + (s1 - s0) * gx[i]; x, y = (xf, s) if ax_ == 0 else (s, xf)
        o[i] = weight(P, off, x, y, h, L, D, Gx, Gy, None)[0]
    return o

# ---------- cutting
def span(poly, c, ax):
    """stretch of the line {coordinate ax = c} inside a convex polygon: (lo, edge, hi, edge) or None"""
    a = poly[:, ax] - c; n = len(poly); hit = []
    for i in range(n):
        j = (i + 1) % n; u, v = a[i], a[j]
        if (u <= 0 < v) or (v <= 0 < u):
            t = u / (u - v); hit.append((poly[i, 1 - ax] + t * (poly[j, 1 - ax] - poly[i, 1 - ax]), i))
    if len(hit) < 2: return None
    hit.sort(); return hit[0][0], hit[0][1], hit[-1][0], hit[-1][1]

def edge_y(poly, i, x):
    p, q = poly[i], poly[(i + 1) % len(poly)]
    if x == p[0]: return p[1]
    if x == q[0]: return q[1]
    return p[1] + (x - p[0]) / (q[0] - p[0]) * (q[1] - p[1])

def corners(p):
    e = np.roll(p, -1, 0) - p; e = e / np.hypot(*e.T)[:, None]; b = np.roll(e, 1, 0); k = (e * b).sum(1) < 0.9; k[[p[:, 0].argmin(), p[:, 0].argmax(), p[:, 1].argmin(), p[:, 1].argmax()]] = True; return p[k]

def cut_cell(bodies, bb, X0, X1, Y0, Y1, old=(), cor=()):
    """list of trapezoids [xl,xr,bl,br,tl,tr], labels (bottom, top), connected-bit numbers. label: ('c',) cell side or (body, edge)"""
    near = [b for b in range(len(bodies)) if bb[b][0] < X1 and bb[b][1] > X0 and bb[b][2] < Y1 and bb[b][3] > Y0]
    H = Y1 - Y0; hy = sorted(set(q[1] for q in cor if Y0 < q[1] < Y1))
    if not near and not old and not hy and not any(X0 < q[0] < X1 for q in cor): return [[X0, X1, Y0, Y0, Y1, Y1]], [(('c',), ('c',))], [0]
    pol = [bodies[b] for b in near] + list(old); nn = len(near)
    br = [X0, X1] + [q[0] for q in cor if X0 < q[0] < X1]
    for p in pol:
        br += [x for x, y in p if X0 < x < X1 and Y0 <= y <= Y1]
        for Y in (Y0, Y1, *hy):
            s = span(p, Y, 1)
            if s: br += [x for x in (s[0], s[2]) if X0 < x < X1]
    if old:
        for p in pol[:nn]:
            for q in old: br += [x for x, y in cross(p, q) if X0 < x < X1 and Y0 <= y <= Y1]
    br = sorted(set(br)); T = []; lab = []; col = []
    for xl, xr in zip(br[:-1], br[1:]):
        if xr - xl < 1e-15: continue
        xm = 0.5 * (xl + xr); wet = [(Y0, ('c',), Y1, ('c',))]
        for z, b in enumerate(near):
            s = span(bodies[b], xm, 0)
            if s is None or s[2] <= Y0 or s[0] >= Y1: continue
            new = []
            for lo, ll, hi, lh in wet:
                if s[2] <= lo or s[0] >= hi: new.append((lo, ll, hi, lh)); continue
                if s[0] > lo: new.append((lo, ll, s[0], (b, s[1])))
                if s[2] < hi: new.append((s[2], (b, s[3]), hi, lh))
            wet = new
        def at(l, side, x):
            if l[0] == 'c': return Y0 if side == 0 else Y1
            if l[0] == 'h': return l[1]
            return min(max(edge_y(bodies[l[0]] if l[0] >= 0 else old[-l[0] - 1], l[1], x), Y0), Y1)
        ids = []
        for lo, ll, hi, lh in wet:
            cuts = [(lo, ll)]
            ex = [(y, ('h', y)) for y in hy]
            for z, q in enumerate(old):
                s = span(q, xm, 0)
                if s: ex += [(s[0], (-z - 1, s[1])), (s[2], (-z - 1, s[3]))]
            for y, l in sorted(ex):
                if lo < y < hi: cuts.append((y, l))
            cuts.append((hi, lh)); first = None
            for (ya, la), (yb, lb) in zip(cuts[:-1], cuts[1:]):
                T.append([xl, xr, at(la, 0, xl), at(la, 0, xr), at(lb, 1, xl), at(lb, 1, xr)]); lab.append((la, lb)); ids.append((len(T) - 1, first)); first = 1
        col.append(ids)
    par = list(range(len(T)))
    def f(i):
        while par[i] != i: i = par[i]
        return i
    for ids in col:
        for (a, _), (b, c) in zip(ids[:-1], ids[1:]):
            if c: par[f(b)] = f(a)
    for A, B in zip(col[:-1], col[1:]):
        for a, _ in A:
            for b, _ in B:
                if min(T[a][5], T[b][4]) - max(T[a][3], T[b][2]) > 1e-15: par[f(b)] = f(a)
    r = sorted(set(f(i) for i in range(len(T))))
    return T, lab, [r.index(f(i)) for i in range(len(T))]

def cross(p, q):
    a = p; b = np.roll(p, -1, 0) - p; c = q; d = np.roll(q, -1, 0) - q
    den = b[:, None, 0] * d[None, :, 1] - b[:, None, 1] * d[None, :, 0]
    r = c[None] - a[:, None]
    with np.errstate(all='ignore'):
        t = (r[..., 0] * d[None, :, 1] - r[..., 1] * d[None, :, 0]) / den; s = (r[..., 0] * b[:, None, 1] - r[..., 1] * b[:, None, 0]) / den
    i, j = np.nonzero((t >= 0) & (t <= 1) & (s >= 0) & (s <= 1)); return a[i] + t[i, j][:, None] * b[i]

class Sys: pass

def assemble(bodies, N=8, L=1.0, moving=(0,), cen=None, form='F', gam=0.1, split=False, M=0.0, nq=8, nf=16, lines=None, hw=None, pairtie=None, ftie=None, old=(), nomass=True, ltot=True):
    """lines: (xs, ys) of a graded lattice (reference runs only); hw: the weight's length (default the cell)"""
    xs, ys = lines if lines is not None else (np.arange(N + 1) * L / N,) * 2
    h = hw or L / N; nx, ny = len(xs) - 1, len(ys) - 1
    bodies = [np.asarray(b, float) for b in bodies]; mv = np.array(moving, dtype=np.int64)
    cen = np.array([bodies[b].mean(0) for b in moving]) if cen is None else np.asarray(cen, float)
    cen = cen.reshape(-1, 2)
    P = np.vstack(bodies) if bodies else np.zeros((0, 2)); off = np.array([0] + list(np.cumsum([len(b) for b in bodies])), dtype=np.int64)
    bb = [(b[:, 0].min(), b[:, 0].max(), b[:, 1].min(), b[:, 1].max()) for b in bodies]; obb = [(b[:, 0].min(), b[:, 0].max(), b[:, 1].min(), b[:, 1].max()) for b in old]
    gx, gw = G[nq]; fx, fw = G[nf]; S = Sys(); S.h = h
    cor = [q for p in bodies for q in corners(p)]
    cells = {}; bits = []            # bits: (cell, number)
    for j in range(ny):
        for i in range(nx):
            o = [old[z] for z in range(len(old)) if obb[z][0] < xs[i + 1] and obb[z][1] > xs[i] and obb[z][2] < ys[j + 1] and obb[z][3] > ys[j]]
            T, lab, id_ = cut_cell(bodies, bb, xs[i], xs[i + 1], ys[j], ys[j + 1], o, cor)
            if not T: continue
            T = np.array(T); id_ = np.array(id_); ks = []
            for k in range(id_.max() + 1): ks.append(len(bits)); bits.append(((i, j), k))
            cells[i, j] = (T, lab, id_, ks)
    nb_ = len(bits); S.bits = bits; S.cells = cells
    ar = np.zeros(nb_); cxy = np.zeros((nb_, 2)); ext = np.zeros((nb_, 4))
    for (T, lab, id_, ks) in cells.values():
        for k, g in enumerate(ks):
            t = T[id_ == k]; x = t[:, 0:2] @ np.array([0.5, 0.5]); w = t[:, 1] - t[:, 0]; hl = t[:, 4] - t[:, 2]; hr = t[:, 5] - t[:, 3]
            a = w * (hl + hr) / 2; A = max(a.sum(), 1e-300); ar[g] = A
            xi = np.where(hl + hr > 0, (hl + 2 * hr) / (3 * np.maximum(hl + hr, 1e-300)), .5); ym = (t[:, 2] + t[:, 3] + t[:, 4] + t[:, 5]) / 4
            ext[g] = t[:, 0].min(), t[:, 1].max(), t[:, 2:4].min(), t[:, 4:6].max()
            cxy[g] = min(max((a * (t[:, 0] + w * xi)).sum() / A, ext[g, 0]), ext[g, 1]), min(max((a * ym).sum() / A, ext[g, 2]), ext[g, 3])
    S.area = ar
    # wet stretches of the faces
    F = []; walls = []
    def match(cell, ax_, side, s0, s1):
        T, lab, id_, ks = cells[cell]; m = 0.5 * (s0 + s1); i, j = cell; best = None
        for t in range(len(T)):
            if ax_ == 0:
                if side == 1 and T[t, 1] == xs[i + 1]: lo, hi = T[t, 3], T[t, 5]
                elif side == 0 and T[t, 0] == xs[i]: lo, hi = T[t, 2], T[t, 4]
                else: continue
            else:
                if lab[t][side] != ('c',): continue
                lo, hi = T[t, 0], T[t, 1]
            d = max(lo - m, m - hi, 0)
            if best is None or d < best[0]: best = (d, ks[id_[t]])
        return None if best is None else best[1]
    S.miss = 0; S.facelen = {}
    for ax_ in (0, 1):
        for i in range(nx + (ax_ == 0)):
            for j in range(ny + (ax_ == 1)):
                xf, a, b = (xs[i], ys[j], ys[j + 1]) if ax_ == 0 else (ys[j], xs[i], xs[i + 1])
                wet = [(a, b)]
                for z, p in enumerate(bodies):
                    q = bb[z][2 * ax_:2 * ax_ + 2] if ax_ == 0 else bb[z][2:4]
                    if not (q[0] < xf < q[1]): continue
                    s = span(p, xf, ax_)
                    if s is None: continue
                    new = []
                    for lo, hi in wet:
                        if s[2] <= lo or s[0] >= hi: new.append((lo, hi)); continue
                        if s[0] > lo: new.append((lo, s[0]))
                        if s[2] < hi: new.append((s[2], hi))
                    wet = new
                lo_c = (i - 1, j) if ax_ == 0 else (i, j - 1); hi_c = (i, j)
                wet = [(p, q) for lo, hi in wet for z in [sorted({lo, hi} | {c[1 - ax_] for c in cor if lo < c[1 - ax_] < hi})] for p, q in zip(z[:-1], z[1:])]
                for s0, s1 in wet:
                    if s1 - s0 < 1e-15: continue
                    A = match(lo_c, ax_, 1, s0, s1) if lo_c in cells else None; B = match(hi_c, ax_, 0, s0, s1) if hi_c in cells else None
                    bd = (ax_ == 0 and i in (0, nx)) or (ax_ == 1 and j in (0, ny))
                    if bd: continue               # velocity 0 on the box
                    if A is None or B is None: S.miss += 1; continue
                    F.append((ax_, xf, s0, s1, A, B, (ax_, i, j)))
    S.F = F
    # unknowns
    node = {}; par = {}
    def find(k):
        while par[k] != k: k = par[k]
        return k
    def nodes(c): return [(2 * c[0] + a, 2 * c[1] + b) for b in range(3) for a in range(3)]
    for g, (c, k) in enumerate(bits):
        for n in nodes(c): par[(n, g if split else 0)] = (n, g if split else 0)
    if split:
        for c, (T, lab, id_, ks) in cells.items(): pass
        for (ax_, xf, s0, s1, A, B, _) in F:
            for n in set(nodes(bits[A][0])) & set(nodes(bits[B][0])):
                a, b = find((n, A)), find((n, B))
                if a != b: par[b] = a
    roots = {}
    for k in par: roots.setdefault(find(k), len(roots))
    nn = len(roots); S.nn = nn; S.dof = [np.array([roots[find((n, g if split else 0))] for n in nodes(c)]) for g, (c, k) in enumerate(bits)]
    S.nodepos = np.zeros((nn, 2)); 
    for k in par: S.nodepos[roots[find(k)]] = k[0]
    nu = 2 * nn; nl = 3 * len(mv); one = np.ones(1)
    # pressure basis: local (1, x, y) of each bit -> unknowns
    cid = {c: k for k, c in enumerate(cells)}; nc = len(cells)
    if form in 'PB': npr = 3 * nb_; pid = [np.array([3 * g, 3 * g + 1, 3 * g + 2]) for g in range(nb_)]
    else: npr = nb_ + 2 * nc; pid = [np.array([g, nb_ + 2 * cid[c], nb_ + 2 * cid[c] + 1]) for g, (c, k) in enumerate(bits)]
    org = np.zeros((nb_, 4))
    for c, (T, lab, id_, ks) in cells.items():
        A = ar[ks].sum(); x = (ar[ks][:, None] * cxy[ks]).sum(0) / A; e = ext[ks]
        for g in ks:
            if form in 'PB': org[g] = *cxy[g], max(ext[g, 1] - ext[g, 0], 1e-300), max(ext[g, 3] - ext[g, 2], 1e-300)
            else: org[g] = *x, e[:, 1].max() - e[:, 0].min(), e[:, 3].max() - e[:, 2].min()
    S.org = org; S.pid = pid
    KI = []; KJ = []; KV = []; MV = []; BI = []; BJ = []; BV = []; Kl = np.zeros((nu, nl)); Ml = np.zeros((nu, nl)); Kll = np.zeros((nl, nl)); Mll = np.zeros((nl, nl)); Bl = np.zeros((npr, nl))
    S.loc = []
    def addB(g, B):
        d = np.r_[S.dof[g], S.dof[g] + nn]; BI.append(np.repeat(pid[g], 18)); BJ.append(np.tile(d, 3)); BV.append(B[:, :18].ravel()); Bl[pid[g]] += B[:, 18:]
    for c, (T, lab, id_, ks) in cells.items():
        i, j = c
        for k, g in enumerate(ks):
            Kb, Mb, B = vol_bit(T[id_ == k], P, off, h, L, xs[i], ys[j], xs[i + 1] - xs[i], ys[j + 1] - ys[j], mv, cen, gx, gw, *org[g])
            d = np.r_[S.dof[g], S.dof[g] + nn]; KI.append(np.repeat(d, 18)); KJ.append(np.tile(d, 18)); KV.append(Kb[:18, :18].ravel()); MV.append(Mb[:18, :18].ravel())
            np.add.at(Kl, d, Kb[:18, 18:]); np.add.at(Ml, d, Mb[:18, 18:]); Kll += Kb[18:, 18:]; Mll += Mb[18:, 18:]
            addB(g, B)
        # moving walls: int q U.n (n out of the fluid) on every wall piece of a moving body
        for z, b in enumerate(moving):
            if not (bb[b][0] <= xs[i + 1] and bb[b][1] >= xs[i] and bb[b][2] <= ys[j + 1] and bb[b][3] >= ys[j]): continue
            for t in range(len(T)):
                xl, xr = T[t, :2]
                for side in (0, 1):
                    l = lab[t][side]
                    if l[0] == b: wall(Bl, T[t, 2 + 2 * side], T[t, 3 + 2 * side], xl, xr, 1 - 2 * side, pid[ks[id_[t]]], org[ks[id_[t]]], cen[z], 3 * z)
            p = bodies[b]
            for e in range(len(p)):
                p0, p1 = p[e], p[(e + 1) % len(p)]
                if p0[0] == p1[0] and xs[i] <= p0[0] <= xs[i + 1]:
                    up = p1[1] > p0[1]              # outward of the body = +x if up; the fluid lies there
                    for t in range(len(T)):
                        if up and T[t, 0] == p0[0]: lo, hi = T[t, 2], T[t, 4]
                        elif not up and T[t, 1] == p0[0]: lo, hi = T[t, 3], T[t, 5]
                        else: continue
                        lo = max(lo, min(p0[1], p1[1])); hi = min(hi, max(p0[1], p1[1]))
                        if hi <= lo: continue
                        g = ks[id_[t]]; 
                        for q, w in zip(*G[3]):
                            y = lo + (hi - lo) * q; Q = np.array([1, (p0[0] - org[g, 0]) / org[g, 2], (y - org[g, 1]) / org[g, 3]]) * w * (hi - lo) * (-1 if up else 1)
                            Bl[pid[g], 3 * z] += Q; Bl[pid[g], 3 * z + 2] -= Q * (y - cen[z, 1])
    CI = []; CJ = []; CV = []; S.ties = []; S.big = []
    flen = {}
    for f in F:
        W = face_W(*f[:4], P, off, h, L, fx) if form != 'P' else None
        for g, s in ((f[4], 1.0), (f[5], -1.0)):
            i, j = bits[g][0]
            addB(g, s * face_int(*f[:4], P, off, h, L, xs[i], ys[j], xs[i + 1] - xs[i], ys[j + 1] - ys[j], mv, cen, fx, fw, *org[g]))
        if form != 'P':
            ds = fw * (f[3] - f[2]); a = flen.setdefault(f[6] if ltot else f, [0.0, 0.0]); a[0] += (W * ds).sum(); a[1] += (W * W * ds).sum()
    if form != 'P':
        carea = {c: ar[v[3]].sum() for c, v in cells.items()}
        for f in F:
            ax_, xf, s0, s1, A, B, key = f; m, m2 = flen[key if ltot else f]; l = m * m / m2; ci, cj = bits[A][0], bits[B][0]
            full = sum((xs[c[0] + 1] - xs[c[0]]) * (ys[c[1] + 1] - ys[c[1]]) for c in (ci, cj)); dry = max(1 - (carea[ci] + carea[cj]) / full, 0.0) if form in 'FB' else 1.0
            if dry < 1e-14: continue
            W = face_W(ax_, xf, s0, s1, P, off, h, L, fx); s = s0 + (s1 - s0) * fx; x, y = (np.full(nf, xf), s) if ax_ == 0 else (s, np.full(nf, xf))
            J = np.zeros((nf, 6))
            for q, g, sg in ((0, A, 1), (3, B, -1)): J[:, q] = sg; J[:, q + 1] = sg * (x - org[g, 0]) / org[g, 2]; J[:, q + 2] = sg * (y - org[g, 1]) / org[g, 3]
            C = gam * l * dry / (1 + M * l * l) * (J.T * (fw * (s1 - s0) * W)) @ J
            d = np.r_[pid[A], pid[B]]; CI.append(np.repeat(d, 6)); CJ.append(np.tile(d, 6)); CV.append(C.ravel()); S.ties.append((f, d, C))
        if pairtie is not None:
            for c, (T, lab, id_, ks) in cells.items():
                for a in range(len(ks)):
                    for b in range(a):
                        k = pairtie(S, c, ks[a], ks[b], xs, ys, bodies, h) * gam / (1 + M * h * h)
                        if k and form == 'F': S.big.append(((ks[a], ks[b]), (1., -1.), k))
                        if k and form == 'B':      # the whole polynomials, mean square over the cell
                            xc, yc = (xs[c[0]] + xs[c[0] + 1]) / 2, (ys[c[1]] + ys[c[1] + 1]) / 2; va, vb = [np.array([[1, (xc - org[g, 0]) / org[g, 2], (yc - org[g, 1]) / org[g, 3]], [0, h / org[g, 2] / 12 ** .5, 0], [0, 0, h / org[g, 3] / 12 ** .5]]) for g in (ks[a], ks[b])]
                            for q in range(3): S.big.append((np.r_[pid[ks[a]], pid[ks[b]]], np.r_[va[q], -vb[q]], k))
    cat = lambda q, t=float: np.concatenate(q) if q else np.zeros(0, t)
    S.K = sp.csr_matrix((cat(KV), (cat(KI, int), cat(KJ, int))), (nu, nu)); S.Mm = sp.csr_matrix((cat(MV), (cat(KI, int), cat(KJ, int))), (nu, nu))
    S.B = sp.csr_matrix((cat(BV), (cat(BI, int), cat(BJ, int))), (npr, nu)); S.C = sp.csr_matrix((cat(CV), (cat(CI, int), cat(CJ, int))), (npr, npr))
    S.Kl, S.Ml, S.Kll, S.Mll, S.Bl = Kl, Ml, Kll, Mll, Bl; S.M = M; S.nu, S.npr, S.nl = nu, npr, nl; S.form = form
    S.fbig = []
    if ftie is not None and split: S.fbig = ftie(S, nodes, xs, ys, bodies, h)
    # connected regions of the fluid
    p = list(range(nb_))
    def ff(i):
        while p[i] != i: i = p[i]
        return i
    for f in F: p[ff(f[5])] = ff(f[4])
    S.region = np.array([ff(i) for i in range(nb_)]); S.par = (P, off, L, mv, cen, xs, ys); return S

def wall(Bl, y0, y1, xl, xr, sg, pid, org, cen, k):
    """bottom (sg=1) or top (sg=-1) side of a trapezoid, a wall of the moving body: adds int q U.n, n out of the fluid"""
    sl = y1 - y0
    for q, w in zip(*G[3]):
        x = xl + (xr - xl) * q; y = y0 + sl * q
        nx, ny = sg * sl * w, -sg * (xr - xl) * w           # normal x length
        Q = np.array([1, (x - org[0]) / org[2], (y - org[1]) / org[3]])
        Bl[pid, k] += Q * nx; Bl[pid, k + 1] += Q * ny; Bl[pid, k + 2] += Q * (-(y - cen[1]) * nx + (x - cen[0]) * ny)

def solve(S, U=None, fu=None, refine=2, f_l=None):
    """drag matrix R (energy form) for the unit motions, or the march's step when fu (load on the functions) is given for one motion U"""
    A = (S.K + S.M * S.Mm).tocsr(); Al = S.Kl + S.M * S.Ml; All = S.Kll + S.M * S.Mll
    if U is None: rhs = -np.vstack([Al, S.Bl])
    else: rhs = -np.vstack([Al, S.Bl]) @ np.asarray(U, float)[:, None]
    if fu is not None: rhs[:S.nu, 0] += fu
    d = np.sqrt(np.maximum(A.diagonal(), 0)); dead = d < 1e-150; du = np.where(dead, 0, 1 / np.where(dead, 1, d))
    Bs = sp.diags(1.0 / np.maximum(np.sqrt(np.asarray((S.B @ sp.diags(du)).power(2).sum(1)).ravel() + S.C.diagonal()), 1e-150))
    D = sp.diags(np.r_[du, Bs.diagonal()]); pin = np.zeros(S.npr)
    con = {}
    for g, r in enumerate(S.region):
        if r not in con or S.area[g] > S.area[con[r]]: con[r] = g
    e = 1 / Bs.diagonal()
    for g in con.values(): k = S.pid[g][0]; pin[k] = e[k] ** 2
    KK = sp.bmat([[A + sp.diags(np.where(dead, 1.0, 0)), S.B.T], [S.B, -S.C - sp.diags(pin)]]).tocsc()
    if S.big:                      # strong ties by their own flux y: p_a - p_b = y / k
        nb_ = len(S.big); E = sp.csc_matrix((-np.concatenate([q[1] for q in S.big]), (S.nu + np.concatenate([q[0] for q in S.big]).astype(int), np.repeat(np.arange(nb_), [len(q[0]) for q in S.big]))), (KK.shape[0], nb_))
        ky = np.array([q[2] for q in S.big]); sy = np.array([min(np.sqrt(k), min(e[a_] / abs(v_) for a_, v_ in zip(a, v) if v_)) for a, v, k in S.big])
        KK = sp.bmat([[KK, E], [E.T, sp.diags(1 / ky)]]).tocsc(); D = sp.diags(np.r_[D.diagonal(), sy]); rhs = np.vstack([rhs, np.zeros((nb_, rhs.shape[1]))])
    if S.fbig:                     # ties of the two unknowns of a node
        nb_ = len(S.fbig); E = sp.csc_matrix((np.tile([1., -1.], nb_), (np.array([q[:2] for q in S.fbig]).ravel(), np.repeat(np.arange(nb_), 2))), (KK.shape[0], nb_)); ky = np.array([q[2] for q in S.fbig]) 
        sy = np.array([min(np.sqrt(k), 1 / max(du[a], du[b])) for a, b, k in S.fbig]); KK = sp.bmat([[KK, E], [E.T, sp.diags(-1 / ky)]]).tocsc(); D = sp.diags(np.r_[D.diagonal(), sy]); rhs = np.vstack([rhs, np.zeros((nb_, rhs.shape[1]))])
    As = (D @ KK @ D).tocsc()
    dd = D.diagonal()
    lu = sla.splu(As, permc_spec='COLAMD', diag_pivot_thresh=1.0); r = D @ rhs; x = lu.solve(r)
    for _ in range(refine): x += lu.solve(r - As @ x)
    S.res = np.abs(r - As @ x).max() / max(np.abs(r).max(), 1e-300); X = D @ x; S.u, S.p, S.y = X[:S.nu], X[S.nu:S.nu + S.npr], X[S.nu + S.npr:]
    S.pinned = pin
    if U is None: R = All + Al.T @ S.u + S.Bl.T @ S.p; return R
    return (All @ np.asarray(U, float) + (Al.T @ S.u + S.Bl.T @ S.p)[:, 0])

def drag(bodies, **k):
    S = assemble(bodies, **k); return solve(S), S
