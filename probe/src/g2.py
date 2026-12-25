"""2-D slow flow about one rigid ellipse in a closed box, cut-cell Q2 lattice functions times a wall factor,
cell volume rows, direct solve. Every quantity of the geometry may be complex, so that one evaluation with a tiny
imaginary part gives a derivative free of subtraction. Decisions (sorting, wet or dry) use real parts only.
Polynomials (functions, row moments, row scales) are fixed in space: they are built once from the real pose (Disc)
and reused at the complex one. Only the wall factor, the lift, the points and the wet faces move."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sl

re = np.real
ARC = [False]                                                     # True: heights by the angle on the outline (one outline only)
BASE = dict(X=0.13, Y=0.21, th=0.4, a=1.6, b=1.1, mu1=1.0, mu2=1.0, yb=-1.4, xL=-4.63, xR=5.41, yB=-4.27, yT=4.58, rho=0.0)


def gauss(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1), 0.5 * w


class Curve:
    """ellipse as a quadratic form q11 dx^2 + 2 q12 dx dy + q22 dy^2 = 1"""
    def __init__(s, X, Y, th, a, b):
        c, t = np.cos(th), np.sin(th)
        s.X, s.Y, s.a, s.b = X, Y, a, b
        s.q11 = c * c / a**2 + t * t / b**2
        s.q22 = t * t / a**2 + c * c / b**2
        s.q12 = c * t * (1 / a**2 - 1 / b**2)

    def phi(s, x, y):
        dx, dy = x - s.X, y - s.Y
        return s.q11 * dx * dx + 2 * s.q12 * dx * dy + s.q22 * dy * dy - 1

    def xs(s, y):
        """two x roots at height y (real part of the discriminant decides)"""
        dy = y - s.Y
        D = (s.q12 * dy)**2 - s.q11 * (s.q22 * dy * dy - 1)
        ok = re(D) > 0
        r = np.sqrt(np.where(ok, D, 0))
        return ok, s.X + (-s.q12 * dy - r) / s.q11, s.X + (-s.q12 * dy + r) / s.q11

    def ys(s, x):
        dx = x - s.X
        D = (s.q12 * dx)**2 - s.q22 * (s.q11 * dx * dx - 1)
        if not re(D) > 0:
            return []
        r = np.sqrt(D)
        return [s.Y + (-s.q12 * dx - r) / s.q22, s.Y + (-s.q12 * dx + r) / s.q22]

    def ext(s):
        dy = np.sqrt(s.q11 / (s.q11 * s.q22 - s.q12**2))
        return [(s.X - s.q12 * v / s.q11, s.Y + v) for v in (-dy, dy)]

    def ext_x(s):
        dx = np.sqrt(s.q22 / (s.q11 * s.q22 - s.q12**2))
        return [(s.X + v, s.Y - s.q12 * v / s.q22) for v in (-dx, dx)]


def circ2(c, d):
    """crossings of two circles of one radius (used only with an old outline)"""
    ex, ey = d.X - c.X, d.Y - c.Y
    D2 = ex * ex + ey * ey
    if not 0 < re(D2) < 4 * re(c.a)**2:
        return []
    t = np.sqrt(c.a**2 / D2 - 0.25)
    return [(c.X + ex / 2 - v * ey, c.Y + ey / 2 + v * ex) for v in (-t, t)]


class Geo:
    def __init__(s, p, h, old=None):
        s.p, s.h = p, h
        s.two = re(p['mu1']) != re(p['mu2'])
        s.c = Curve(p['X'], p['Y'], p['th'], p['a'], p['b'])
        s.old = old
        s.cur = [s.c] + ([old] if old is not None else [])
        s.dt = complex if any(isinstance(v, complex) for v in p.values()) or (old is not None and any(isinstance(v, complex) for v in (old.X, old.Y))) else float
        s.pairs = circ2(s.c, old) if old is not None else []

    def fields(s, x, y):
        """w, wx, wy, q, qx, qy: wall factor and share of the body in the lift; Phi = 1/distance-like sums"""
        p, c, h = s.p, s.c, s.h
        dx, dy = x - c.X, y - c.Y
        f = c.phi(x, y)
        gx, gy = 2 * (c.q11 * dx + c.q12 * dy), 2 * (c.q12 * dx + c.q22 * dy)
        g2 = gx * gx + gy * gy
        g = np.sqrt(g2)
        hx, hy = 2 * (gx * c.q11 + gy * c.q12) / g, 2 * (gx * c.q12 + gy * c.q22) / g      # grad |grad f|
        # sb = f/g is the body's distance-like number (0 on the body); walls: Pw = sum 1/s
        sb = f / g
        sx, sy = gx / g - f * hx / g2, gy / g - f * hy / g2
        a = [x - p['xL'], p['xR'] - x, y - p['yB'], p['yT'] - y]
        Pw = 1 / a[0] + 1 / a[1] + 1 / a[2] + 1 / a[3]
        Px, Py = -1 / a[0]**2 + 1 / a[1]**2, -1 / a[2]**2 + 1 / a[3]**2
        # w = 1/(1 + h(1/sb + Pw)) = sb/(sb + h + h sb Pw);  q = (1/sb)/(1/sb + Pw) = 1/(1 + sb Pw)
        d = sb + h + h * sb * Pw
        w = sb / d
        e = 1 / (1 + sb * Pw)
        out = [w]
        for sj, Pj in ((sx, Px), (sy, Py)):
            out.append(h * (sj - sb * sb * Pj) / d**2)
        out.append(e)
        for sj, Pj in ((sx, Px), (sy, Py)):
            out.append(-(sj * Pw + sb * Pj) * e * e)
        return out

    def V(s, x, y):
        o, i = np.zeros_like(x), np.ones_like(x)
        return np.stack([i, o, -(y - s.c.Y)]), np.stack([o, i, x - s.c.X])

    def rect(s, r):
        p = s.p
        x0, x1, y0, y1 = max(r[0], p['xL']), min(r[1], p['xR']), max(r[2], p['yB']), min(r[3], p['yT'])
        return (x0, x1, y0, y1) if x1 > x0 and y1 > y0 else None

    def vol(s, r, n, lines=((), ())):
        """points and weights of (cell less body); list of (x, y, W, material, inside old outline).
        lines: more vertical (x) and level (y) lines to cut along, at real or complex places"""
        R = s.rect(r)
        if R is None:
            return []
        x0, x1, y0, y1 = R
        gx, gw = n
        br = [y0, y1]
        if s.two and y0 < re(s.p['yb']) < y1:
            br.append(s.p['yb'])
        cur = []
        for c in s.cur:
            b = []
            for xx in (x0, x1):
                b += [v for v in c.ys(xx) if y0 < re(v) < y1]
            b += [v for (u, v) in c.ext() if y0 < re(v) < y1 and x0 < re(u) < x1]
            br += b
            cur.append(c)
        vl = [v for v in lines[0] if x0 < re(v) < x1]
        br += [v for v in lines[1] if y0 < re(v) < y1]
        for u in vl:
            for c in s.cur:
                br += [v for v in c.ys(u) if y0 < re(v) < y1]
        br += [v for (u, v) in s.pairs if y0 < re(v) < y1 and x0 < re(u) < x1]
        br.sort(key=re)
        out = []
        for lo, hi in zip(br[:-1], br[1:]):
            L = hi - lo
            if not re(L) > 0:
                continue
            m = re(lo + L / 2)
            ends = [(x0, None, x0), (x1, None, x1)] + [(re(u), None, u) for u in vl]
            for k, c in enumerate(cur):
                ok, u, v = c.xs(np.array(m))
                if ok:
                    ends += [(re(z), k, j) for j, z in enumerate((u, v)) if x0 < re(z) < x1]
            ends.sort(key=lambda z: re(z[0]))
            y = lo + L * gx**2 * (3 - 2 * gx)
            wy = L * gw * 6 * gx * (1 - gx)
            if ARC[0] and len(cur) == 1:
                yt = [v for (u, v) in s.c.ext()]
                D = (yt[1] - yt[0]) / 2
                if any(z[1] is not None for z in ends):
                    th = []
                    for v in (lo, hi):
                        if re(v) == re(yt[0]) or re(v) == re(yt[1]):
                            th.append(np.pi / 2 if re(v) == re(yt[1]) else -np.pi / 2)
                            continue
                        u = (v - s.c.Y) / D
                        a = np.arcsin(re(u))
                        th.append(a + 1j * np.imag(u) / np.cos(a) if s.dt is complex else a)
                    q = th[0] + (th[1] - th[0]) * gx
                    y = s.c.Y + D * np.sin(q)
                    wy = D * np.cos(q) * (th[1] - th[0]) * gw
                else:
                    y, wy = lo + L * gx, L * gw
            cv = [c.xs(y) for c in cur]
            ev = [(np.full(len(y), z[2], s.dt) if z[1] is None else cv[z[1]][1 + z[2]]) for z in ends]
            for i in range(len(ends) - 1):
                xm = re(ends[i][0] + ends[i + 1][0]) / 2
                if re(s.c.phi(xm, m)) <= 0:
                    continue
                l = ev[i + 1] - ev[i]
                P = (ev[i][:, None] + l[:, None] * gx).ravel()
                W = ((l * wy)[:, None] * gw).ravel()
                ino = s.old is not None and re(s.old.phi(xm, m)) < 0
                out.append((P, np.repeat(y, len(gx)), W, 1 if not s.two or m > re(s.p['yb']) else 2, ino))
        return out

    def face(s, d, c0, t0, t1, n):
        """edge x_d = c0, t in [t0, t1] -> wet (t, W), in the body (t, W)"""
        p = s.p
        lo, hi, wl, wh = (p['yB'], p['yT'], p['xL'], p['xR']) if d == 0 else (p['xL'], p['xR'], p['yB'], p['yT'])
        t0, t1 = max(t0, lo), min(t1, hi)
        E = np.zeros(0, s.dt)
        if not t1 > t0 or not wl < c0 < wh:
            return (E, E), (E, E)
        if d == 0:
            z = s.c.ys(c0)
        else:
            ok, u, v = s.c.xs(np.array(c0))
            z = [u, v] if ok else []
        br = sorted([t0, t1] + [v for v in z if t0 < re(v) < t1], key=re)
        o = [([], []), ([], [])]
        for a, b in zip(br[:-1], br[1:]):
            m = re(a + b) / 2
            ph = s.c.phi(c0, m) if d == 0 else s.c.phi(m, c0)
            k = 0 if re(ph) > 0 else 1
            o[k][0].append(a + (b - a) * n[0])
            o[k][1].append((b - a) * n[1])
        return tuple(tuple(np.concatenate(v) if v else E for v in q) for q in o)


def merge(q):
    """pieces of one kind joined; each point keeps its piece's middle, which decides what is on there"""
    G = {}
    for X, Y, W, m, ino in q:
        G.setdefault((m, ino), []).append((X, Y, W, np.full(len(X), re(X).mean()), np.full(len(X), re(Y).mean())))
    return [tuple(np.concatenate([v[i] for v in L]) for i in range(3)) + k + (tuple(np.concatenate([v[i] for v in L]) for i in (3, 4)),) for k, L in G.items()]


def q2(t):
    return np.stack([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)]), np.stack([4 * t - 3, 4 - 8 * t, 4 * t - 1])


def box1(x, zlo, zhi, a, l, x0, h):
    deg = 2 - zlo - zhi
    t = (x - a) / l
    o = 0 * t
    if deg == 2:
        B, dB = np.stack([(1 - t)**2, 2 * t * (1 - t), t * t]), np.stack([-2 * (1 - t), 2 - 4 * t, 2 * t]) / l
    elif deg == 1:
        B, dB = np.stack([1 - t, t]), np.stack([o - 1, o + 1]) / l
    else:
        B, dB = np.stack([o + 1]), np.stack([o])
    if zlo:
        s = 1 / (a + l - x0)
        B, dB = B * (x - x0) * s, dB * (x - x0) * s + B * s
    if zhi:
        s = 1 / (x0 + h - a)
        B, dB = B * (x0 + h - x) * s, dB * (x0 + h - x) * s - B * s
    return B, dB


class Leaf:
    pass


HW = {0: (1, 0, 0), 1: (3 / 8, 3 / 4, -1 / 8), 2: (0, 1, 0), 3: (-1 / 8, 3 / 4, 3 / 8), 4: (0, 0, 1)}


class Disc:
    """leaves, functions and frozen polynomials at one real pose. fine: set of whole cells (i, j) split into four."""
    def __init__(s, p, h=1.0, fine=(), n=8, nf=10, drop=(), org=(0.0, 0.0), hat=False, mv=True, face=None, always=False):
        s.h, s.fine, s.org, s.hat, s.mv = h, set(fine), org, hat, mv
        assert not (hat and (fine or face))
        s.n, s.nf = gauss(n), gauss(nf)
        s.p0 = {k: float(re(v)) for k, v in p.items()}
        g = Geo(s.p0, h)
        s.two = s.p0['mu2'] != s.p0['mu1']
        i0, i1 = int(np.floor((s.p0['xL'] - org[0]) / h)), int(np.ceil((s.p0['xR'] - org[0]) / h))
        j0, j1 = int(np.floor((s.p0['yB'] - org[1]) / h)), int(np.ceil((s.p0['yT'] - org[1]) / h))
        s.L = {}
        for i in range(i0, i1):
            for j in range(j0, j1):
                for k in ([(0, i, j)] if (i, j) not in s.fine else [(1, 2 * i + a, 2 * j + b) for a in (0, 1) for b in (0, 1)]):
                    H = h / 2**k[0]
                    x0, y0 = org[0] + k[1] * H, org[1] + k[2] * H
                    q = g.vol((x0, x0 + H, y0, y0 + H), s.n)
                    if not q or not sum(v[2].sum() for v in q) > 0:
                        continue
                    l = Leaf()
                    l.k, l.H, l.x0, l.y0 = k, H, x0, y0
                    X, Y = np.concatenate([v[0] for v in q]), np.concatenate([v[1] for v in q])
                    l.box = (X.min(), X.max() - X.min(), Y.min(), Y.max() - Y.min())
                    l.area = sum(v[2].sum() for v in q)
                    l.mats = sorted({v[3] for v in q})
                    l.mom = {}
                    for m in l.mats:
                        W = np.concatenate([v[2] for v in q if v[3] == m])
                        Xm, Ym = np.concatenate([v[0] for v in q if v[3] == m]), np.concatenate([v[1] for v in q if v[3] == m])
                        l.mom[m] = (W @ Xm / W.sum(), W @ Ym / W.sum(), max(np.ptp(Xm), 1e-300), max(np.ptp(Ym), 1e-300), W.sum())
                    s.L[k] = l
        # keys of local nodes, with hanging ones from the coarser wet neighbour
        cnt, hk = {}, set()                                      # always: hanging also beside a dry coarse cell
        for k, l in s.L.items():
            f = 2 - k[0]                                         # node step in units of h/4
            l.T, l.keys, l.hang = np.zeros((9, 0)), [], np.zeros(9, bool)
            T = {}
            for a in range(3):
                for b in range(3):
                    n2 = [(2 * k[1] + a) * f, (2 * k[2] + b) * f]
                    lst = [((n2[0], n2[1]), 1.0)]
                    if k[0] == 1:
                        for d in (0, 1):
                            aa = (a, b)[d]
                            if aa == 1 or n2[d] % 4:
                                continue
                            c = [k[1] >> 1, k[2] >> 1]
                            c[d] += -1 if aa == 0 else 1
                            if ((0, c[0], c[1]) in s.L or (always and (c[0], c[1]) not in s.fine)) and n2[1 - d] % 2:
                                e = 1 - d
                                o = 4 * c[e]
                                wt = HW[n2[e] - o]
                                lst = []
                                for q_ in range(3):
                                    m = [0, 0]
                                    m[d], m[e] = n2[d], o + 2 * q_
                                    lst.append((tuple(m), wt[q_]))
                                l.hang[3 * a + b] = True
                                hk |= {q_[0] for q_ in lst if q_[1]}
                    for kk, v in lst:
                        T.setdefault(kk, np.zeros(9))[3 * a + b] += v
            l.keys = sorted(T)
            l.T = np.array([T[kk] for kk in l.keys])
            for kk in l.keys:
                cnt[kk] = cnt.get(kk, 0) + 1
        s.ids, n_ = {}, 0
        for kk in sorted(cnt):
            if cnt[kk] >= 2 or kk in hk:
                s.ids[kk] = n_
                n_ += 1
        for k, l in s.L.items():
            f = 2 - k[0]
            sh = np.array([[l.hang[3 * a + b] or ((2 * k[1] + a) * f, (2 * k[2] + b) * f) in s.ids for b in range(3)] for a in range(3)])
            l.zx, l.zy = (int(sh[0].all()), int(sh[2].all())), (int(sh[:, 0].all()), int(sh[:, 2].all()))
            u = [i for i, kk in enumerate(l.keys) if kk in s.ids]
            l.Ts = l.T[u]
            l.id = [s.ids[l.keys[i]] for i in u]
            l.nown = 9 - int(sh.sum())
            on = lambda a, b: (a == 0 and l.zx[0]) or (a == 2 and l.zx[1]) or (b == 0 and l.zy[0]) or (b == 2 and l.zy[1])
            cond = [(a, b) for a in range(3) for b in range(3) if sh[a, b] and not on(a, b)]
            nf_ = (3 - sum(l.zx)) * (3 - sum(l.zy))
            assert nf_ == l.nown + len(cond), (k, sh)
            l.C = None
            if l.nown:
                if cond:
                    C = s.cand(l, np.array([l.x0 + a * l.H / 2 for a, b in cond]), np.array([l.y0 + b * l.H / 2 for a, b in cond]))[0].T
                    C = C / np.linalg.norm(C, axis=1)[:, None]
                    l.C = np.linalg.qr(C.T, mode='complete')[0][:, len(cond):].T
                l.id = l.id + list(range(n_, n_ + l.nown))
                n_ += l.nown
        s.rid = {}
        if s.two:                                                # ridge functions k(y) psi_j on leaves cut by the flat face
            for k, l in s.L.items():
                l.rid = []
                if len(l.mats) == 2 or l.y0 < s.p0['yb'] < l.y0 + l.H:
                    for a in range(3):
                        for b in range(3):
                            kk = ('r', 2 * k[1] + a, 2 * k[2] + b)
                            if kk not in s.rid:
                                s.rid[kk] = n_
                                n_ += 1
                            l.rid.append(s.rid[kk])
                    l.id = l.id + l.rid
        s.nn = n_
        s.face, s.F = face, []
        assert not (face and s.two)
        for l in s.L.values():
            l.fb, l.fpos = [], {}
        if face:
            s.faces(g)
        s.nu = 2 * n_ + len(s.F)
        s.rows = []
        full = [k for k in s.L]
        far = max(full, key=lambda k: (s.L[k].area / s.L[k].H**2 > 0.999, abs(s.L[k].x0 - s.p0['X']) + abs(s.L[k].y0 - s.p0['Y'])))
        s.far = far
        for k, l in s.L.items():
            l.rows = [(m, r) for m in l.mats for r in range(3) if not (k == far and m == l.mats[0] and r == 0) and (k, r) not in drop and k not in drop]
            l.rw = np.arange(len(s.rows), len(s.rows) + len(l.rows))
            s.rows += [(k,) + q for q in l.rows]
        if hat:                                                  # rows by lattice vertex: integral of hat x divergence
            vs = sorted({(k[1] + a, k[2] + b) for k in s.L for a in (0, 1) for b in (0, 1)})
            vs.remove((far[1], far[2]))
            s.rows = vs
            at = {v: i for i, v in enumerate(vs)}
            for k, l in s.L.items():
                q = [(a, b) for a in (0, 1) for b in (0, 1) if (k[1] + a, k[2] + b) in at]
                l.rows = [(0, v) for v in q]
                l.rw = np.array([at[k[1] + a, k[2] + b] for a, b in q])

    def faces(s, g):
        """one function on every wet common face of two leaves: w x 4 s (1 - s) x (1 - (2 n / r)^2), normal component"""
        for k, l in s.L.items():
            for d in (0, 1):
                for sd in (0, 1):
                    q = [k[1], k[2]]
                    q[d] += 2 * sd - 1
                    o = (k[0], q[0], q[1])
                    if o in s.L:
                        if sd == 0:
                            continue
                        a, b, ia, ib = l, s.L[o], (d, 1, 0), (d, 0, 0)
                    elif k[0] == 1:
                        o = (0, q[0] >> 1, q[1] >> 1)
                        if o not in s.L:
                            continue
                        a, b, ia, ib = l, s.L[o], (d, sd, 0), (d, 1 - sd, k[2 - d] & 1)
                    else:
                        continue
                    c0, t0 = (l.x0, l.y0)[d] + sd * l.H, (l.y0, l.x0)[d]
                    (T, W), _ = g.face(d, c0, t0, t0 + l.H, s.nf)
                    if not W.sum() > 0:
                        continue
                    f = len(s.F)
                    s.F.append((d, c0, t0, t0 + l.H))
                    for v, i in ((a, ia), (b, ib)):
                        v.fpos[i] = len(v.fb)
                        v.fb.append(f)

    def reach(s, g, f):
        """(int w)^2 / int w^2 along the face, at the pose of g"""
        if not hasattr(g, 'rc'):
            g.rc = {}
        if f not in g.rc:
            d, c0, t0, t1 = s.F[f]
            if s.face == 'cell':
                g.rc[f] = t1 - t0
            else:
                (T, W), _ = g.face(d, c0, t0, t1, s.nf)
                C = np.full(len(T), c0, g.dt)
                w = g.fields(*((C, T) if d == 0 else (T, C)))[0]
                g.rc[f] = (w @ W)**2 / (w * w @ W)
        return g.rc[f]

    def lines(s, l, g):
        """where the leaf's face functions have a kink"""
        v = ([], [])
        for f in l.fb:
            d, c0, t0, t1 = s.F[f]
            r = s.reach(g, f) / 2
            v[d].append(c0 + r if c0 == (l.x0, l.y0)[d] else c0 - r)
            v[1 - d].extend((t0, t1))
        return v

    def bub(s, l, X, Y, g, mid):
        """the leaf's face functions without w: value, d/dx, d/dy. mid: middle of each point's piece"""
        if not l.fb:
            return [np.zeros((0, len(X)))] * 3
        o = [[None] * len(l.fb) for _ in range(3)]
        for i, f in enumerate(l.fb):
            d, c0, t0, t1 = s.F[f]
            n, t = (X, Y) if d == 0 else (Y, X)
            L, r = t1 - t0, s.reach(g, f)
            on = (abs(mid[d] - c0) < re(r) / 2) & (mid[1 - d] > t0) & (mid[1 - d] < t1)
            z, t = 2 * (n - c0) / r, (t - t0) / L
            b = 4 * t * (1 - t) * on
            o[0][i] = b * (1 - z * z)
            o[1 + d][i] = -4 * b * z / r
            o[2 - d][i] = 4 * (1 - 2 * t) / L * (1 - z * z) * on
        return [np.array(v) for v in o]

    def cand(s, l, X, Y):
        ax, lx, ay, ly = l.box
        fx, dx = box1(X, l.zx[0], l.zx[1], ax, lx, l.x0, l.H)
        fy, dy = box1(Y, l.zy[0], l.zy[1], ay, ly, l.y0, l.H)
        n = len(X)
        f = lambda p, q: (p[:, None, :] * q[None, :, :]).reshape(-1, n)
        return f(fx, fy), f(dx, fy), f(fx, dy)

    def poly(s, l, X, Y, g):
        tx, ty = (X - l.x0) / l.H, (Y - l.y0) / l.H
        fx, dx = q2(tx)
        fy, dy = q2(ty)
        dx, dy = dx / l.H, dy / l.H
        f = lambda p, q: (p[:, None, :] * q[None, :, :]).reshape(9, -1)
        L = (f(fx, fy), f(dx, fy), f(fx, dy))
        out = [l.Ts @ v for v in L]
        if l.nown:
            c = s.cand(l, X, Y)
            if l.C is not None:
                c = [l.C @ v for v in c]
            out = [np.concatenate([u, v]) for u, v in zip(out, c)]
        if s.two and l.rid:
            yb = g.p['yb']
            lo = re(Y) < re(yb)
            a, b = yb - l.y0, l.y0 + l.H - yb
            k = np.where(lo, (Y - l.y0) / a, (l.y0 + l.H - Y) / b)
            ky = np.where(lo, 1 / a, -1 / b)
            out = [np.concatenate([out[0], L[0] * k]), np.concatenate([out[1], L[1] * k]), np.concatenate([out[2], L[2] * k + L[0] * ky])]
        return out

    def local(s, l, g, mass=False):
        """energy matrix over (x functions, y functions, 3 body motions), rows over the same; optional mass matrix"""
        nf = len(l.id)
        nb = len(l.fb)
        N = 2 * nf + nb + 3
        fx = np.array([s.F[f][0] == 0 for f in l.fb], float)[:, None]
        A = np.zeros((N, N), g.dt)
        M = np.zeros((N, N), g.dt) if mass else None
        B = np.zeros((len(l.rows), N), g.dt)
        q = merge(g.vol((l.x0, l.x0 + l.H, l.y0, l.y0 + l.H), s.n, s.lines(l, g)))
        cut = s.two and len(l.mats) == 2
        for X, Y, W, m, ino, mid in q:
            P, PX, PY = s.poly(l, X, Y, g)
            w, wx, wy, e, ex, ey = g.fields(X, Y)
            Vx, Vy = g.V(X, Y)
            Fx, Fy = PX * w + P * wx, PY * w + P * wy
            Z = np.zeros((nf, len(X)))
            om = np.zeros((3, 1))
            om[2] = 1
            Q, QX, QY = s.bub(l, X, Y, g, mid)
            Gx, Gy, Q = QX * w + Q * wx, QY * w + Q * wy, Q * w
            uxx = np.concatenate([Fx, Z, fx * Gx, ex * Vx])
            uyy = np.concatenate([Z, Fy, (1 - fx) * Gy, ey * Vy])
            gam = np.concatenate([Fy, Fx, fx * Gy + (1 - fx) * Gx, ey * Vx + ex * Vy])    # the rotation's own strain cancels
            mu = g.p['mu1'] if m == 1 else g.p['mu2']
            A += mu * ((2 * uxx * W) @ uxx.T + (2 * uyy * W) @ uyy.T + (gam * W) @ gam.T)
            if mass:
                ux, uy = np.concatenate([P * w, Z, fx * Q, e * Vx]), np.concatenate([Z, P * w, (1 - fx) * Q, e * Vy])
                M += (ux * W) @ ux.T + (uy * W) @ uy.T
            mm = m if m in l.mom else l.mats[0]
            cx, cy, lx, ly, ar = l.mom[mm]
            if s.mv:                                             # the row's centre moves with the piece, as in a fresh build
                Wm = [v[2] for v in q if v[3] == m]
                Am = sum(v.sum() for v in Wm)
                cx, cy = (sum((v[c] * v[2]).sum() for v in q if v[3] == m) / Am for c in (0, 1))
            dv = (uxx + uyy) * W
            if s.hat:
                tx, ty = (X - l.x0) / l.H, (Y - l.y0) / l.H
                for i, (_, (a, b)) in enumerate(l.rows):
                    B[i] += dv @ ((tx if a else 1 - tx) * (ty if b else 1 - ty))
                continue
            for i, (mr, r) in enumerate(l.rows):
                if mr != (m if len(l.mats) == 2 else l.mats[0]):
                    continue
                if r == 1:
                    B[i] += dv @ ((X - cx) / lx)
                elif r == 2:
                    B[i] += dv @ ((Y - cy) / ly)
                elif cut:
                    B[i] += dv.sum(1)
        if not cut and not s.hat:
            for i, (mr, r) in enumerate(l.rows):
                if r == 0:
                    B[i] = s.flux(l, g, nf)
        return A, B, M

    def flux(s, l, g, nf):
        """net flux: wet parts of the four edges, and the body's own velocity on the parts inside the body"""
        b = np.zeros(2 * nf + len(l.fb) + 3, g.dt)
        p = s.p0
        # away from the outer walls the body's own motion carries no net flux: take it off everywhere (small cells keep digits)
        inner = l.x0 > p['xL'] and l.x0 + l.H < p['xR'] and l.y0 > p['yB'] and l.y0 + l.H < p['yT']
        for d in (0, 1):
            for sd in (0, 1):
                c0 = (l.x0, l.y0)[d] + sd * l.H
                t = (l.y0, l.x0)[d]
                hv = [(t, t + l.H)]
                if l.k[0] == 0:
                    c = [l.k[1], l.k[2]]
                    c[d] += 2 * sd - 1
                    if tuple(c) in s.fine:
                        hv = [(t, t + l.H / 2), (t + l.H / 2, t + l.H)]
                sg = 2 * sd - 1
                for iv, (t0, t1) in enumerate(hv):
                    wet, bod = g.face(d, c0, t0, t1, s.nf)
                    for k, (T, W) in enumerate((wet, bod)):
                        if not len(T):
                            continue
                        C = np.full(len(T), c0, g.dt)
                        X, Y = (C, T) if d == 0 else (T, C)
                        V = g.V(X, Y)[d]
                        if k == 0:
                            P = s.poly(l, X, Y, g)[0]
                            f = g.fields(X, Y)
                            ns = len(l.Ts)                       # own functions are zero on every wet face: no entry, no rounding
                            b[d * nf:d * nf + ns] += sg * (P[:ns] * f[0]) @ W
                            if s.two and l.rid:
                                b[d * nf + ns + l.nown:(d + 1) * nf] += sg * (P[ns + l.nown:] * f[0]) @ W
                            if (d, sd, iv) in l.fpos:
                                S = (T - t0) / (t1 - t0)
                                b[2 * nf + l.fpos[d, sd, iv]] += sg * (4 * S * (1 - S) * f[0]) @ W
                            b[-3:] += sg * (V * (f[3] - (1 if inner else 0))) @ W
                        elif not inner:
                            b[-3:] += sg * V @ W
        return b

    def gidx(s, l):
        i = np.array(l.id)
        return np.concatenate([2 * i, 2 * i + 1, 2 * s.nn + np.array(l.fb, int)])


def solve(d, p, want=False):
    """drag matrix (3 x 3), functions' coefficients x, multipliers y: K x + k + B'y = 0, B x + b = 0."""
    g = Geo(p, d.h)
    n, m = d.nu, len(d.rows)
    I, J, V, F, bF, D0 = [], [], [], np.zeros((n, 3)), np.zeros((m, 3)), np.zeros((3, 3))
    Bi, Bj, Bv = [], [], []
    for l in d.L.values():
        A, B, _ = d.local(l, g)
        ix = d.gidx(l)
        t = len(ix)
        I.append(np.repeat(ix, t)); J.append(np.tile(ix, t)); V.append(A[:t, :t].ravel())
        F[ix] += A[:t, t:]
        D0 += A[t:, t:]
        ir = l.rw
        Bi.append(np.repeat(ir, t)); Bj.append(np.tile(ix, len(ir))); Bv.append(B[:, :t].ravel())
        bF[ir] += B[:, t:]
    c = np.concatenate
    K = sp.csr_matrix((c(V), (c(I), c(J))), (n, n))
    B = sp.csr_matrix((c(Bv), (c(Bi), c(Bj))), (m, n))
    x, y, info = saddle(K, B, F, bF)
    E = D0 + F.T @ x + y.T @ bF
    return dict(E=(E + E.T) / 2, x=x, y=y, **info)


def saddle(K, B, F, bF, keep=False):
    n, m = K.shape[0], B.shape[0]
    su = 1 / np.sqrt(K.diagonal())
    Bs = B @ sp.diags(su)
    sr = 1 / np.sqrt(np.asarray(Bs.multiply(Bs).sum(1)).ravel())
    M = sp.bmat([[sp.diags(su) @ K @ sp.diags(su), (sp.diags(sr) @ Bs).T], [sp.diags(sr) @ Bs, None]]).tocsc()
    lu = sl.splu(M, permc_spec='COLAMD')
    S = np.concatenate([su, sr])

    def sol(F, bF):
        r = -np.concatenate([F, bF]) * S[:, None]
        z = lu.solve(r)
        for _ in range(3):
            z = z + lu.solve(r - M @ z)
        q = np.abs(M @ z - r).max() / max(np.abs(r).max(), 1e-300)
        z = z * S[:, None]
        return z[:n], z[n:], q
    x, y, q = sol(F, bF)
    return x, y, dict(res=q, n=n, m=m, nnzLU=lu.L.nnz + lu.U.nnz, **({'sol': sol} if keep else {}))


EPS = 1e-30


def grad(d, p, s, names, parts=False):
    """derivative of the drag matrix: the value of the energy and of the rows at a complex pose, x and y frozen"""
    out = {}
    for nm in names:
        pc = dict(p)
        if isinstance(nm, float):                                # one direction of travel, by its angle
            pc['X'], pc['Y'] = complex(p['X'], EPS * np.cos(nm)), complex(p['Y'], EPS * np.sin(nm))
        else:
            for k in (nm if isinstance(nm, tuple) else (nm,)):
                pc[k] = complex(p[k], EPS)
        g = Geo(pc, d.h)
        a, b = np.zeros((3, 3)), np.zeros((3, 3))
        for l in d.L.values():
            A, B, _ = d.local(l, g)
            z = np.concatenate([s['x'][d.gidx(l)], np.eye(3)])
            y = s['y'][l.rw]
            a += z.T @ (A.imag / EPS) @ z
            t = y.T @ ((B.imag / EPS) @ z)
            b += t + t.T
        out[nm] = (a, b) if parts else a + b
    return out


def drag(p, **kw):
    d = Disc(p, **kw)
    s = solve(d, p)
    return d, s
