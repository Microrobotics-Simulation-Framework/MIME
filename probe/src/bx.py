"""Small 2-D cut-cell Stokes model on a uniform lattice (unit cells) with face functions of several kinds.

Unknowns: weight times continuous Q2, plus optional normal bubbles on wet faces.  Rows: 1, x, y on every wet cell, by parts.
Bodies: convex polygons (counter-clockwise), given as base vertices plus a small shift kept apart (no lost digits).
"""
import numpy as np, scipy.linalg as sl
np.seterr(all='ignore')
GX, GW = np.polynomial.legendre.leggauss(9); GX = .5 * (GX + 1); GW = .5 * GW
_u, _v = np.meshgrid(GX, GX, indexing='ij')
TX = np.stack([_u.ravel(), (_v * (1 - _u)).ravel()], 1); TW = (np.outer(GW, GW) * (1 - _u)).ravel()   # triangle rule, sum 1/2


def clip(P, a, b, c):
    """convex polygon P (m,2) cut to a x + b y + c >= 0"""
    if len(P) < 3: return P[:0]
    d = a * P[:, 0] + b * P[:, 1] + c
    if d.min() >= 0: return P
    if d.max() <= 0: return P[:0]
    out = []
    m = len(P)
    for i in range(m):
        j = (i + 1) % m
        if d[i] >= 0: out.append(P[i])
        if (d[i] > 0 and d[j] < 0) or (d[i] < 0 and d[j] > 0):
            t = d[i] / (d[i] - d[j]); out.append(P[i] + t * (P[j] - P[i]))
    return np.array(out) if len(out) >= 3 else P[:0]


def area(P):
    if len(P) < 3: return 0.
    q = P - P[0]
    return .5 * float(np.sum(q[1:-1, 0] * q[2:, 1] - q[1:-1, 1] * q[2:, 0]))


class Body:
    def __init__(s, V, shift=(0., 0.), vel=(1., 0.)):
        s.V = np.asarray(V, np.longdouble); s.sh = np.asarray(shift, np.longdouble); s.vel = np.asarray(vel, float)
        E = np.roll(s.V, -1, 0) - s.V; L = np.sqrt((E ** 2).sum(1))
        s.n = np.stack([E[:, 1] / L, -E[:, 0] / L], 1)                         # outward
        s.n[abs(s.n) < 1e-17] = 0

    def lines(s, i, j):
        """edge distances in the coordinates of cell (i, j): d_k = n . x + c_k"""
        o = np.array([i, j], np.longdouble)
        c = (s.n * (o - s.V)).sum(1) - s.n @ s.sh
        return np.column_stack([s.n, c]).astype(float)


UNIT = np.array([[0., 0.], [1, 0], [1, 1], [0, 1]])


def arcs_label(C, p):
    """which part of (unit cell minus convex polygon C) holds p?  returns a boundary parameter in [0,4) of a boundary point of that part"""
    q = nearest(C, p); d = p - q; nd = np.hypot(*d)
    if nd < 1e-300: d = p - C.mean(0)
    t = np.inf
    for k in (0, 1):
        if d[k] > 0: t = min(t, (1 - p[k]) / d[k])
        elif d[k] < 0: t = min(t, -p[k] / d[k])
    z = np.clip(p + max(t, 0) * d, 0, 1)
    e = [z[1], 1 - z[0], 1 - z[1], z[0]]; k = int(np.argmin(e))
    return k + [z[0], z[1], 1 - z[0], 1 - z[1]][k]


def nearest(C, p):
    A = C; B = np.roll(C, -1, 0); E = B - A; L = (E ** 2).sum(1)
    t = np.clip(((p - A) * E).sum(1) / np.where(L > 0, L, 1), 0, 1); Q = A + t[:, None] * E
    return Q[np.argmin(((Q - p) ** 2).sum(1))]


class Leaf: pass


def zones(bodies, i, j, H=1., P0=UNIT):
    """convex pieces of the fluid in cell (i,j): list of (polygon, key) with key = per body (edge, in band?)"""
    Z = [(P0, ())]
    for b in bodies:
        L = b.lines(i, j); m = len(L); new = []
        for P, key in Z:
            D = P @ L[:, :2].T + L[:, 2]                 # (pts, edges)
            if (D.min(0) >= H).any() and False: pass
            for k in range(m):
                Q = P
                for q in range(m):
                    if q != k:
                        Q = clip(Q, *(L[k] - L[q]))
                        if len(Q) == 0: break
                if len(Q) == 0: continue
                a, b_, c = L[k]
                Q = clip(Q, a, b_, c)
                if len(Q) == 0: continue
                I = clip(Q, -a, -b_, H - c); O = clip(Q, a, b_, c - H)
                if len(I) and area(I) > 0: new.append((I, key + ((k, 1),)))
                if len(O) and area(O) > 0: new.append((O, key + ((k, 0),)))
        Z = new
    return Z


def weights(Ls, key, x, H=1.):
    """per body weight and gradient at points x of one zone"""
    W = []; G = []
    for L, (k, band) in zip(Ls, key):
        if band:
            t = (x @ L[k, :2] + L[k, 2]) / H
            W.append(t * (2 - t)); G.append((2 - 2 * t)[:, None] / H * L[k, :2])
        else:
            W.append(np.ones(len(x))); G.append(np.zeros((len(x), 2)))
    return W, G


def wprod(W, G):
    w = np.ones_like(W[0]) if W else None; g = 0
    for a, b in zip(W, G): g = g * a[:, None] + b * w[:, None] if not np.isscalar(g) else b * w[:, None]; w = w * a
    return w, g


def wany(Ls, x, H=1.):
    """weights at any points: 0 inside bodies"""
    W = []; G = []
    for L in Ls:
        D = x @ L[:, :2].T + L[:, 2]; k = D.argmax(1); d = D[np.arange(len(x)), k]
        t = np.clip(d / H, 0, 1); W.append(t * (2 - t)); G.append(np.where((d > 0) & (d < H), (2 - 2 * t) / H, 0)[:, None] * L[k, :2])
    return W, G


def liftphi(W, G, mv):
    """scalar that is 1 on body mv and 0 on the others and beyond its band"""
    a = W[mv]; ga = G[mv]
    oth = [q for q in range(len(W)) if q != mv]
    if not oth: return 1 - a, -ga
    b, gb = wprod([W[q] for q in oth], [G[q] for q in oth])
    den = a + b - a * b; num = b * (1 - a)
    ok = den > 0; den = np.where(ok, den, 1)
    f = np.where(ok, num / den, 0)
    gn = gb * (1 - a)[:, None] - ga * b[:, None]; gd = ga * (1 - b)[:, None] + gb * (1 - a)[:, None]
    return f, np.where(ok[:, None], (gn - f[:, None] * gd) / den[:, None], 0)


Q2C = np.array([[1, -3, 2.], [0, 4, -4], [0, -1, 2]])     # nodal quadratics, power coefficients


def pval(c, x): return c[0] + x * (c[1] + x * c[2]), c[1] + 2 * x * c[2]


def boxpoly(lo, hi, zero0, zero1):
    """basis of quadratics on [0,1] that vanish at 0 (zero0) / 1 (zero1), written in the box [lo,hi]; power coefficients"""
    base = np.array([1.])
    if zero0: base = np.convolve(base, [0, 1.]) / max(hi, 1e-300)
    if zero1: base = np.convolve(base, [1., -1]) / max(1 - lo, 1e-300)
    c = .5 * (lo + hi); r = max(.5 * (hi - lo), 1e-300); out = []
    for k in range(3 - (len(base) - 1)):
        leg = [np.array([1.]), np.array([-c / r, 1 / r]), 1.5 * np.convolve([-c / r, 1 / r], [-c / r, 1 / r]) - np.array([.5, 0, 0])][k]
        p = np.convolve(base, leg); out.append(np.r_[p, np.zeros(3 - len(p))])
    return out


class Model:
    """form: dict(kind = none|even|odd2, reach = 'two'|'own'|'cell', phi = 0|'all'|'visc')"""
    def __init__(s, N, bodies, mv=0, form='none', nu=1., dt=None, old=None, extra=None, force_faces=False):
        s.N = N; s.b = bodies; s.mv = mv; s.form = form; s.nu = nu; s.dt = dt; s.old = old; s.extra = extra
        s.geom(); s.basis(); s.assemble()

    # ---------------- geometry
    def geom(s):
        N = s.N; s.leaf = {}
        for i in range(N):
            for j in range(N):
                Ls = [b.lines(i, j) for b in s.b]
                l = Leaf(); l.Ls = Ls; l.C = []; dry = 0.
                for L in Ls:
                    C = UNIT
                    for a, b, c in L:
                        C = clip(C, -a, -b, -c)
                        if len(C) == 0: break
                    A = area(C); l.C.append(C if A > 0 else C[:0]); dry += max(A, 0)
                l.dry = dry
                # untouched by any band?
                far = all(((UNIT @ L[:, :2].T + L[:, 2]).min(0) >= 1).any() for L in Ls)
                l.far = far
                l.Z = [(UNIT, tuple((0, 0) for _ in Ls))] if far else zones(s.b, i, j)
                l.wet = sum(area(P) for P, _ in l.Z)
                if l.wet <= 0: continue
                V = np.vstack([P for P, _ in l.Z]); l.lo = V.min(0); l.hi = V.max(0)
                l.sep = [c for c in l.C if len(c)]
                l.parts = {}
                s.leaf[i, j] = l
        # faces: ('x', i, j): the line x = i between cells (i-1,j),(i,j); ('y', i, j): y = j between (i,j-1),(i,j)
        s.face = {}
        for i in range(N + 1):
            for j in range(N + 1):
                for ax in 'xy':
                    if (ax == 'x' and j == N) or (ax == 'y' and i == N): continue
                    a, b = ((i - 1, j), (i, j)) if ax == 'x' else ((i, j - 1), (i, j))
                    la, lb = s.leaf.get(a), s.leaf.get(b)
                    if la is None and lb is None: continue
                    bd = (i in (0, N)) if ax == 'x' else (j in (0, N))
                    if not bd and (la is None or lb is None): continue
                    f = Leaf(); f.ax = ax; f.a = a; f.bb = b; f.bd = bd; f.key = (ax, i, j)
                    ref = lb if lb is not None else la; side = 0. if lb is not None else 1.
                    br = [0., 1.]
                    if not ref.far:
                        for L in ref.Ls:                                # d_k along the face: linear p s + q
                            p, q = (L[:, 1], L[:, 0] * side + L[:, 2]) if ax == 'x' else (L[:, 0], L[:, 1] * side + L[:, 2])
                            m = len(L)
                            for k in range(m):
                                for lev in (0., 1.):
                                    if p[k] != 0: br.append((lev - q[k]) / p[k])
                                for r in range(k):
                                    if p[k] != p[r]: br.append((q[r] - q[k]) / (p[k] - p[r]))
                    if 'L' in s.form:
                        k = 1 if ax == 'x' else 0
                        for lf in (a, b):
                            for bo in s.b: br += [float(z) for z in (bo.V + bo.sh - np.array(lf, np.longdouble))[:, k]]
                    br = np.unique([z for z in br if 0 <= z <= 1]); S = []; W = []
                    for z0, z1 in zip(br[:-1], br[1:]):
                        zm = .5 * (z0 + z1); x = np.array([[side, zm]]) if ax == 'x' else np.array([[zm, side]])
                        if all((x @ L[:, :2].T + L[:, 2]).max() > 0 for L in ref.Ls):
                            S.append(z0 + (z1 - z0) * GX); W.append((z1 - z0) * GW)
                    if not S: continue
                    f.s = np.concatenate(S); f.ws = np.concatenate(W); f.seg = len(S)
                    x = np.column_stack([np.full(len(f.s), side), f.s]) if ax == 'x' else np.column_stack([f.s, np.full(len(f.s), side)])
                    Wb, Gb = wany(ref.Ls, x); f.W = Wb; f.G = Gb
                    f.w = wprod(Wb, Gb)[0]
                    if f.ws @ f.w <= 0: continue
                    s.face[f.key] = f
        for (i, j), l in s.leaf.items():
            l.f = [s.face.get(k) for k in (('x', i, j), ('x', i + 1, j), ('y', i, j), ('y', i, j + 1))]     # L R B T

    def label(s, l, x):
        """part labels of points x in leaf l: tuple of arc numbers per separating body"""
        if not l.sep or 'P' not in s.form: return [()] * len(x)
        if not hasattr(l, 'arcs'):
            l.arcs = []
            for C in l.sep:
                # dry stretches of the boundary
                D = []
                for k in range(4):
                    v = [C[:, 1] <= 0, C[:, 0] >= 1, C[:, 1] >= 1, C[:, 0] <= 0][k]
                    t = [C[:, 0], C[:, 1], 1 - C[:, 0], 1 - C[:, 1]][k]
                    if v.sum() >= 1: D.append((k + t[v].min(), k + t[v].max()))
                D.sort(); l.arcs.append(D)
        out = []
        for p in x:
            lab = []
            for C, D in zip(l.sep, l.arcs):
                if len(D) <= 1: lab.append(0); continue
                t = arcs_label(C, p); k = 0
                for q, (u, v) in enumerate(D):
                    if t > .5 * (u + v): k = q + 1
                k %= len(D)
                # merge stretches that touch at a corner: gap of zero length between them
                rep = k
                while True:
                    u = D[rep - 1][1] if rep > 0 else D[-1][1] - 4; v = D[rep][0]
                    if v - u > 0: break
                    rep = (rep - 1) % len(D)
                    if rep == k: break
                lab.append(rep)
            out.append(tuple(lab))
        return out

    # ---------------- basis: dof lists
    def basis(s):
        N = s.N; L = s.leaf; fn = {}; s.names = []
        def new(name): fn[name] = len(s.names); s.names.append(name); return fn[name]
        for l in L.values(): l.sc = []                       # (dof, fx coefficients, fy coefficients)
        wetnode = {}
        for (i, j) in L:
            for a in range(3):
                for b in range(3): wetnode.setdefault((2 * i + a, 2 * j + b), []).append((i, j))
        done = set(); s.bnode = {}
        for (i, j), l in L.items():                          # own functions of a leaf
            zf = [l.f[q] is not None or (i == 0 if q == 0 else i == N - 1 if q == 1 else j == 0 if q == 2 else j == N - 1) for q in range(4)]
            ax = [a for a in range(3) if not (a == 0 and zf[0]) and not (a == 2 and zf[1])]
            ay = [a for a in range(3) if not (a == 0 and zf[2]) and not (a == 2 and zf[3])]
            if all(len(wetnode[2 * i + a, 2 * j + b]) == 1 or a == 1 or b == 1 for a in ax for b in ay) and all(
                    len(wetnode[2 * i + a, 2 * j + b]) == 1 or (a == 1) == (b == 1) or True for a in ax for b in ay):
                ok = all(len(wetnode[2 * i + a, 2 * j + b]) == 1 or l.f[{(0, 1): 0, (2, 1): 1, (1, 0): 2, (1, 2): 3}.get((a, b), 0)] is None for a in ax for b in ay)
            else: ok = False
            # a mid node of a face that is not wet but has two wet leaves (face covered): both leaves would share it: keep nodal
            sh = any(len(wetnode[2 * i + a, 2 * j + b]) > 1 for a in ax for b in ay)
            if ok and not sh:
                for p, cx in enumerate(boxpoly(l.lo[0], l.hi[0], zf[0], zf[1])):
                    for q, cy in enumerate(boxpoly(l.lo[1], l.hi[1], zf[2], zf[3])):
                        l.sc.append((new(('own', i, j, p, q)), cx, cy))
                for a in ax:
                    for b in ay: done.add((2 * i + a, 2 * j + b))
        for key, f in s.face.items():                        # own functions of a face (line functions times the nodal across)
            if f.bd: continue
            axc, i, j = key; own = []
            for m in range(3):
                nd = (2 * i, 2 * j + m) if axc == 'x' else (2 * i + m, 2 * j)
                own.append(set(wetnode[nd]) == {f.a, f.bb} and nd not in done and 0 < nd[0] < 2 * N and 0 < nd[1] < 2 * N)
            if not own[1]: continue
            lo, hi = f.s[0], f.s[-1]
            for p, cs in enumerate(boxpoly(lo, hi, not own[0], not own[2])):
                d = new(('fown', key, p))
                for lf, side in ((f.a, 2), (f.bb, 0)):
                    L[lf].sc.append((d, Q2C[side], cs) if axc == 'x' else (d, cs, Q2C[side]))
            for m in range(3):
                if own[m]: done.add((2 * i, 2 * j + m) if axc == 'x' else (2 * i + m, 2 * j))
        for nd, lv in wetnode.items():
            if nd in done: continue
            bd = nd[0] in (0, 2 * N) or nd[1] in (0, 2 * N)
            if bd and s.extra is None: continue
            d = new(('node',) + nd)
            if bd: s.bnode[nd] = d
            for (i, j) in lv: L[i, j].sc.append((d, Q2C[nd[0] - 2 * i], Q2C[nd[1] - 2 * j]))
        s.ns = len(s.names); s.ff = []; form = s.form
        if form == 'none': s.ndof = 2 * s.ns; return
        for key, f in s.face.items():
            if f.bd: continue
            la, lb = L[f.a], L[f.bb]; f.phi = (la.dry + lb.dry) / 2
            if form.rstrip('PLCTM').endswith('v') or form.rstrip('PLCTM')[-2:] in ('vk', 'vm'):
                if f.phi <= 0: continue
            s.reach(f)
            f.dof = 2 * s.ns + len(s.ff); s.ff.append((key, 0))
            if form[:3] == 'two':
                s.ff.append((key, 1))
                W = f.ws * f.w; f.c = (W @ f.s) / W.sum(); f.len = max(f.s[-1] - f.s[0], 1e-300)
        s.nseg = 0
        if 'T' in form:                                      # the same profiles along the face for the other velocity component
            for key, f in s.face.items():
                if f.bd or not hasattr(f, 'dof'): continue
                f.tan = 2 * s.ns + len(s.ff); s.ff += [(key, 20), (key, 21)]
        if 'L' in form:                                      # diagnostic: one even function on each stretch between corner projections
            for key, f in s.face.items():
                f.sg = []
                if f.bd or not hasattr(f, 'dof'): continue
                k = 1 if f.ax == 'x' else 0; cut = {}
                for lf, side in ((f.a, 1), (f.bb, 0)):
                    for b in s.b:
                        q = (b.V + b.sh - np.array(lf, np.longdouble)).astype(float)
                        for v in q:
                            if (v > -1e-12).all() and (v < 1 + 1e-12).all() and 0 < v[k] < 1 and abs(v[1 - k] - side) < 1: cut[v[k]] = max(cut.get(v[k], 0), 1 - abs(v[1 - k] - side))
                if not cut: continue
                br = [0.] + sorted(cut) + [1.]
                for a, b in zip(br[:-1], br[1:]):
                    on = (f.s > a) & (f.s < b); W = f.ws * f.w * on
                    if W.sum() <= 0: continue
                    inv = W.sum() ** -2 * (f.ws @ (f.w ** 2 * on))
                    for lf, side in ((f.a, 1), (f.bb, 0)):
                        m = np.zeros(2)
                        for P, kk in L[lf].Z:
                            c = [(-1., 0., b), (1., 0., -a)] if k == 0 else [(0., -1., b), (0., 1., -a)]
                            P = clip(clip(P, *c[0]), *c[1])
                            if len(P) < 3 or area(P) <= 0: continue
                            x, w = triq(P); w = w * wprod(*weights(L[lf].Ls, kk, x))[0]; n_ = abs(x[:, 1 - k] - side)
                            m += [w.sum(), w @ n_ ** 2]
                        if m[0] > 0: inv += .5 / np.sqrt(m[1] / m[0])
                    f.sg.append((a, b, 1 / inv, 2 * s.ns + len(s.ff))); f.chi = max(cut.values()); s.ff.append((key, 9 + len(f.sg)))
        s.ndof = 2 * s.ns + len(s.ff)

    def reach(s, f):
        x0 = {'x': lambda side: np.column_stack([np.full(len(f.s), side), f.s]), 'y': lambda side: np.column_stack([f.s, np.full(len(f.s), side)])}[f.ax]
        L = s.leaf; f.R = {}
        if s.form.startswith('cell'):
            f.R = {(q, None): 1. for q in (0, 1)}; return
        lab = [s.label(L[f.a], x0(1.)), s.label(L[f.bb], x0(0.))]
        W = f.ws * f.w; W2 = f.ws * f.w ** 2; info = [{}, {}]
        for q, lf in ((0, f.a), (1, f.bb)):
            l = L[lf]; k = 0 if f.ax == 'x' else 1
            if not hasattr(l, 'mom'):
                l.mom = {}
                for P, key in l.Z:
                    x, w = triq(P); la = s.label(l, P.mean(0)[None])[0]
                    ww = w * (wprod(*weights(l.Ls, key, x))[0] if l.Ls else 1.)
                    m = l.mom.setdefault(la, np.zeros(5)); m += [ww.sum(), ww @ x[:, 0] ** 2, ww @ (1 - x[:, 0]) ** 2, ww @ x[:, 1] ** 2, ww @ (1 - x[:, 1]) ** 2]
            for la in set(lab[q]):
                on = np.array([z == la for z in lab[q]]); a, b = W[on].sum(), W2[on].sum()
                if a <= 0: continue
                m = l.mom.get(la)
                if m is None: m = max(l.mom.values(), key=lambda z: z[0])
                r = np.sqrt(m[1 + 2 * k + (1 if q == 0 else 0)] / m[0])
                info[q][la] = (on, a * a / b, r, a)
        for q in (0, 1):
            for la, (on, le, r, a) in info[q].items():
                inv = 1 / le + 1 / (2 * r)
                if s.form[:3] != 'own':
                    for lb_, (on2, l2, r2, a2) in info[1 - q].items(): inv += W[on & on2].sum() / a / (2 * r2)
                f.R[q, la] = 1 / inv

    # ---------------- values of all functions of a leaf at points
    def funcs(s, lf, l, x, w, g, la, grad=True):
        """scalar parts: list of dofs, values (n,pts), gradients; face functions: dofs, component, values, gradients"""
        n = len(l.sc); V = np.empty((n, len(x))); Gx = np.empty_like(V); Gy = np.empty_like(V)
        for q, (d, cx, cy) in enumerate(l.sc):
            a, da = pval(cx, x[:, 0]); b, db = pval(cy, x[:, 1]); v = a * b
            V[q] = w * v; Gx[q] = g[:, 0] * v + w * da * b; Gy[q] = g[:, 1] * v + w * a * db
        F = []
        if s.form != 'none':
            for q, f in enumerate(l.f):
                if f is None or not hasattr(f, 'dof'): continue
                side = 0 if q in (1, 3) else 1                     # this leaf is f.a (0) or f.bb (1)
                R = f.R.get((side, None)) if s.form.startswith('cell') else f.R.get((side, la))
                if R is None: continue
                if q < 2: n_, t, sg = (x[:, 0], x[:, 1], 1.) if q == 0 else (1 - x[:, 0], x[:, 1], -1.)
                else: n_, t, sg = (x[:, 1], x[:, 0], 1.) if q == 2 else (1 - x[:, 1], x[:, 0], -1.)
                z = 2 * n_ / R; P = np.where(z < 1, 1 - z * z, 0); dP = np.where(z < 1, -2 * z * 2 / R, 0) * sg
                for o in range(2 if s.form[:3] == 'two' else 1):
                    b = 4 * t * (1 - t); db = 4 - 8 * t
                    if o: e = (t - f.c) / f.len; db = db * e + b / f.len; b = b * e
                    v = b * P; gt = db * P; gn = b * dP; val = w * v
                    if q < 2: F.append((f.dof + o, 0, val, g[:, 0] * v + w * gn, g[:, 1] * v + w * gt))
                    else: F.append((f.dof + o, 1, val, g[:, 0] * v + w * gt, g[:, 1] * v + w * gn))
                    if hasattr(f, 'tan'):
                        if q < 2: F.append((f.tan + o, 1, val, g[:, 0] * v + w * gn, g[:, 1] * v + w * gt))
                        else: F.append((f.tan + o, 0, val, g[:, 0] * v + w * gt, g[:, 1] * v + w * gn))
            for q, f in enumerate(l.f):
                if f is None or not getattr(f, 'sg', None): continue
                n_, t, sg = [(x[:, 0], x[:, 1], 1.), (1 - x[:, 0], x[:, 1], -1.), (x[:, 1], x[:, 0], 1.), (1 - x[:, 1], x[:, 0], -1.)][q]
                for a, b_, R, d in f.sg:
                    z = 2 * n_ / R; on = (t > a) & (t < b_); P = np.where(z < 1, 1 - z * z, 0) * on; dP = np.where(z < 1, -2 * z * 2 / R, 0) * sg * on
                    h = b_ - a; T = (t - a) / h; b = 4 * T * (1 - T); db = (4 - 8 * T) / h; v = b * P; gt = db * P; gn = b * dP; val = w * v
                    if q < 2: F.append((d, 0, val, g[:, 0] * v + w * gn, g[:, 1] * v + w * gt))
                    else: F.append((d, 1, val, g[:, 0] * v + w * gt, g[:, 1] * v + w * gn))
        return V, Gx, Gy, F

    def cuts(s, l, la):
        """lines where the face functions end inside a leaf"""
        out = []
        if s.form == 'none': return out
        for q, f in enumerate(l.f):
            if f is None or not hasattr(f, 'dof'): continue
            side = 0 if q in (1, 3) else 1
            R = f.R.get((side, None)) if s.form.startswith('cell') else f.R.get((side, la))
            if R is None: continue
            out.append([(1., 0., -R / 2), (-1., 0., 1 - R / 2), (0., 1., -R / 2), (0., -1., 1 - R / 2)][q])
            for a, b, R, d in getattr(f, 'sg', ()):
                out.append([(1., 0., -R / 2), (-1., 0., 1 - R / 2), (0., 1., -R / 2), (0., -1., 1 - R / 2)][q])
                if a > 0: out.append((0., 1., -a) if q < 2 else (1., 0., -a))
        return out

    # ---------------- matrices
    def assemble(s):
        n = s.ndof; A = np.zeros((n, n)); M = np.zeros((n, n)); nl = 2
        AL = np.zeros((n, nl)); ML = np.zeros((n, nl)); LL = np.zeros((2, 2)); MLL = np.zeros((2, 2))
        load = np.zeros(n); loadL = np.zeros(2)
        rows = []; B = []; D = []; s.lrow = {}; cache = None; hasL = len(s.b) > 0
        for lf, l in s.leaf.items():
            plain = l.far and not any(f is not None and hasattr(f, 'dof') for f in l.f)
            sd = np.array([d for d, _, _ in l.sc], int)
            stat = l.far and s.dt is None
            fd = []
            pieces = l.Z
            cx = .5 * (l.lo + l.hi); hw = np.maximum(.5 * (l.hi - l.lo), 1e-300)
            int_u = np.zeros((2, n)); int_L = np.zeros((2, 2))        # integral of u_x, u_y
            mom = s.dt is not None
            for P, key in pieces:
                la = s.label(l, P.mean(0)[None])[0]; Q = [P]
                for a, b, c in s.cuts(l, la):
                    Q = [r for p in Q for r in (clip(p, a, b, c), clip(p, -a, -b, -c)) if len(r) and area(r) > 0]
                if mom: Q = s.old.refine(lf, Q)
                X = []; W = []
                for p in Q:
                    x, w = triq(p); X.append(x); W.append(w)
                if not X: continue
                x = np.vstack(X); q = np.concatenate(W)
                if l.Ls: Wb, Gb = weights(l.Ls, key, x); w, g = wprod(Wb, Gb)
                else: w = np.ones(len(x)); g = np.zeros((len(x), 2))
                V, Gx, Gy, F = s.funcs(lf, l, x, w, g, la)
                k = (Gx * q) @ Gx.T + (Gy * q) @ Gy.T; ms = (V * q) @ V.T; iv = V @ q
                for c in (0, 1):
                    A[np.ix_(2 * sd + c, 2 * sd + c)] += k; M[np.ix_(2 * sd + c, 2 * sd + c)] += ms; int_u[c, 2 * sd + c] += iv
                for (d, c, v, gx, gy) in F:
                    kk = Gx @ (q * gx) + Gy @ (q * gy); mm = V @ (q * v)
                    A[2 * sd + c, d] += kk; A[d, 2 * sd + c] += kk; M[2 * sd + c, d] += mm; M[d, 2 * sd + c] += mm; int_u[c, d] += q @ v
                    for (d2, c2, v2, gx2, gy2) in F:
                        if c2 == c: A[d, d2] += q @ (gx * gx2 + gy * gy2); M[d, d2] += q @ (v * v2)
                if hasL:
                    ph, gp = liftphi(Wb, Gb, s.mv); kk = Gx @ (q * gp[:, 0]) + Gy @ (q * gp[:, 1]); mm = V @ (q * ph)
                    e = q @ (gp ** 2).sum(1); m0 = q @ ph ** 2; ip = q @ ph
                    for c in (0, 1):
                        AL[2 * sd + c, c] += kk; ML[2 * sd + c, c] += mm; LL[c, c] += e; MLL[c, c] += m0; int_L[c, c] += ip
                    for (d, c, v, gx, gy) in F: AL[d, c] += q @ (gx * gp[:, 0] + gy * gp[:, 1]); ML[d, c] += q @ (v * ph)
                if mom:
                    uo = s.old.eval(lf, x)
                    for c in (0, 1):
                        load[2 * sd + c] += V @ (q * uo[:, c])
                        if hasL: loadL[c] += q @ (ph * uo[:, c])
                    for (d, c, v, gx, gy) in F: load[d] += q @ (v * uo[:, c])
            # rows by parts: mean, and first moments in the box
            r = np.zeros((3, n)); rl = np.zeros((3, 2))
            for q, f in enumerate(l.f):
                if f is None: continue
                c = 0 if q < 2 else 1; sg = -1. if q in (0, 2) else 1.; side = 0. if q in (0, 2) else 1.
                x = np.column_stack([np.full(len(f.s), side), f.s]) if c == 0 else np.column_stack([f.s, np.full(len(f.s), side)])
                T = np.stack([np.ones(len(x)), (x[:, 0] - cx[0]) / hw[0], (x[:, 1] - cx[1]) / hw[1]])
                for (d, c1, c2) in l.sc:
                    v = pval(c1, x[:, 0])[0] * pval(c2, x[:, 1])[0]
                    r[:, 2 * d + c] += sg * (T @ (f.ws * f.w * v))
                if hasattr(f, 'dof'):
                    for o in range(2 if s.form[:3] == 'two' else 1):
                        b = 4 * f.s * (1 - f.s) * ((f.s - f.c) / f.len if o else 1)
                        r[:, f.dof + o] += sg * (T @ (f.ws * f.w * b))
                for a, b_, R, d in getattr(f, 'sg', ()):
                    t = (f.s - a) / (b_ - a); r[:, d + 0] += sg * (T @ (f.ws * f.w * np.where((t > 0) & (t < 1), 4 * t * (1 - t), 0)))
                if hasL:
                    ph = liftphi(f.W, f.G, s.mv)[0]; rl[:, c] += sg * (T @ (f.ws * ph))
            if hasL:
                C = l.C[s.mv]
                if len(C):                                         # wall of the moving body inside the leaf: outward of fluid = - n
                    Lm = l.Ls[s.mv]; m = len(C)
                    for a in range(m):
                        p0, p1 = C[a], C[(a + 1) % m]
                        k = np.argmin(abs(Lm[:, :2] @ (.5 * (p0 + p1)) + Lm[:, 2])); ln = np.hypot(*(p1 - p0))
                        if abs(Lm[k, :2] @ (.5 * (p0 + p1)) + Lm[k, 2]) > 1e-13 or ln == 0: continue
                        if abs(Lm[k, :2] @ (p1 - p0)) > 1e-9 * ln + 4e-16: continue
                        x = p0 + GX[:, None] * (p1 - p0); T = np.stack([np.ones(9), (x[:, 0] - cx[0]) / hw[0], (x[:, 1] - cx[1]) / hw[1]])
                        rl -= (T @ (GW * ln))[:, None] * Lm[k, :2]
            r[1] -= int_u[0] / hw[0]; r[2] -= int_u[1] / hw[1]; rl[1] -= int_L[0] / hw[0]; rl[2] -= int_L[1] / hw[1]
            s.lrow[lf] = len(B) * 3; B.append(r); D.append(rl)
        s.K = A; s.M = M; s.AL = AL; s.ML = ML; s.LL = LL; s.MLL = MLL; s.load = load; s.loadL = loadL
        s.B = np.vstack(B); s.D = np.vstack(D)
        # strength of the vanishing functions
        A = s.K if s.dt is None and s.nu == 1 else s.nu * s.K + (s.M / s.dt if s.dt else 0); s.pen = np.zeros(n); s.penold = np.zeros(n)
        if s.form.rstrip('PLCTM').endswith('v') or s.form.rstrip('PLCTM')[-2:] in ('vk', 'vm'):
            for q, (key, o) in enumerate(s.ff):
                if o > 1 and o < 20: continue                     # segment functions: see below
                d = 2 * s.ns + q; t = 1 / s.face[key].phi - 1
                kd, md = s.nu * s.K[d, d], (s.M[d, d] / s.dt if s.dt else 0)
                if s.form.rstrip('PLCTM').endswith('vk'): s.pen[d] = t * kd
                elif s.form.rstrip('PLCTM').endswith('vm'):
                    s.pen[d] = t * (kd + md)
                    if s.dt:                                        # the added mass remembers its own velocity
                        c0, m0 = s.old.content(key, o)
                        me = t * md; s.penold[d] = c0 * min(m0 / s.dt, me)
                else: s.pen[d] = t * (kd + md)
                s.names_ = None
        if 'C' in s.form:                                       # repair: strength 1 - (corner's distance from the face)
            for q, (key, o) in enumerate(s.ff):
                if o > 1: d = 2 * s.ns + q; s.pen[d] = (1 / max(s.face[key].chi, 1e-300) - 1) * s.nu * s.K[d, d]
        if s.dt is None and s.nu == 1: A = s.K
        s.A = A if not s.pen.any() else A + np.diag(s.pen)

    def content(s, key, o):
        f = s.face.get(key)
        if f is None or not hasattr(f, 'dof'): return 0., np.inf if f is None else np.inf
        d = f.dof + o; return s.c[d], (1 / f.phi - 1) * s.M[d, d]

    def solve(s, U=None):
        """velocity of the moving body U; returns force by virtual work.  extra: dict of boundary node values (vector)"""
        U = np.asarray(s.b[s.mv].vel if U is None and s.b else (U if U is not None else (0, 0)), float); s.U = U; n = s.ndof
        Lt = s.nu * s.AL + (s.ML / s.dt if s.dt else 0)
        rhs = -Lt @ U + (s.load / s.dt if s.dt else 0) + s.penold; g = -s.D @ U
        c0 = np.zeros(n); fix = np.zeros(n, bool)
        if s.extra is not None:
            for nd, d in s.bnode.items():
                v = s.extra(nd[0] / 2, nd[1] / 2); c0[2 * d:2 * d + 2] = v; fix[2 * d:2 * d + 2] = True
            rhs = rhs - s.A @ c0; g = g - s.B @ c0
        fr = ~fix; A = s.A[np.ix_(fr, fr)]; B = s.B[:, fr]
        dg = 1 / np.sqrt(np.diag(A)); A *= dg[:, None]; A *= dg; B = B * dg
        bn = 1 / np.maximum(np.sqrt((B ** 2).sum(1)), 1e-300); B = B * bn[:, None]; m = len(B)
        if 'M' in s.form: s.droprow = (.03, (1, 2))
        if getattr(s, 'droprow', None): B, g, bn = B.copy(), g.copy(), bn.copy(); z = [q + r for k, q in s.lrow.items() for r in s.droprow[1] if s.leaf[k].wet < s.droprow[0]]; B[z] = 0; g[z] = 0
        big = max(s.lrow, key=lambda k: (s.leaf[k].wet, k)); keep = np.arange(m) != s.lrow[big]
        s.sys = (A, B, dg, bn, keep)
        K = np.zeros((len(A) + m - 1,) * 2); K[:len(A), :len(A)] = A; K[len(A):, :len(A)] = B[keep]; K[:len(A), len(A):] = B[keep].T
        z = np.where((B[keep] == 0).all(1))[0] + len(A); K[z, z] = 1.
        f = np.r_[rhs[fr] * dg, (g * bn)[keep]]
        lu = sl.lu_factor(K, check_finite=False); z = sl.lu_solve(lu, f, check_finite=False)
        for _ in range(2): z += sl.lu_solve(lu, f - K @ z, check_finite=False)
        s.res = np.abs(K @ z - f).max() / max(np.abs(f).max(), 1e-300)
        c = c0.copy(); c[fr] = z[:len(A)] * dg; p = np.zeros(m); p[keep] = z[len(A):]; p = -p * bn          # A c - B' p = rhs
        s.c = c; s.p = p
        s.Fv = Lt.T @ c + (s.nu * s.LL + (s.MLL / s.dt if s.dt else 0)) @ U - (s.loadL / s.dt if s.dt else 0) - s.D.T @ p
        s.rowerr = np.abs(s.B @ c + s.D @ U).max()
        return s.Fv

    def mineig(s):
        """least eigenvalue of the unit-diagonal energy matrix"""
        A = s.A; d = 1 / np.sqrt(np.diag(A)); return np.linalg.eigvalsh(A * d[:, None] * d)[0]

    def infsup(s):
        """least nonzero eigenvalue of the rows' compliance, each cell's three rows brought to unit own block"""
        s.solve() if not hasattr(s, 'sys') else None
        A, B, dg, bn, keep = s.sys
        S = B @ np.linalg.solve(A, B.T); S = .5 * (S + S.T); m = len(S)
        T = np.zeros_like(S)
        for k in range(0, m, 3):
            w, v = np.linalg.eigh(S[k:k + 3, k:k + 3]); T[k:k + 3, k:k + 3] = (v / np.sqrt(np.maximum(w, 1e-300))) @ v.T
        return np.linalg.eigvalsh(T @ S @ T)[:3], [np.linalg.eigvalsh(S[k:k + 3, k:k + 3])[0] for k in range(0, m, 3)]

    # ---------------- the field seen by the next step
    def refine(s, lf, Q):
        l = s.leaf.get(lf)
        if l is None: return Q
        L = []
        for body in l.Ls:
            for k in range(len(body)):
                L.append(tuple(body[k])); L.append((-body[k, 0], -body[k, 1], 1 - body[k, 2]))
                for r in range(k): L.append(tuple(body[k] - body[r]))
        for f_ in set((c for la in ({s.label(l, P.mean(0)[None])[0] for P, _ in l.Z}) for c in s.cuts(l, la))): L.append(f_)
        for a, b, c in L:
            out = []
            for P in Q:
                d = P @ np.array([a, b]) + c
                if d.min() >= -1e-15 or d.max() <= 1e-15: out.append(P); continue
                for r in (clip(P, a, b, c), clip(P, -a, -b, -c)):
                    if len(r) and area(r) > 0: out.append(r)
            Q = out
        return Q

    def eval(s, lf, x):
        l = s.leaf.get(lf); u = np.zeros((len(x), 2))
        if l is None: return u + s.U
        Wb, Gb = wany(l.Ls, x); w, g = wprod(Wb, Gb); ph = liftphi(Wb, Gb, s.mv)[0]; u += ph[:, None] * s.U
        # points come piece by piece (81 each): one label a piece
        for a in range(0, len(x), 81):
            q = slice(a, a + 81); la = s.label(l, x[q].mean(0)[None])[0]
            V, Gx, Gy, F = s.funcs(lf, l, x[q], w[q], g[q], la)
            for r, (d, _, _) in enumerate(l.sc): u[q] += V[r][:, None] * s.c[2 * d:2 * d + 2]
            for (d, c, v, gx, gy) in F: u[q, c] += v * s.c[d]
        return u


def triq(P):
    X = []; W = []
    for k in range(1, len(P) - 1):
        a, b = P[k] - P[0], P[k + 1] - P[0]; J = a[0] * b[1] - a[1] * b[0]
        X.append(P[0] + TX @ np.array([a, b])); W.append(TW * J)
    X = np.vstack(X); W = np.concatenate(W)
    return X, W


def rect(cx, cy, a, b, th=0.):
    V = np.array([[-a, -b], [a, -b], [a, b], [-a, b]]) / 2; c, s_ = np.cos(th), np.sin(th)
    return V @ np.array([[c, s_], [-s_, c]]) + [cx, cy]


def ngon(cx, cy, r, m, th=0.):
    t = th + 2 * np.pi * np.arange(m) / m; return np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t)])
