"""2-D slow flow in a box, lattice not fitted to the bodies. Unknowns: weight x Q2 on a uniform lattice (cell side 1).
Optional: a side function for a thin plate, and functions that belong to a cut cell or to one side of it.
Convex polygons only. All integrals by clipping into convex parts on which every function is analytic."""
import numpy as np
from numpy.polynomial.legendre import leggauss
H = 1.0
NG = 10
WALLQ = 1
RIDGE = 1e-10
def setng(n):
    global GX, GW, TX, TW
    x, w = leggauss(n); GX = .5 * (x + 1); GW = .5 * w
    # triangle by collapse at vertex 0: point = v0 + r((1-t)(v1-v0) + t(v2-v0)), jacobian r
    R, T = np.meshgrid(GX, GX, indexing='ij'); WW = np.outer(GW * GX, GW)
    TX = np.stack([1 - R.ravel(), (R * (1 - T)).ravel(), (R * T).ravel()], 1); TW = WW.ravel()
setng(NG)

def clip(P, n, c):
    """convex polygon P (k,2) cut to n.x >= c"""
    if len(P) == 0: return P
    s = P[:, 0] * n[0] + P[:, 1] * n[1] - c
    if s.min() >= 0: return P
    if s.max() <= 0: return P[:0]
    out = []; k = len(P)
    for i in range(k):
        j = (i + 1) % k
        a, b = s[i], s[j]
        if a >= 0: out.append(P[i])
        if (a > 0 and b < 0) or (a < 0 and b > 0):
            t = a / (a - b); out.append(P[i] + t * (P[j] - P[i]))
    return np.array(out) if len(out) > 2 else P[:0]
def area(P):
    if len(P) < 3: return 0.
    Q = P - P[0]
    return .5 * np.sum(Q[1:-1, 0] * Q[2:, 1] - Q[1:-1, 1] * Q[2:, 0])

def moments(L):
    """area, centre and equivalent half widths (those of a box with the same second moments) of a set of convex parts"""
    A, C, S = [], [], []
    for P in L:
        o = P[0]; Q = P - o; a = .5 * (Q[1:-1, 0] * Q[2:, 1] - Q[1:-1, 1] * Q[2:, 0]); p, q = Q[1:-1], Q[2:]
        t = a.sum()
        if not t > 0: continue
        c = ((p + q) / 3 * a[:, None]).sum(0) / t
        p, q, r = p - c, q - c, -c
        m = ((p * p + q * q + r * r + p * q + p * r + q * r) / 6 * a[:, None]).sum(0) / t
        A.append(t); C.append(o + c); S.append(m)
    A, C, S = np.array(A), np.array(C), np.array(S); t = A.sum(); f = (A / t)[:, None]
    c = C[0] + ((C - C[0]) * f).sum(0); return t, c, np.sqrt(3 * ((S + (C - c)**2) * f).sum(0))

def white(L):
    A, C, S = [], [], []
    for P in L:
        o = P[0]; Q = P - o; p, q = Q[1:-1], Q[2:]; a = .5 * (p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]); t = a.sum()
        if not t > 0: continue
        c = ((p + q) / 3 * a[:, None]).sum(0) / t; v = [p - c, q - c, np.broadcast_to(-c, p.shape)]; w = sum(v)
        A.append(t); C.append(o + c); S.append(sum(np.einsum('ki,kj,k->ij', z, z, a) for z in v + [w]) / 12 / t)
    A, C, S = np.array(A), np.array(C), np.array(S); f = A / A.sum(); c = C[0] + ((C - C[0]) * f[:, None]).sum(0); d = C - c
    M = 3 * (np.einsum('k,kij->ij', f, S) + np.einsum('k,ki,kj->ij', f, d, d)); l, V = np.linalg.eigh(M)
    return c, V @ np.diag(1 / np.sqrt(np.maximum(l, 1e-15 * l.max()**1.0 * 1e-9))) @ V.T

class Body:
    def __init__(s, V, U=(0, 0, 0), plate=None):
        """V: corners, counterclockwise. U: velocity and spin about the mean corner. plate: None or dict(p, q, t): line of a thin plate from p to q"""
        s.V = np.asarray(V, float); s.U = np.asarray(U, float); s.c = s.V.mean(0); V = s.V
        e = np.roll(V, -1, 0) - V; s.l = np.hypot(e[:, 0], e[:, 1]); s.t = e / s.l[:, None]
        s.n = np.stack([s.t[:, 1], -s.t[:, 0]], 1); s.o = np.sum(s.n * V, 1)
        s.plate = plate
        # convex regions of the outside: (halfplanes, corner index or None); then the inside
        s.reg = []; m = len(V)
        for i in range(m):
            j = (i + 1) % m
            s.reg.append(([(s.n[i], s.o[i]), (s.t[i], s.t[i] @ V[i]), (-s.t[i], -s.t[i] @ V[j])], None))
            s.reg.append(([(s.t[i], s.t[i] @ V[j]), (-s.t[j], -s.t[j] @ V[j])], V[j]))
        s.inside = [(-s.n[i], -s.o[i]) for i in range(m)]
    def dist(s, x):
        """signed only as: >0 outside (distance), <=0 inside; and its gradient"""
        k = x @ s.n.T - s.o; i = np.argmax(k, 1); r = np.arange(len(x)); d = k[r, i].copy(); g = s.n[i].copy()
        out = d > 0
        tt = x @ s.t.T - np.sum(s.t * s.V, 1)       # position along each side
        # nearest side among those seen from outside
        best = np.full(len(x), np.inf); G = g.copy()
        for a in range(len(s.V)):
            ta = np.clip(tt[:, a], 0, s.l[a])
            on = (tt[:, a] >= 0) & (tt[:, a] <= s.l[a]) & (k[:, a] > 0)
            dd = np.where(on, k[:, a], np.inf)
            m = dd < best; best[m] = dd[m]; G[m] = s.n[a]
            y = x - s.V[a]; rr = np.hypot(y[:, 0], y[:, 1]); b = (a - 1) % len(s.V)
            cn = (tt[:, a] <= 0) & (tt[:, b] >= s.l[b]) & out
            m = cn & (rr < best); best[m] = rr[m]; G[m] = y[m] / np.maximum(rr[m, None], 1e-300)
        d[out] = best[out]; g[out] = G[out]
        return d, g

def box(cx, cy, a, b, th=0., U=(0, 0, 0)):
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return Body(np.array([[-a, -b], [a, -b], [a, b], [-a, b]]) @ R.T + [cx, cy], U)
def ngon(cx, cy, r, m=24, th=.1, U=(0, 0, 0)):
    a = th + 2 * np.pi * np.arange(m) / m
    return Body(np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1), U)
def plate(p, q, t, U=(0, 0, 0)):
    """thin plate, thickness t, end centres p, q"""
    p = np.asarray(p, float); q = np.asarray(q, float); e = (q - p) / np.hypot(*(q - p))
    if abs(e[0]) < 1e-14: e = np.array([0., np.sign(e[1])])
    if abs(e[1]) < 1e-14: e = np.array([np.sign(e[0]), 0.])
    n = np.array([-e[1], e[0]])
    return Body(np.array([p - n * t / 2, q - n * t / 2, q + n * t / 2, p + n * t / 2]), U, dict(p=p, q=q, e=e, n=n, t=t))

Z1, Z2 = 2.0, 3.0
def cut01(z):
    """1 below Z1, 0 beyond Z2, twice smooth between"""
    y = np.clip((z - Z1) / (Z2 - Z1), 0, 1)
    return 1 - y**3 * (10 - 15 * y + 6 * y * y), -(30 * y**2 * (1 - y)**2) / (Z2 - Z1)
def side(pl, x):
    """side function of the plate: +1, -1 beside it, the sine of the angle round its ends beyond them; faded away from the plate"""
    e, n = pl['e'], pl['n']; L = np.hypot(*(pl['q'] - pl['p']))
    s = (x - pl['p']) @ e; y = (x - pl['p']) @ n
    v = np.where(s < 0, s, np.where(s > L, s - L, 0.)); r = np.hypot(v, y); r = np.where(r > 0, r, 1e-300)
    E = np.where(v == 0, np.sign(y), y / r)
    gs = np.where(v == 0, 0., -y * v / r**3); gn = np.where(v == 0, 0., v * v / r**3)
    a, da = cut01(np.abs(y)); b, db = cut01(np.abs(v))
    F = E * a * b; fs = gs * a * b + E * a * db * np.sign(v); fn = gn * a * b + E * da * np.sign(y) * b
    return F, fs[:, None] * e + fn[:, None] * n

def quad(P, sing, X, W, depth=0):
    """points and weights on a convex polygon. sing: points where the integrand has an angle dependence"""
    A = area(P)
    if not A > 0: return
    D = np.hypot(*(P[:, None] - P[None]).reshape(-1, 2).T).max()
    if A < 1e-13 * D: return                          # width of rounding size: no area, only noise
    ap = None
    if len(sing) and depth < 90:
        near = []
        for c, dl in sing:
            # distance from c to polygon
            Q = np.roll(P, -1, 0); e = Q - P; l2 = np.sum(e * e, 1); l2[l2 == 0] = 1e-300
            t = np.clip(np.sum((c - P) * e, 1) / l2, 0, 1); d = np.hypot(*(P + t[:, None] * e - c).T).min()
            if (e[:, 0] * (c[1] - P[:, 1]) - e[:, 1] * (c[0] - P[:, 0])).min() > 0: d = 0.
            if D > .8 * max(d, dl): near.append((d, c, dl))
        if len(near) == 1 and near[0][0] < 1e-13 and near[0][2] == 0:
            c = near[0][1]; i = np.argmin(np.hypot(*(P - c).T))
            if np.hypot(*(P[i] - c)) < 1e-12: ap = i
        if near and ap is None and D > 1e-12:
            # halve across the longest extent
            M = P - P.mean(0); C = M.T @ M; w, v = np.linalg.eigh(C); n = v[:, 1]; s = M @ n; c0 = .5 * (s.min() + s.max()) + P.mean(0) @ n
            on = [c for d, c, _ in near if d < 1e-13 and s.min() + 1e-3 * D < (c - P.mean(0)) @ n < s.max() - 1e-3 * D]
            if on: c0 = on[0] @ n                       # cut through the point itself
            quad(clip(P, n, c0), sing, X, W, depth + 1); quad(clip(P, -n, -c0), sing, X, W, depth + 1); return
    k = len(P)
    if ap is None:
        ap = 0; tris = [(P[0], P[i], P[i + 1]) for i in range(1, k - 1)]
    else:
        P = np.roll(P, -ap, 0); tris = []
        for i in range(1, k - 1):
            a, b = P[i], P[i + 1]; e = b - a; l = np.hypot(*e)
            if l == 0: continue
            e = e / l; f = (P[0] - a) @ e; h = abs(e[0] * (P[0] - a)[1] - e[1] * (P[0] - a)[0])
            if not h > 0: continue
            br = [0., l]
            for sg in (1, -1):
                z = h * .8
                while z < 4 * l and len(br) < 80:
                    y = f + sg * z
                    if 0 < y < l: br.append(y)
                    z *= 2.5
            br = np.unique(br)
            for u, v in zip(br[:-1], br[1:]): tris.append((P[0], a + u * e, a + v * e))
    for a, b, c in tris:
        J = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if J > 0: X.append(TX @ np.array([a, b, c])); W.append(TW * J)

def q2(z):
    """three quadratic nodal functions on [0,1] and slopes"""
    return np.stack([(1 - z) * (1 - 2 * z), 4 * z * (1 - z), z * (2 * z - 1)], 1), np.stack([4 * z - 3, 4 - 8 * z, 4 * z - 1], 1)

class Form:
    """N x M cells of side 1. rows: 'cell' | 'split' | 'rule'. own: functions of the pieces. E: side function"""
    def __init__(s, N, M, bodies, rows='cell', own=False, E=False, phi=True, opt=None):
        s.N, s.M, s.B, s.rows, s.own, s.phi = N, M, bodies, rows, own, phi
        s.opt = opt or {}
        s.pl = [b for b in bodies if b.plate is not None] if E or rows != 'cell' else []
        s.useE = E and len(s.pl) > 0
        assert len(s.pl) <= 1
        W = [((1., 0.), 0.), ((1., 0.), float(N)), ((0., 1.), 0.), ((0., 1.), float(M))]
        s.wp = [np.array([x, y], float) for x in (0, N) for y in (0, M)]
        for b in bodies:
            for k in range(len(b.V)):
                p, q = b.V[k], b.V[(k + 1) % len(b.V)]
                for n, c in W:
                    a, d = p @ n - c, q @ n - c
                    if a * d < 0:
                        z = p + a / (a - d) * (q - p)
                        if -1e-9 < z[0] < N + 1e-9 and -1e-9 < z[1] < M + 1e-9: s.wp.append(z)
        # corners close to another surface: the weight varies there on the length of the gap
        s.soft = []
        for b in bodies:
            for c in b.V:
                if not (-1 < c[0] < N + 1 and -1 < c[1] < M + 1): continue
                d = [abs(c[0]), abs(N - c[0]), abs(c[1]), abs(M - c[1])] + [abs(o.dist(c[None])[0][0]) for o in bodies if o is not b]
                if min(d) < .7: s.soft.append((c, max(min(d), 1e-9)))
        s.geom()
    # ---- geometry: wet parts of each cell, pieces A, B behind the cut, boxes
    def ends(s, i, j):
        """for the plate: None (no pair here) or the list of half planes 'behind the cut' (empty list: cut through)"""
        b = s.pl[0]; pl = b.plate; hp = []; mid = pl['p'] @ pl['n']; s.dv = {1: mid, -1: mid}; cd = s.opt.get('cdiv')
        for sg in (1, -1):
            ex = {}
            t = sg * pl['e']; X = [(b.V[:, k] * np.sign(t[k])).max() for k in (0, 1)]; n = np.zeros(2); through = False
            for k, (lo, hi) in enumerate(((i, i + 1), (j, j + 1))):
                if abs(t[k]) < 1e-13: continue
                if t[k] < 0: lo, hi = -hi, -lo
                if X[k] <= lo: return None                          # the end has not come this far
                if X[k] >= hi: through = True; ex[k] = X[k] - hi
                else: n[k] = abs(t[k]) / (hi - X[k])
            if s.opt.get('nocut') and not through: return None
            if through:             # the dividing line ahead of the end starts at the corner that left the cell (cdiv), else at the end's middle
                if cd and min(abs(t)) > 1e-13:
                    cs = {k: b.V[np.argmax(b.V[:, k] * np.sign(t[k]))] @ pl['n'] for k in ex}; w = sum(ex.values())
                    s.dv[sg] = sum(cs[k] * ex[k] for k in ex) / w if w > 0 else cs[min(ex)]
                continue
            n = n / np.hypot(*n) * np.sign(t); hp.append((-n, -(b.V @ n).max()))
            if cd and min(abs(t)) > 1e-13: s.dv[sg] = b.V[np.argmax(b.V @ n)] @ pl['n']
        return hp
    def strips(s, dv):
        """along the plate: (half planes, offset of the dividing line) before its first end, beside it, beyond its second end"""
        pl = s.pl[0].plate; e = pl['e']; a, b = pl['p'] @ e, pl['q'] @ e
        return [([(-e, -a)], dv[-1]), ([(e, a), (-e, -b)], pl['p'] @ pl['n']), ([(e, b)], dv[1])]
    def offs(s, dv, x):
        pl = s.pl[0].plate; e = pl['e']; z = x @ e
        return x @ pl['n'] - np.where(z < pl['p'] @ e, dv[-1], np.where(z > pl['q'] @ e, dv[1], pl['p'] @ pl['n']))
    def geom(s):
        s.T = {}; s.pair = {}; s.bits = {}
        for i in range(s.N):
            for j in range(s.M):
                K = np.array([[i, j], [i + 1, j], [i + 1, j + 1], [i, j + 1.]])
                wet = [(K, [])]
                for b in s.B:
                    if (b.V.max(0) < [i, j]).any() or (b.V.min(0) > [i + 1, j + 1]).any(): continue
                    new = []
                    for P, sg in wet:
                        for hp, c in b.reg:
                            Q = P
                            for n, o in hp:
                                Q = clip(Q, n, o)
                                if len(Q) == 0: break
                            if len(Q) and area(Q) > 0: new.append((Q, sg + ([c] if c is not None else [])))
                    wet = new
                if not wet: continue
                ar = sum(area(P) for P, _ in wet); 
                if not ar > 0: continue
                V = np.concatenate([P for P, _ in wet]); lo, hi = V.min(0), V.max(0)
                full = all(not ((b.V.max(0) > [i, j]).all() and (b.V.min(0) < [i + 1, j + 1]).all()) for b in s.B)
                dry = 0. if full else max(s.dryarea(K), 0.)
                s.T[i, j] = dict(ar=ar, dry=dry, lo=lo, hi=hi, P=[P for P, _ in wet])
                if s.rows == 'bits':
                    s.bits[i, j] = s.connect([P for P, _ in wet])
                if s.pl and s.rows != 'cell':
                    hp = s.ends(i, j)
                    if hp is None: continue
                    pl = s.pl[0].plate; o = pl['p'] @ pl['n']; pc = []
                    for sg in (1, -1):
                        L = []
                        for P, _ in wet:
                            for sp, o in s.strips(s.dv):
                                Q = clip(P, sg * pl['n'], sg * o)
                                for n, c in hp + sp: Q = clip(Q, n, c)
                                if len(Q) and area(Q) > 1e-15: L.append(Q)
                        if L:
                            ar_, c_, a_ = moments(L); pc.append(dict(ar=ar_, lo=c_ - a_, hi=c_ + a_, P=L))      # box by moments: no jump when a tiny bit joins
                    if len(pc) == 2 and min(p['ar'] for p in pc) > 1e-13: s.pair[i, j] = dict(A=pc[0], B=pc[1], hp=hp, dv=dict(s.dv))
        # own function boxes: (centre, half width, kind, cell)
        s.box = []
        if s.own and s.rows == 'bits':
            for k, t in s.T.items():
                if t['dry'] > 0:
                    for m, b in enumerate(s.bits[k]): s.addbox(b, 0, k + (m,), 1 - b['ar'] / (t['ar'] + t['dry']))
        elif s.own:
            for k, t in s.T.items():
                if t['dry'] > 0:
                    s.addbox(t, 0, k, t['dry'])
            s.dv0 = {k: dict(p['dv']) for k, p in s.pair.items()}
            for k, p in s.pair.items():
                a, b = p['A']['ar'], p['B']['ar']
                s.addbox(p['A'], 1, k, b / (a + b)); s.addbox(p['B'], -1, k, a / (a + b))
    def connect(s, Q):
        """connected groups of convex parts that share a stretch of side"""
        n = len(Q); g = list(range(n))
        def touch(P, R):
            for a in range(len(P)):
                p, q = P[a], P[(a + 1) % len(P)]; l = np.hypot(*(q - p))
                if l < 1e-13: continue
                e = (q - p) / l; m = np.array([-e[1], e[0]])
                for b in range(len(R)):
                    u, v = R[b] - p, R[(b + 1) % len(R)] - p
                    if abs(u @ m) < 1e-12 and abs(v @ m) < 1e-12:
                        x, y = sorted((u @ e, v @ e))
                        if min(y, l) - max(x, 0) > 1e-11: return True
            return False
        for a in range(n):
            for b in range(a):
                if g[a] != g[b] and touch(Q[a], Q[b]):
                    o, w = g[a], g[b]; g = [w if z == o else z for z in g]
        out = []
        for z in sorted(set(g)):
            L = [Q[k] for k in range(n) if g[k] == z]; V = np.concatenate(L)
            out.append(dict(ar=sum(area(P) for P in L), lo=V.min(0), hi=V.max(0), P=L))
        return sorted(out, key=lambda t: (round(t['lo'][0], 6), round(t['lo'][1], 6)))
    def addbox(s, t, kind, k, phi):
        if s.opt.get('bbox'): c = .5 * (t['lo'] + t['hi']); a = .5 * (t['hi'] - t['lo'])
        else: _, c, a = moments(t['P'])
        if a.min() <= 0: return
        # mean weight in the piece: beyond the piece, where the weight is larger, the function saturates
        X, W = [], []; cs = [(v, 0.) for b in s.B for v in b.V if np.abs(v - c).max() < 3]
        for P in t['P']: quad(P, cs + s.soft, X, W)
        if not W: return
        W = np.concatenate(W); sw = 0. if s.opt.get('plainw') else float((s.weight(np.concatenate(X))[0] * W).sum() / W.sum())
        s.box.append(dict(c=c, a=a, sw=sw, kind=kind, k=k, phi=phi if s.phi else 1., lo=c - 2 * a, hi=c + 2 * a))
        if kind == 0 and s.useE: s.box.append(dict(c=c, a=a, sw=sw, kind=2, k=k, phi=phi if s.phi else 1., lo=c - 2 * a, hi=c + 2 * a))
    def dryarea(s, K):
        a = 0.
        for b in s.B:
            Q = K
            for n, o in b.inside:
                Q = clip(Q, n, o)
                if len(Q) == 0: break
            a += area(Q) if len(Q) else 0.
        return a
    # ---- lines on which a function of this form is not smooth, inside cell (i, j)
    def lines(s, i, j):
        L = set()
        for b in s.box:
            if b['lo'][0] < i + 1 and b['hi'][0] > i and b['lo'][1] < j + 1 and b['hi'][1] > j:
                for k, m in ((0, i), (1, j)):
                    for v in (b['lo'][k], b['hi'][k]):
                        if m < v < m + 1: L.add((k, v))
        G = [((1., 0.) if k == 0 else (0., 1.), v) for k, v in L]
        if WALLQ:         # quadrature only: a function of a narrow piece turns over within a layer as thick as the piece, also along walls outside the piece
            K4 = np.array([[i, j], [i + 1, j], [i + 1, j + 1], [i, j + 1.]]); seen = set()
            for bx in s.box:
                if not (0 < bx['sw'] < .08 and bx['lo'][0] < i + 1 and bx['hi'][0] > i and bx['lo'][1] < j + 1 and bx['hi'][1] > j): continue
                m = int(np.floor(np.log(bx['sw']) / np.log(6.)))
                for b in s.B:
                    if (b.V.max(0) < [i - .3, j - .3]).any() or (b.V.min(0) > [i + 1.3, j + 1.3]).any(): continue
                    for n, o in b.inside:
                        z = o - K4 @ np.asarray(n)       # distance outside this face
                        if z.max() < 0 or z.min() > .3: continue
                        for q in range(m, 0):
                            if (key := (tuple(n), o, q)) in seen: continue
                            seen.add(key)
                            if z.min() < 6.**q < z.max(): G.append((n, o - 6.**q))
        if s.useE:
            pl = s.pl[0].plate; e, n = pl['e'], pl['n']; c = pl['p'] @ e; o = pl['p'] @ n; ln = np.hypot(*(pl['q'] - pl['p']))
            for v in (c, c + ln, c - Z1, c - Z2, c + ln + Z1, c + ln + Z2): G.append((e, v))
            for v in (o + Z1, o - Z1, o + Z2, o - Z2): G.append((n, v))
        if (i, j) in s.pair:
            pl = s.pl[0].plate; G += [(pl['n'], v) for v in {pl['p'] @ pl['n'], *s.pair[i, j]['dv'].values()}] + s.pair[i, j]['hp'] + [(pl['e'], pl['p'] @ pl['e']), (pl['e'], pl['q'] @ pl['e'])]
        return G
    def sing(s):
        if s.useE: return [s.pl[0].plate['p'], s.pl[0].plate['q']]
        return []
    def split(s, i, j, inside=False):
        """convex parts of the cell on which this form's functions are analytic: list of (polygon, angular points)"""
        K = np.array([[i, j], [i + 1, j], [i + 1, j + 1], [i, j + 1.]]); wet = [(K, [])]
        for b in s.B:
            new = []
            for P, sg in wet:
                for hp, c in b.reg + ([(b.inside, None)] if inside else []):
                    Q = P
                    for n, o in hp:
                        Q = clip(Q, n, o)
                        if len(Q) == 0: break
                    if len(Q): new.append((Q, sg + ([c] if c is not None else [])))
            wet = new
        c4 = [z for z in s.wp if i - 1.2 < z[0] < i + 2.2 and j - 1.2 < z[1] < j + 2.2]
        if c4: wet = [(P, sg + c4) for P, sg in wet]
        for n, v in s.lines(i, j):
            n = np.asarray(n); new = []
            for P, sg in wet:
                a = P @ n - v
                if a.min() >= 0 or a.max() <= 0: new.append((P, sg)); continue
                for Q in (clip(P, n, v), clip(P, -n, -v)):
                    if len(Q): new.append((Q, sg))
            wet = new
        sp = s.sing()
        if sp:
            pl = s.pl[0].plate; e = pl['e']; c0, c1 = pl['p'] @ e, pl['q'] @ e; new = []
            for P, sg in wet:
                m = P.mean(0) @ e
                new.append((P, sg + ([sp[0]] if m < c0 else [sp[1]] if m > c1 else [])))
            wet = new
        return wet
    # ---- functions at points of cell (i, j)
    def weight(s, x):
        d = [b.dist(x) for b in s.B]
        S = np.zeros(len(x)); G = np.zeros((len(x), 2)); one = []
        ins = np.zeros(len(x), bool)
        for q, g in d: ins |= q <= 0
        for k, (q, g) in enumerate([(np.where(q > 0, np.maximum(q, 1e-30), 1.), g) for q, g in d]):
            one.append((1 / q, -g / (q * q)[:, None])); S += 1 / q; G -= g / (q * q)[:, None]
        for q, g in ((x[:, 0], (1, 0)), (s.N - x[:, 0], (-1, 0)), (x[:, 1], (0, 1)), (s.M - x[:, 1], (0, -1))):
            q = np.maximum(q, 1e-30); S += 1 / q; G -= np.asarray(g, float) / (q * q)[:, None]
        w = 1 / (1 + H * S); return w, -H * w[:, None]**2 * G, S, G, one, ins
    def basis(s, i, j, x):
        """scalar functions: ids, values, gradients; lift shares of the bodies; mask of points inside a body"""
        w, gw, S, G, one, ins = s.weight(x)
        a, da = q2(x[:, 0] - i); b, db = q2(x[:, 1] - j)
        P = (a[:, :, None] * b[:, None, :]).reshape(len(x), 9)
        Px = (da[:, :, None] * b[:, None, :]).reshape(len(x), 9); Py = (a[:, :, None] * db[:, None, :]).reshape(len(x), 9)
        ids = [('n', 2 * i + p, 2 * j + q) for p in range(3) for q in range(3)]
        V = [P]; VX = [Px]; VY = [Py]
        if s.useE:
            F, gF = side(s.pl[0].plate, x)
            V.append(P * F[:, None]); VX.append(Px * F[:, None] + P * gF[:, :1]); VY.append(Py * F[:, None] + P * gF[:, 1:])
            ids += [('e', 2 * i + p, 2 * j + q) for p in range(3) for q in range(3)]
        for bx in s.box:
            if not (bx['lo'][0] < i + 1 and bx['hi'][0] > i and bx['lo'][1] < j + 1 and bx['hi'][1] > j): continue
            z = (x - bx['c']) / bx['a']; f = np.maximum(1 - z * z / 4, 0); df = np.where(f > 0, -z / 2, 0) / bx['a']
            B = f[:, 0] * f[:, 1]; Bx = df[:, 0] * f[:, 1]; By = f[:, 0] * df[:, 1]
            q = np.stack([B, B * z[:, 0], B * z[:, 1]], 1)
            qx = np.stack([Bx, Bx * z[:, 0] + B / bx['a'][0], Bx * z[:, 1]], 1); qy = np.stack([By, By * z[:, 0], By * z[:, 1] + B / bx['a'][1]], 1)
            if bx['kind']:
                pl_ = s.pl[0].plate
                if s.opt.get('apex') and abs(bx['kind']) == 1:   # diagnosis: angle round the point where the dividing line starts
                    o_ = (s.dv0[bx['k']][bx['kind']] - pl_['p'] @ pl_['n']) * pl_['n']; pl_ = dict(pl_, p=pl_['p'] + o_, q=pl_['q'] + o_)
                if s.useE: F, gF = side(pl_, x)
                else: F, gF = np.zeros(len(x)), np.zeros((len(x), 2))
                if abs(bx['kind']) == 1: F, gF = .5 * (1 + bx['kind'] * F), .5 * bx['kind'] * gF
                qx = qx * F[:, None] + q * gF[:, :1]; qy = qy * F[:, None] + q * gF[:, 1:]; q = q * F[:, None]
            if bx['sw'] > 0:                              # weight / (weight + its mean): the common factor w is applied below
                z = 1 / (w + bx['sw']); qx = qx * z[:, None] - q * (z * z)[:, None] * gw[:, :1]; qy = qy * z[:, None] - q * (z * z)[:, None] * gw[:, 1:]; q = q * z[:, None]
            V.append(q); VX.append(qx); VY.append(qy); ids += [('o', bx['k'], bx['kind'], m) for m in range(3)]
        V, VX, VY = np.concatenate(V, 1), np.concatenate(VX, 1), np.concatenate(VY, 1)
        VX = VX * w[:, None] + V * gw[:, :1]; VY = VY * w[:, None] + V * gw[:, 1:]; V = V * w[:, None]
        lf = []
        for k, (o1, g1) in enumerate(one):
            So = 1 + H * (S - o1); far = 2 * o1 < S; L = np.where(far, H * w * o1, 1 - w * So)
            lf.append((L, np.where(far[:, None], H * (gw * o1[:, None] + w[:, None] * g1), -gw * So[:, None] - w[:, None] * H * (G - g1))))
        return ids, V, VX, VY, lf, ins
    def points(s, i, j, old=None):
        """quadrature on the wet part of the cell; with an old form, also cut along the old form's lines"""
        parts = s.split(i, j)
        if old is not None:
            oldp = []; 
            for P, sg in parts:
                for Q, s2 in old.split2(P): oldp.append((Q, sg + s2))
            parts = oldp
        X, W = [], []
        for P, sg in parts:
            quad(P, s.marks(sg, P), X, W)
        return (np.concatenate(X), np.concatenate(W)) if X else (np.zeros((0, 2)), np.zeros(0))
    def marks(s, sg, P):
        u = []; [u.append(c) for c in sg if not any(np.hypot(*(c - d)) < 1e-14 for d in u)]
        return [(c, 0.) for c in u] + [(c, d) for c, d in s.soft if np.hypot(*(P.mean(0) - c)) < 3]
    def split2(s, P0):
        """cut a given polygon along this form's own lines"""
        m = P0.mean(0); i, j = int(m[0]), int(m[1])
        if not hasattr(s, '_c'): s._c = {}
        out = []
        for b in [None]:
            wet = [(P0, [])]
            for b in s.B:
                lo, hi = P0.min(0), P0.max(0); new = []
                for P, sg in wet:
                    for hp, c in b.reg + [(b.inside, None)]:
                        Q = P
                        for n, o in hp:
                            Q = clip(Q, n, o)
                            if len(Q) == 0: break
                        if len(Q): new.append((Q, sg + ([c] if c is not None else [])))
                wet = new
            for n, v in s.lines(i, j):
                n = np.asarray(n); new = []
                for P, sg in wet:
                    a = P @ n - v
                    if a.min() >= 0 or a.max() <= 0: new.append((P, sg)); continue
                    for Q in (clip(P, n, v), clip(P, -n, -v)):
                        if len(Q): new.append((Q, sg))
                wet = new
            sp = s.sing()
            if sp:
                pl = s.pl[0].plate; e = pl['e']; c0, c1 = pl['p'] @ e, pl['q'] @ e
                wet = [(P, sg + ([sp[0]] if P.mean(0) @ e < c0 else [sp[1]] if P.mean(0) @ e > c1 else [])) for P, sg in wet]
        return wet
    # ---- matrices
    def assemble(s, re=0., old=None, conv=False, force=None):
        """re = density / dt (mass term). old: (form, solution) read as a function."""
        nb = len(s.B); ix = {}; I, J, KV, RI, RJ, RX, RY = [], [], [], [], [], [], []
        def gid(q): return ix.setdefault(q, len(ix))
        for b in range(nb):
            for m in range(3): gid(('L', b, m))
        rows = {}; ld = []; s.npt = 0; s.ed = 0.; s.shift = {}; emin = {}
        cache = {}; DV, DG = [], []
        for (i, j), t in s.T.items():
            x, W = s.points(i, j, old[0] if old else None)
            if len(W) == 0: continue
            s.npt += len(W)
            ids, V, VX, VY, lf, ins = s.basis(i, j, x)
            if s.useE:
                F, _ = side(s.pl[0].plate, x)
                for p in range(3):
                    for q in range(3):
                        k = ('e', 2 * i + p, 2 * j + q); a = V[:, 3 * p + q]**2 * W
                        e = emin.setdefault(k, [0., 0., np.inf, -np.inf]); e[0] += a.sum(); e[1] += (a * F).sum()
                        e[2] = min(e[2], F.min()); e[3] = max(e[3], F.max())
            cache[i, j] = (x, W, ids, V, VX, VY, lf)
        drop = set()
        for k, e in emin.items():
            s.shift[k] = e[1] / e[0]
            if e[3] - e[2] < 1e-13: drop.add(k)
        for (i, j), (x, W, ids, V, VX, VY, lf) in cache.items():
            ne = 9 if s.useE else 0
            if ne:
                sh = np.array([s.shift[k] for k in ids[9:18]])
                V[:, 9:18] -= sh * V[:, :9]; VX[:, 9:18] -= sh * VX[:, :9]; VY[:, 9:18] -= sh * VY[:, :9]
            C = []; CX = []; CY = []; lid = []
            for b, (L, gL) in enumerate(lf):
                y = x - s.B[b].c
                C += [L, L * y[:, 0], L * y[:, 1]]
                CX += [gL[:, 0], gL[:, 0] * y[:, 0] + L, gL[:, 0] * y[:, 1]]; CY += [gL[:, 1], gL[:, 1] * y[:, 0], gL[:, 1] * y[:, 1] + L]
                lid += [('L', b, m) for m in range(3)]
            if C: V = np.concatenate([np.stack(C, 1), V], 1); VX = np.concatenate([np.stack(CX, 1), VX], 1); VY = np.concatenate([np.stack(CY, 1), VY], 1)
            idl = lid + ids; keep = [k for k, q in enumerate(idl) if q not in drop]
            V, VX, VY = V[:, keep], VX[:, keep], VY[:, keep]; g = np.array([gid(idl[k]) for k in keep])
            Kl = (VX * W[:, None]).T @ VX + (VY * W[:, None]).T @ VY
            DV.append(np.diag(Kl).copy()); DG.append(g)
            if re: Kl += re * ((V * W[:, None]).T @ V)
            I.append(np.repeat(g, len(g))); J.append(np.tile(g, len(g))); KV.append(Kl.ravel())
            t = s.T[i, j]
            sets = [(('T', i, j), t, None, 1.)] if 'skip' not in t else []
            if s.bits and len(s.bits[i, j]) > 1:
                sets = []
                for m, b in enumerate(s.bits[i, j]):
                    mk = np.zeros(len(x), bool)
                    for P in b['P']:
                        e = np.roll(P, -1, 0) - P; c = P.mean(0); ins_ = np.ones(len(x), bool)
                        for k in range(len(P)):
                            if np.hypot(*e[k]) > 1e-13: ins_ &= e[k, 0] * (x[:, 1] - P[k, 1]) - e[k, 1] * (x[:, 0] - P[k, 0]) >= -1e-14
                        mk |= ins_
                    sets.append((('T', i, j, m), b, mk, 1.))
            if (i, j) in s.pair:
                p = s.pair[i, j]; pl = s.pl[0].plate; y = s.offs(p['dv'], x); beh = np.ones(len(x), bool)
                for n, c in p['hp']: beh &= x @ n >= c
                al = p['A']['ar'] / (p['A']['ar'] + p['B']['ar'])
                sets.append((('D', i, j), p['A'], beh & (y > 0), 1 - al)); sets.append((('D', i, j), p['B'], beh & (y < 0), -al))
            for nm, bx, mask, fac in sets:
                c = .5 * (bx['lo'] + bx['hi']); a = .5 * (bx['hi'] - bx['lo']); z = (x - c) / a
                q = np.stack([np.ones(len(x)), z[:, 0], z[:, 1]], 1) * (W * fac)[:, None]
                if s.opt.get('white') and nm[0] == 'D':      # diagnosis: the piece's own axes (second-moment matrix), not the lattice's
                    c, H = white(bx['P']); z = (x - c) @ H
                    q = np.stack([np.ones(len(x)), z[:, 0], z[:, 1]], 1) * (W * fac)[:, None]
                if mask is not None: q = q * mask[:, None]
                r0 = [rows.setdefault(nm + (m,), len(rows)) for m in range(3)]
                nrm = 1 / np.sqrt(bx['ar'] if s.bits else s.T[i, j]['ar']) if nm[0] == 'T' else 1 / np.sqrt(al * (1 - al) * (s.pair[i, j]['A']['ar'] + s.pair[i, j]['B']['ar']))
                RX.append((q.T @ VX * nrm).ravel()); RY.append((q.T @ VY * nrm).ravel())
                RI.append(np.repeat(r0, len(g))); RJ.append(np.tile(g, 3))
            if old or force:
                f = np.zeros((len(x), 2))
                if old:
                    uo, gu = old[0].field(old[1], i, j, x); f += re * uo; s.ed += re * (W * (uo**2).sum(1)).sum()
                if force: f += force(x)
                l = (V * W[:, None]).T @ f
                if conv:   # skew transport, taken from the old field (density / viscosity = conv)
                    adv = np.einsum('pk,pck->pc', uo, gu); dv = VX * uo[:, :1] + VY * uo[:, 1:]
                    l -= .5 * conv * ((V * W[:, None]).T @ adv - (dv * W[:, None]).T @ uo)
                ld.append((g, l))
        import scipy.sparse as sp
        n = len(ix); nr = len(rows); s.ix, s.rw = ix, rows
        K = sp.coo_matrix((np.concatenate(KV), (np.concatenate(I), np.concatenate(J))), (n, n)).toarray()
        RI, RJ = np.concatenate(RI), np.concatenate(RJ)
        BX = sp.coo_matrix((np.concatenate(RX), (RI, RJ)), (nr, n)).toarray(); BY = sp.coo_matrix((np.concatenate(RY), (RI, RJ)), (nr, n)).toarray()
        F = np.zeros((n, 2))
        for g, l in ld: np.add.at(F, g, l)
        s.K, s.BX, s.BY, s.F = K, BX, BY, F
        sc = np.ones(n); nl = 3 * nb; sc[nl:] = 1 / np.sqrt(np.maximum(np.diag(K)[nl:], 1e-300)); s.sc = sc
        ph = {(b['k'], b['kind']): b['phi'] for b in s.box}; ex = np.zeros(n)
        vd = np.zeros(n); np.add.at(vd, np.concatenate(DG), np.concatenate(DV))
        for q, k in ix.items():         # only the viscous part is divided by the share
            if q[0] == 'o': ex[k] = (1 / ph[q[1], q[2]] - 1) * vd[k] / K[k, k] if K[k, k] > 1e-40 else np.inf
        z = np.isinf(ex); ex[z] = 0.; sc = sc / np.sqrt(1 + ex); sc[z] = 0.; s.sc = sc; s.ex = np.where(z, 1., ex / (1 + ex))      # s.ex: the added own energy after scaling to a unit diagonal
        return s
    def solve(s, ridge=RIDGE, rowridge=0.):
        """least energy over the unknowns with every row met. Body motions are data."""
        nl = 3 * len(s.B); n = len(s.ix); sc = s.sc
        G = np.zeros((nl, 2))
        for b, bd in enumerate(s.B): G[3 * b] = bd.U[:2]; G[3 * b + 1, 1] = bd.U[2]; G[3 * b + 2, 0] = -bd.U[2]
        K = s.K * sc[:, None] * sc[None]; K[np.diag_indices(n)] += s.ex; Kf = K[nl:, nl:].copy(); Kf[np.diag_indices(n - nl)] += ridge
        fr = s.F * sc[:, None]; Bx, By = s.BX * sc, s.BY * sc
        # one mean row depends on the others: leave out the one of the emptiest place
        ro = [k for q, k in s.rw.items()]; un = [q for q in s.rw if q[0] == 'T' and len(q) == 4 and q[3] == 0 and s.T[q[1], q[2]]['dry'] == 0 and (q[1], q[2]) not in s.pair]
        dr = s.rw[max(un, key=lambda q: s.T[q[1], q[2]]['ar'] - 1e-6 * (q[1] + q[2]))] if un else 0
        ro = [k for k in ro if k != dr]
        if rowridge:                  # two rooms (nearly) shut off from each other: one mean row depends on the others in each
            pl = s.pl[0].plate; sd = lambda q: (np.array([q[1] + .5, q[2] + .5]) - pl['p']) @ pl['n'] > 0
            q0 = [q for q in un if s.rw[q] == dr][0]; dr2 = s.rw[max([q for q in un if sd(q) != sd(q0)], key=lambda q: s.T[q[1], q[2]]['ar'] - 1e-6 * (q[1] + q[2]))]; ro = [k for k in ro if k != dr2]
        B1, B2 = Bx[np.ix_(ro, range(nl, n))], By[np.ix_(ro, range(nl, n))]
        r = fr[nl:] - K[nl:, :nl] @ G
        from scipy.linalg import cho_factor, cho_solve, solve_triangular, qr
        gd = Bx[np.ix_(ro, range(nl))] @ G[:, 0] + By[np.ix_(ro, range(nl))] @ G[:, 1]; A = None
        if len(ro) <= 1000:           # orthogonal triangular form: loses half as many digits in narrow openings
            Lk = np.linalg.cholesky(Kf); nf = n - nl; C = solve_triangular(Lk, np.concatenate([B1.T, B2.T], 1), lower=True); C = np.concatenate([C[:, :len(ro)], C[:, len(ro):]])
            d = 1 / np.sqrt((C**2).sum(0)); C = C * d; rh = solve_triangular(Lk, r, lower=True); rh = np.concatenate([rh[:, 0], rh[:, 1]])
            if False:
                Q, S, Vt = np.linalg.svd(C, full_matrices=False); kp = S > 1e-6; g1 = np.where(kp, -(Vt @ (gd * d)) / np.where(kp, S, 1), 0)
                Q = Q * kp; y = rh - Q @ (Q.T @ rh) + Q @ g1; lam = d * (Vt.T @ (np.where(kp, (Q.T @ rh - g1) / np.where(kp, S, 1), 0)))
                s.smin = S.min()
            else:
                Q, R_ = np.linalg.qr(C); g1 = solve_triangular(R_, -gd * d, trans='T'); y = rh - Q @ (Q.T @ rh); y = y - Q @ (Q.T @ y) + Q @ g1; lam = d * solve_triangular(R_, Q.T @ rh - g1)
                s.smin = None
            u = solve_triangular(Lk.T, np.stack([y[:nf], y[nf:]], 1), lower=False)
            s.C = C
        else:
            c = cho_factor(Kf, lower=True); Y1, Y2 = cho_solve(c, B1.T), cho_solve(c, B2.T); A = B1 @ Y1 + B2 @ Y2
            A = .5 * (A + A.T); d = 1 / np.sqrt(np.diag(A)); A = A * d[:, None] * d[None]
            z = cho_solve(c, r); rhs = (B1 @ z[:, 0] + B2 @ z[:, 1] + gd) * d
            ca = cho_factor(A, lower=True); lam = cho_solve(ca, rhs); lam += cho_solve(ca, rhs - A @ lam); lam = lam * d
            u = z - np.stack([Y1 @ lam, Y2 @ lam], 1)
        U = np.concatenate([G, u]); s.Kf = Kf; s.B12 = (B1, B2)
        s.lam = np.zeros(len(s.rw)); s.lam[ro] = lam
        s.u = U * sc[:, None]; s.uid = s.ix
        R = K @ U + np.stack([Bx.T @ s.lam, By.T @ s.lam], 1) - fr
        s.rowres = np.abs(Bx @ U[:, 0] + By @ U[:, 1]).max()
        s.force = [np.array([R[3 * b, 0], R[3 * b, 1], R[3 * b + 1, 1] - R[3 * b + 2, 0]]) for b in range(len(s.B))]
        s.nf = n - nl; s.nr = len(ro)
        return s
    def field(s, u, i, j, x):
        """velocity (rigid motion inside the bodies) and gradient at points of cell (i, j)"""
        ids, V, VX, VY, lf, ins = s.basis(i, j, x)
        co = np.zeros((V.shape[1], 2))
        for k, q in enumerate(ids):
            m = s.ix.get(q)
            if m is not None: co[k] += u[m]
            if q[0] == 'e' and m is not None: co[k - 9] -= s.shift[q] * u[m]
        v = V @ co; g = np.stack([VX @ co, VY @ co], 2)
        for b, (L, gL) in enumerate(lf):
            bd = s.B[b]; y = x - bd.c; rg = np.stack([bd.U[0] - bd.U[2] * y[:, 1], bd.U[1] + bd.U[2] * y[:, 0]], 1)
            v += L[:, None] * rg; g += rg[:, :, None] * gL[:, None, :]
            g[:, 0, 1] -= L * bd.U[2]; g[:, 1, 0] += L * bd.U[2]
        if ins.any():
            for b in s.B:
                d, _ = b.dist(x); m = d <= 0; y = x - b.c
                v[m] = np.stack([b.U[0] - b.U[2] * y[m, 1], b.U[1] + b.U[2] * y[m, 0]], 1); g[m] = [[0, -b.U[2]], [b.U[2], 0]]
        return v, g
FORMS = dict(Ra=dict(rows='rule', E=True, own=True, opt=dict(cdiv=1, apex=1)), Rw=dict(rows='rule', E=True, own=True, opt=dict(cdiv=1, white=1)), Rkw=dict(rows='rule', E=True, own=True, opt=dict(white=1)), P1=dict(rows='cell', own=True, opt=dict(plainw=1)), R1=dict(rows='rule', E=True, own=True, opt=dict(plainw=1)), Pb=dict(rows='cell', own=True, opt=dict(bbox=1)), Rb=dict(rows='rule', E=True, own=True, opt=dict(bbox=1)), B=dict(rows='bits'), Bo=dict(rows='bits', own=True), P=dict(rows='cell'), Po=dict(rows='cell', own=True), Pn=dict(rows='cell', own=True, phi=False),
             S=dict(rows='rule', E=True, opt=dict(nocut=1)), R0=dict(rows='rule', E=True, opt=dict(cdiv=1)), Rk=dict(rows='rule', E=True, own=True), R=dict(rows='rule', E=True, own=True, opt=dict(cdiv=1)),
             Rn=dict(rows='rule', E=True, own=True, phi=False))
def run(N, M, bodies, form, **k):
    f = Form(N, M, bodies, **FORMS[form]); f.assemble(**k); f.solve(); return f
