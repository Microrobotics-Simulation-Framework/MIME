"""Slow and unsteady viscous flow in the plane on meshes fitted to the outlines: velocity of order p, continuous pressure of order p - 1, curved sides, sizes graded into corners and gaps.

General part. Scene here: dict(room=shape, ends=(x, y), walls=[shape, ...], bodies=[dict(shapes=[shape, ...], c=(x, y)), ...], mu=1., rho=0.)
shape: ('poly', [[x, y], ...]) | ('disc', (x, y), R) | ('box', (x, y), lx, ly, angle)          overlapping shapes of one solid are united exactly
ends: each 'wall' | 'open' (no traction) | 'per' (periodic), for the sides of a rectangular room"""
import numpy as np, scipy.sparse as sp
from netgen.geom2d import SplineGeometry
from netgen.meshing import MeshingParameters
import ngsolve as ng
from ngsolve import dx, ds, InnerProduct, Sym, Grad, div, CF, x as X_, y as Y_
from shape import *


class Invalid(Exception): pass


def pieces(q, own):
    if q[0] == 'poly': return poly(q[1], own)
    if q[0] == 'disc': return disc(q[1], q[2], own)
    c, lx, ly, a = np.array(q[1], float), q[2], q[3], q[4] if len(q) > 4 else 0.; e = np.array([np.cos(a), np.sin(a)]); n = np.array([-e[1], e[0]]); return poly([c + i * lx / 2 * e + j * ly / 2 * n for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))], own)


class Geo:
    """fluid outline of a scene: closed curves, owner of each piece (-1 room or fixed wall, k body, 'x0' ... open or periodic side)"""
    def __init__(g, sc):
        g.sc = sc; g.nb = len(sc['bodies']); q = sc['room']; ends = sc.get('ends', ('wall', 'wall')); g.ends = ends; R = pieces(q, -1); g.roomp = R; P = np.array([s.p for s in R]); g.lo, g.hi = P.min(0), P.max(0)
        if q[0] == 'disc': g.lo, g.hi = np.array(q[1]) - q[2], np.array(q[1]) + q[2]
        g.per = np.array([e == 'per' for e in ends]); L = g.hi - g.lo; g.L = L; sh = [d for d in np.ndindex(3, 3)]; g.shifts = [np.array([(i - 1) * L[0], (j - 1) * L[1]]) for i, j in sh if (i == 1 or g.per[0]) and (j == 1 or g.per[1])]
        g.bodies = []; all_ = []
        for k, B in enumerate([dict(shapes=[w], fixed=1) for w in sc.get('walls', [])] + sc['bodies']):
            o = -1 if 'fixed' in B else k - len(sc.get('walls', [])); own = [pieces(z, o) for z in B['shapes']]
            if o >= 0: g.bodies.append(union(own) if len(own) > 1 else own[0])
            for d in g.shifts: all_ += [[s.moved(d) for s in z] for z in own] if d.any() else own
        g.solids = all_; g.checks(); S = union([Room(flip(R))] + all_); g.S = S
        for s in S:
            s.side = None
            if s.own == -1 and not s.arc:
                for a in (0, 1):
                    for z, v in (('0', g.lo[a]), ('1', g.hi[a])):
                        if ends[a] != 'wall' and abs(s.p[a] - v) < 1e-9 * L[a] and abs(s.q[a] - v) < 1e-9 * L[a] and not any(w[0].own == -1 and min(b.dist(s.at(np.array([.5])))[0] for b in w) < 1e-11 for w in all_): s.side = 'xy'[a] + z if ends[a] == 'per' else 'e%d' % (2 * a + int(z))
    def checks(g):
        """bodies that overlap or cross walls"""
        g.notes = []; F = [('wall', [flip(g.roomp)], None)] if not g.per.any() and 'open' not in g.ends else []
        n = g.nb
        for i in range(n):
            for j in range(i, n):
                for d in g.shifts:
                    if i == j and (not d.any()): continue
                    B = [s.moved(d) for s in g.bodies[j]]; A = g.bodies[i]
                    if i == j and any(s.own == i and len(g.bodies[i]) for s in A) and g.per.any() and np.ptp([s.p for s in A], 0)[np.argmax(abs(d))] >= abs(d).max() - 1e-9: continue      # a body that meets its own image
                    x = [p for a in A for b in B for p in meet(a, b) if len(a.par(p)) and len(b.par(p))]
                    if x or within(A, B[0].p[None])[0] > .5 or within(B, A[0].p[None])[0] > .5: g.notes.append('bodies %d and %d overlap or touch' % (i, j))
        for i in range(n):
            A = g.bodies[i]
            for z in ([] if g.per.any() else [g.roomp]) + [pieces(w, -1) for w in g.sc.get('walls', [])]:
                if any(len(a.par(p)) and len(b.par(p)) for a in A for b in z for p in meet(a, b)): g.notes.append('body %d meets a wall' % i)
    def gap(g, x, n, me):
        """free width in front of points on piece me, along and near the normal into the fluid"""
        o = np.full(len(x), np.inf)
        for s in g.S:
            if s is me or s.side or min(np.hypot(*(s.p - me.q)), np.hypot(*(s.q - me.p))) < 1e-10: continue
            if s.arc: y = s.c + s.R * (x - s.c) / np.maximum(np.hypot(*(x - s.c).T), 1e-300)[:, None]; d = s.dist(x); y = np.where(abs(np.hypot(*(x - y).T) - d)[:, None] < 1e-12 + 1e-9 * d[:, None], y, np.where((np.hypot(*(x - s.p).T) < np.hypot(*(x - s.q).T))[:, None], s.p, s.q))
            else: e = s.q - s.p; t = np.clip((x - s.p) @ e / s.L ** 2, 0, 1); y = s.p + t[:, None] * e; d = s.dist(x)
            c = ((y - x) * n).sum(1); m = c > .2 * d; o = np.where(m, np.minimum(o, d), o)
        return o


def outline(g, h=.5, eps=.02, gapel=1., lay=1e300, grade=.3, small=.6):
    """h largest side; eps * local width at corners; gapel sides across a gap; lay: largest side at solids"""
    G = SplineGeometry(); P, S = [], []; key = {}
    def pt(x):
        k = tuple(np.round(x / 1e-9).astype(np.int64))
        for d in np.ndindex(3, 3):
            z = (k[0] + d[0] - 1, k[1] + d[1] - 1)
            if z in key: return key[z]
        P.append(x); key[k] = G.AppendPoint(float(x[0]), float(x[1])); return key[k]
    mp = MeshingParameters(maxh=h, grading=grade); n = {}; g.names = {}; cor = []
    for s in g.S: n.setdefault(tuple(np.round(s.p, 9)), []).append(s)
    for s in g.S:
        nx = n.get(tuple(np.round(s.q, 9)), []); s.kq = False
        for t in nx:
            u, v = s.tan(1.), t.tan(0.)
            if abs(u[0] * v[1] - u[1] * v[0]) > 1e-6 or u @ v < 0: s.kq = True; cor.append((s.q, s, t))
    done = {}
    def put(s, copy=None):
        i, j = pt(s.p), pt(s.q); nm = s.side or ('w' if s.own < 0 else 'b%d_%d_%d' % (s.own, round(s.img[0] / g.L[0]), round(s.img[1] / g.L[1]))); g.names[nm] = s; kw = dict(leftdomain=0, rightdomain=1, bc=nm)
        if copy is not None: kw['copy'] = copy
        if s.arc and abs(s.a1 - s.a0) > np.pi / 2 + 1e-9: put(s.cut(0, .5)); put(s.cut(.5, 1)); return None
        if s.arc: w = abs(s.a1 - s.a0) / 2; m = s.c + s.R / np.cos(w) * (s.at(.5) - s.c) / s.R; k = G.AppendPoint(float(m[0]), float(m[1])); return G.Append(['spline3', i, k, j], **kw)
        return G.Append(['line', i, j], **kw)
    for s in g.S:
        if s.side and s.side[0] in 'xy':
            if s.side[1] == '1': continue
            a = 'xy'.index(s.side[0]); d = np.zeros(2); d[a] = g.L[a]; t = [t for t in g.S if t.side == s.side[0] + '1' and np.hypot(*(t.q - s.p - d)) < 1e-8 and np.hypot(*(t.p - s.q - d)) < 1e-8]
            if not t: raise ValueError('periodic sides do not match')
            k = put(s); r = Seg(t[0].q, t[0].p, own=-1); r.side = t[0].side; i, j = pt(r.p), pt(r.q); G.Append(['line', i, j], leftdomain=1, rightdomain=0, bc=r.side, copy=k); g.names[r.side] = t[0]
        else: put(s)
    lim = {}
    pts = []
    for s in g.S:
        t = np.unique(np.r_[0., np.geomspace(1e-6, .5, 150), 1 - np.geomspace(1e-6, .5, 150), 1., np.linspace(0, 1, 400)]); x = s.at(t); T = s.tan(t); nn = np.stack([T[:, 1], -T[:, 0]], 1); w = np.minimum(g.gap(x, nn, s) * gapel, h) if not s.side else np.full(len(t), h)
        if s.arc: w = np.minimum(w, small * s.R)
        if not s.side: w = np.minimum(w, lay)
        for c, a, b in cor:
            r = np.hypot(*(x - c).T)
            if r.min() < 10 * h: e = eps * min(h, a.L, b.L); w = np.minimum(w, np.maximum(e, .5 * r)) if s in (a, b) else np.minimum(w, np.maximum(e, 1. * r))
        u = 0.; L = s.L
        while True:
            z = float(np.interp(u, t, w)); y = s.at(u)
            if z < h: mp.RestrictH(x=float(y[0]), y=float(y[1]), z=0, h=z); pts.append(z)
            if u >= 1: break
            u = min(1., u + .5 * z / L)
    return G, mp, pts


def mesh(g, h=.5, grade=.3, **k):
    """the mesher now and then gives up on an outline: another grading and a slightly smaller side, at most five times, said in g.tries"""
    for i, (a, b) in enumerate(((1, 1), (.97, .9), (.93, 1.1), (.9, .8), (.85, 1.2), (.8, .7))):
        try: G, mp, _ = outline(g, h * a, grade=grade * b, **k); g.tries = i; m = G.GenerateMesh(mp); return m
        except Exception as e:
            if 'meshing' not in str(e): raise
            err = e
    raise RuntimeError('no mesh in six tries: %s' % err)


class Flow:
    """one mesh, one viscosity and mass rate alpha = rho / dt; factor once, solve many"""
    def __init__(f, sc, p=4, alpha=0., geo=None, **k):
        f.g = g = geo or Geo(sc); f.sc = sc; f.mu = sc.get('mu', 1.); f.alpha = alpha; f.p = p; nb = g.nb
        if alpha: k.setdefault('lay', 1.5 * (f.mu / alpha) ** .5)
        f.m = m = ng.Mesh(mesh(g, **k)); m.Curve(p + 1 if any(s.arc for s in g.S) else 1); per = g.per.any(); wrap = ng.Periodic if per else (lambda z: z); f.fixed = '|'.join(n for n in g.names if n[0] in 'wb')
        V = wrap(ng.VectorH1(m, order=p, dirichlet=f.fixed)); Q = wrap(ng.H1(m, order=p - 1)); f.X = X = V * Q; (u, q), (v, r) = X.TnT(); f.o = 2 * p + 2
        A = ng.BilinearForm(X, symmetric=True); A += (2 * f.mu * InnerProduct(Sym(Grad(u)), Sym(Grad(v))) - div(u) * r - div(v) * q + alpha * u * v) * dx(bonus_intorder=2); A.Assemble(); f.A = A
        s = 1. / max(f.mu, 1e-300); P = ng.BilinearForm(X, symmetric=True); e = 1e-9; P += (2 * f.mu * InnerProduct(Sym(Grad(u)), Sym(Grad(v))) - div(u) * r - div(v) * q + alpha * u * v - e * s * q * r) * dx(bonus_intorder=2); P.Assemble(); f.P = P; f.inv = P.mat.Inverse(X.FreeDofs(), inverse='umfpack'); f.n = X.ndof; f.rooms(); f.f0 = ng.LinearForm(X).Assemble()
    def rooms(f):
        """connected bits of fluid; whether each has an open side"""
        E = np.array([[v.nr for v in e.vertices][:3] for e in f.m.Elements(ng.VOL)]); n = f.m.nv; M = sp.csr_matrix((np.ones(2 * len(E)), (E[:, [0, 1]].ravel(), E[:, [1, 2]].ravel())), (n, n))
        if f.g.per.any():
            x = np.array([v.point for v in f.m.vertices]); from scipy.spatial import cKDTree; t = cKDTree(x)
            for a in (0, 1):
                if f.g.per[a]: i = np.flatnonzero(abs(x[:, a] - f.g.lo[a]) < 1e-9); d = np.zeros(2); d[a] = f.g.L[a]; r, j = t.query(x[i] + d); k = r < 1e-7; M = M + sp.csr_matrix((np.ones(k.sum()), (i[k], j[k])), (n, n))
        f.nroom, c = sp.csgraph.connected_components(M, directed=False); f.vroom = c; f.room = c[E[:, 0]]; op = np.zeros(f.nroom, bool)
        for s in f.m.Elements(ng.BND):
            z = s.mat
            if z[0] == 'e': op[c[s.vertices[0].nr]] = True
        f.open = op
    def rigid(f, W):
        """boundary data: speeds (vx, vy, spin) of each body"""
        W = np.asarray(W, float).reshape(-1, 3); d = {}
        for n in f.g.names:
            if n[0] == 'b': b, i, j = map(int, n[1:].split('_')); c = np.array(f.sc['bodies'][b]['c']) + [i * f.g.L[0], j * f.g.L[1]]; w = W[b]; d[n] = CF((w[0] - w[2] * (Y_ - c[1]), w[1] + w[2] * (X_ - c[0])))
        return d
    def lift(f, W):
        s = ng.GridFunction(f.X); d = f.rigid(W); s.components[0].Set(f.m.BoundaryCF(d, default=CF((0, 0))), definedon=f.m.Boundaries(f.fixed)); return s
    def net(f, s):
        """net flow a room asked by boundary data, over the size of the flow through its walls"""
        q = np.array(ng.Integrate(div(s.components[0]), f.m, ng.VOL, element_wise=True, order=2 * f.p + 2)); z = np.bincount(f.room, q, f.nroom); n = ng.specialcf.normal(2)
        w = np.array(ng.Integrate(ng.Norm(s.components[0]), f.m, ng.BND, order=2 * f.p)); return np.where(f.open, 0, z) / max(float(w), 1e-300)
    def solve(f, W=None, load=None, tol=1e-12, check=True, cycles=8, basis=10):
        """field for body speeds W and a load (linear form)"""
        s = f.lift(W) if W is not None else ng.GridFunction(f.X)
        if check and W is not None:
            z = f.net(s)
            if abs(z).max() > 1e-5: raise Invalid('sealed room asked for a net flow: %s of the wall flow' % np.array2string(z, precision=2))
        b = f.f0.vec if load is None else load.vec; r = s.vec.CreateVector(); d = s.vec.CreateVector(); nv = f.X.components[0].ndof; F = np.array(f.X.FreeDofs()); x = s.vec.FV().NumPy(); f.res = []; v0 = int(f.m.nv)
        def level(z):                                       # a closed room's pressure has a free constant: its mean at the corners is set to nought
            if f.g.per.any(): return z
            p = z[nv:nv + v0]; n = np.maximum(np.bincount(f.vroom, minlength=f.nroom), 1); m = np.where(f.open, 0, np.bincount(f.vroom, p, f.nroom) / n); p -= m[f.vroom]; return z
        def prec(y, res):                                   # P^-1 of (b - A y) or of A y
            q = r.CreateVector(); q.FV().NumPy()[:] = y; r.data = f.A.mat * q
            if res: r.FV().NumPy()[:] = b.FV().NumPy() - r.FV().NumPy()
            r.FV().NumPy()[~F] = 0; d.data = f.inv * r; return level(d.FV().NumPy().copy())
        z = prec(x, True)
        if load is None and not np.abs(z).max() and not np.abs(x).max(): f.leak = 0.; return s
        x += z; level(x)
        for cyc in range(cycles):
            z = prec(x, True); su = max(np.abs(x[:nv]).max(), 1e-300); sp_ = max(np.abs(x[nv:]).max(), 1e-300); f.res.append(float(np.abs(z[:nv]).max() / su)); f.leak = f.volume(s, b)
            if f.res[-1] < tol and f.leak < 1e-9 or cyc > 2 and f.res[-1] > .5 * f.res[-3] and f.leak < 1e-7: break
            w = np.r_[np.full(nv, 1 / su), np.full(len(x) - nv, 1 / sp_)]; V = [z * w]; be = np.linalg.norm(V[0]); V[0] = V[0] / be; H = np.zeros((basis + 1, basis))
            for k in range(basis):                         # least squares over the last few corrections (GMRES): a pocket behind a tight film is one slow direction, found at once
                y = prec(V[k] / w, False) * w
                for _ in range(2):
                    for l, a in enumerate(V): c = a @ y; H[l, k] += c; y -= c * a
                H[k + 1, k] = np.linalg.norm(y); n = k + 1
                if H[k + 1, k] < 1e-12 * abs(H[:k + 1, k]).max(): break
                V.append(y / H[k + 1, k]); c, e = np.linalg.lstsq(H[:n + 1, :n], np.r_[be, np.zeros(n)], rcond=None)[:2]
                if len(e) and e[0] ** .5 < max(1e-10 * be, .1 * tol): break
            c = np.linalg.lstsq(H[:n + 1, :n], np.r_[be, np.zeros(n)], rcond=None)[0]; x += sum(a * q for a, q in zip(c, V)) / w; level(x)
        if not cycles: return s                             # only for the planted fault of ctl5.py
        f.worst = max(getattr(f, 'worst', 0.), f.leak)
        if f.leak > 1e-6: raise RuntimeError('volume not kept: %.1e of the work' % f.leak)
        return s
    def volume(f, s, b):
        """work of the pressure on the volume the equations have lost, over the work of the flow: the relative error of the force from lost volume"""
        r = s.vec.CreateVector(); r.data = f.A.mat * s.vec - b; nv = f.X.components[0].ndof; a = s.vec.FV().NumPy(); y = r.FV().NumPy(); p = a[nv:]; e = f.A.mat * s.vec; r.data = e; work = abs(a[:nv] @ r.FV().NumPy()[:nv]) + abs(p @ r.FV().NumPy()[nv:]); return float(abs(p @ (r.FV().NumPy() - b.FV().NumPy())[nv:]) / max(work, 1e-300))
    def units(f, **k): f.G = [f.solve(w, **k) for w in np.eye(3 * f.g.nb)]; return f.G
    def lifts(f): f.Lf = [f.lift(w) for w in np.eye(3 * f.g.nb)]; return f.Lf
    def force(f, s, load=None):
        """force and torque of the fluid on each body (balance of the weak form against rigid boundary data)"""
        if not hasattr(f, 'Lf'): f.lifts()
        r = s.vec.CreateVector(); r.data = f.A.mat * s.vec
        if load is not None: r.data -= load.vec
        return -np.array([ng.InnerProduct(r, l.vec) for l in f.Lf])
    def resist(f, **k):
        """resistance matrix by energies"""
        G = f.units(**k); r = G[0].vec.CreateVector(); R = np.zeros((len(G),) * 2)
        for i, a in enumerate(G):
            r.data = f.A.mat * a.vec
            for j, b in enumerate(G): R[i, j] = ng.InnerProduct(r, b.vec)
        f.asym = abs(R - R.T).max() / abs(R).max(); return .5 * (R + R.T)
    def moments(f, s): return dict(div=ng.Integrate(div(s.components[0]) ** 2, f.m) ** .5, E=ng.Integrate(2 * f.mu * InnerProduct(Sym(Grad(s.components[0])), Sym(Grad(s.components[0]))), f.m, order=f.o), K=.5 * f.sc.get('rho', 0.) * ng.Integrate(s.components[0] ** 2, f.m, order=f.o))

    def at(f, S, x, W=None):
        """velocity (len(S), n, 2) at points: the field in fluid, rigid motion inside bodies (W: speeds for each field), nought in walls. f.miss: points found in no element"""
        g = f.g; x = np.array(x, float).reshape(-1, 2).copy(); own = np.full(len(x), -9); im = np.zeros((len(x), 2))
        for a in (0, 1):
            if g.per[a]: x[:, a] = g.lo[a] + (x[:, a] - g.lo[a]) % g.L[a]
        out = np.zeros((len(S), len(x), 2)); own[within(g.roomp, x) < .5] = -1
        for s in g.solids:
            q = within(s, x) > .5; own[q] = s[0].own; im[q] = s[0].img
        fl = np.flatnonzero(own == -9)
        ok = np.ones(len(fl), bool); y = x[fl].copy()
        for tr, dl in enumerate((0, 1e-10, 1e-8, 1e-6)):
            todo = np.flatnonzero(~ok) if tr else np.arange(len(fl))
            if not len(todo): break
            for sg in ((0, 0),) if not tr else ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)):
                if not len(todo): break
                w = y[todo] + dl * np.array(sg); mp = f.m(w[:, 0], w[:, 1]); nr = np.array(mp['nr']) if mp.dtype.names else np.array([q.nr for q in mp]); good = nr >= 0
                if tr == 0: ok[:] = good
                if good.any():
                    for i, s in enumerate(S): out[i, fl[todo[good]]] = s.components[0](mp[good])
                ok[todo[good]] = True; todo = todo[~good]
        f.miss = int((~ok).sum()); bad = fl[~ok]
        if len(bad):                                        # on an outline to roundoff: the speed of the nearest piece
            d = np.stack([s.dist(x[bad]) for s in g.S]); k = d.argmin(0); f.missd = float(d.min(0).max())
            for b, j in zip(bad, k): own[b] = g.S[j].own; im[b] = g.S[j].img
        if W is not None:
            for i in range(len(S)):
                w = np.asarray(W[i]).reshape(-1, 3)
                for b in range(g.nb): m = own == b; q = x[m] - np.array(f.sc['bodies'][b]['c']) - im[m]; out[i, m] = w[b, :2] + w[b, 2] * np.stack([-q[:, 1], q[:, 0]], 1)
        f.own = own; f.im = im; return out
