"""mix.py: rigid bodies whose skin has corners AND round parts, in one closed room, as a potential whose curl is the flow. One weight for the whole skin.
psi = w S + g T for each body, + w_0 T_0 for the room; 1/D^2 = sum of the skin pieces' shares; g = w P q / prod(1 + 2 t). REST (a = 0) and one step from rest (a = density / step).
python mix.py key=value ... (several cases: separate by spaces, keys by commas). var: K one rule (corner share) | S straight sides told | R no corner share | F facets | Q planted (one power of D less) | Z no told corner, share cut off at sig"""
import os, sys, json, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl, triangle
from taylor import T, H3, H5
from hct import Grid, bspl, tens, bis, gauss
from shape import Shape, Arc
BASE = dict(name='half', ang=0., by='wall', gap=.1, var='K', lev=0, a=-1., L=.5, B=.3, H=.25, H0=.16, sc=.004, sn=1., g=.6, eps=2.5e-6, th=1., ng=6, rg=7, cut=2, sig=0., cs=.25, plain=0, trim=1, x=3.9)
ROOM = (8., 6.)
def mul(p, q): p = [p[i][:, None] if p[i].ndim < q[i].ndim else p[i] for i in range(6)]; return np.stack([p[0] * q[0], p[1] * q[0] + p[0] * q[1], p[2] * q[0] + p[0] * q[2], p[3] * q[0] + 2 * p[1] * q[1] + p[0] * q[3], p[4] * q[0] + p[1] * q[2] + p[2] * q[1] + p[0] * q[4], p[5] * q[0] + 2 * p[2] * q[2] + p[0] * q[5]])
def cross(a, b): return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
class Room:
    def __init__(s, H, lev):
        ax = lambda b: bis(np.sort(np.r_[np.linspace(0, b, int(round(b / H)) + 1), .03, .1, b - .03, b - .1]), lev); s.x, s.y = ax(ROOM[0]), ax(ROOM[1]); p = lambda k: np.r_[[k[0]] * 3, k, [k[-1]] * 3]; s.tx, s.ty = p(s.x), p(s.y); s.nx, s.ny = len(s.tx) - 8, len(s.ty) - 8; s.n = s.nx * s.ny
    def funcs(s, X):
        i, N, N1, N2 = bspl(s.tx, X[:, 0]); j, M, M1, M2 = bspl(s.ty, X[:, 1]); o = np.ones(len(X)); z = 0 * o; V = tens(N, (N1, N2), M, (M1, M2), (o, z), (z, o), (z, z, z), (z, z, z)); I = i[:, None] + np.arange(4) - 2; J = j[:, None] + np.arange(4) - 2; ok = ((I >= 0) & (I < s.nx))[:, :, None] & ((J >= 0) & (J < s.ny))[:, None, :]; return np.where(ok, I[:, :, None] * s.ny + J[:, None, :], -1).reshape(len(X), 16), V
    def points(s, ng): x, wx = gauss(s.x, ng); y, wy = gauss(s.y, ng); X, Y = np.meshgrid(x, y, indexing='ij'); return np.stack([X.ravel(), Y.ravel()], 1), np.outer(wx, wy).ravel()
    def cells(s):
        q = [np.array(t) for a in (s.x, s.y) for t in (a[:-1], a[1:])]; x0, y0 = [v.ravel() for v in np.meshgrid(q[0], q[2], indexing='ij')]; x1, y1 = [v.ravel() for v in np.meshgrid(q[1], q[3], indexing='ij')]; k = lambda *v: np.stack([np.stack(p, 1) for p in v], 1); return np.concatenate([k((x0, y0), (x1, y0), (x1, y1)), k((x0, y0), (x1, y1), (x0, y1))])
class Body:
    def __init__(s, sh, o):
        s.sh, s.o = sh, o; m = .5**o['lev']; var = s.var = o['var']; s.L, s.B = o['L'], o['B']
        size = lambda X: m * np.minimum(np.minimum(o['H0'], o['sc'] + o['g'] * sh.corner(X)), o['sn'] + o['g'] * sh.dist(X)); a = sh.walk(size); th = np.linspace(0, 2 * np.pi, 72 << o['lev'], endpoint=False); e = np.stack([np.cos(th), np.sin(th)], 1); lo, hi = 0 * th, 0 * th + 5
        for _ in range(50): r = (lo + hi) / 2; X = sh.star + r[:, None] * e; q = sh.inside(X) | (s.way(X).c[0] < s.L); lo, hi = np.where(q, r, lo), np.where(q, hi, r)
        b = sh.star + (hi / np.cos(np.pi / len(th)) * 1.002)[:, None] * e; loop = lambda k, z: z + np.stack([np.arange(k), (np.arange(k) + 1) % k], 1); d = triangle.triangulate(dict(vertices=np.r_[a, b], segments=np.r_[loop(len(a), 0), loop(len(b), len(a))], holes=sh.star[None]), 'pq28YY')
        for _ in range(14):
            V, E = d['vertices'], d['triangles']; ar = abs(cross(V[E[:, 1]] - V[E[:, 0]], V[E[:, 2]] - V[E[:, 0]])) / 2; mx = .55 * size(V[E].mean(1))**2
            if (ar <= 1.2 * mx).all(): break
            d = triangle.triangulate(dict(vertices=V, triangles=E, segments=d['segments'], holes=sh.star[None], triangle_max_area=mx[:, None]), 'rpq28YYa')
        V, E = d['vertices'], d['triangles']; f = cross(V[E[:, 1]] - V[E[:, 0]], V[E[:, 2]] - V[E[:, 0]]) < 0; E[f] = E[f][:, ::-1]; tol = 1e-9; atc = lambda X: sh.corner(X) < tol; onl = lambda X: np.min([l.dist(X) for l in sh.lines] + [np.full(len(X), 9.)], 0) < tol; ons = lambda X: sh.dist(X) < tol
        tv, te = {'K': (atc, None), 'Q': (atc, None), 'R': (None, None), 'Z': (None, None), 'S': (lambda X: atc(X) | onl(X), lambda A, B: onl(A) & onl(B) & onl((A + B) / 2)), 'F': (ons, lambda A, B: ons(A) & ons(B))}[var]; no = lambda *v: np.zeros(len(v[0]), bool)
        s.t = Grid(V, E, [0, 0], tv or no, te or no); s.n = s.t.n; W = V[E]; s.small = np.concatenate([np.stack([W[:, k], W[:, (k + 1) % 3], s.t.cen], 1) for k in range(3)]); s.nskin = len(a); s.nt = len(E)
    def shares(s, X):
        x, y = T.xy(X); O = []
        for p in s.sh.lines:
            n = np.array([-p.e[1], p.e[0]]); u, v = x - p.p[0], y - p.p[1]; h = u * n[0] + v * n[1]; z = u * p.e[0] + v * p.e[1]; s1, s2 = z * -1., z * -1. + p.len; r1, r2 = (h * h + s1 * s1).sqrt(), (h * h + s2 * s2).sqrt(); far = s1.c[0] * s2.c[0] > 0
            one = (s2 * r2.inv() - s1 * r1.inv()) * (h * h).inv(); den = r1 * r2 * (s2 * r1 + s1 * r2); den = T(np.where(far, den.c, one.c * 0 + np.eye(10)[0][:, None])); two = (s2 * s2 - s1 * s1) * den.inv(); O.append((T(np.where(far, two.c, one.c)) * .5, False))
        for p in s.sh.arcs:
            u, v = x - p.c[0], y - p.c[1]; f = (u * u + v * v).sqrt() - p.R if s.o['plain'] else (u * u + v * v - p.R**2) * (.5 / p.R)
            if p.full: O.append(((f * f).inv(), True)); continue
            h = p.w / 2; c2 = p.c + p.n * p.R / np.cos(h) if abs(np.cos(h)) > 1e-6 and s.o['trim'] else None; q = None if c2 is None else p.R * abs(np.tan(h))
            t = x * p.n[0] + y * p.n[1] - p.off if c2 is None else ((x - c2[0]) * (x - c2[0]) + (y - c2[1]) * (y - c2[1]) - q * q) * ((.5 if h > np.pi / 2 else -.5) / q); r = (f * f + t * t).sqrt(); up = t.c[0] > 0; safe = np.eye(10)[0][:, None]; q = r * (r - t); q = T(np.where(up, safe, q.c)); O.append((T(np.where(up, ((t * r.inv() + 1.) * (f * f).inv()).c, q.inv().c)) * .5, True))
        return O
    def way(s, X): return sum(q for q, _ in s.shares(X)).pow(-.5)
    def both(s, X):
        """way and P"""
        O = s.shares(X); D = sum(q for q, _ in O).pow(-.5); x, y = T.xy(X); D2 = D * D
        if s.var == 'F': return D, D * 0. + 1.
        if s.var == 'R': return D, D2 * (1 / s.L**2)
        use = np.ones(len(s.sh.cor), bool) if s.var in 'KQZ' else np.array(s.sh.curved, bool); q = D * 0. + 1 / s.L**2
        for c in s.sh.cor[use] if len(s.sh.cor) else []: q = q + ((x - c[0]) * (x - c[0]) + (y - c[1]) * (y - c[1]) + s.o['sig']**2).inv()
        if s.var == 'S': q = sum([z for z, arc in O if not arc], q)
        P = D2 * q; return D, P.sqrt() if s.var == 'Q' else P
    def fade(s, D): return 1 - H5((D - (s.L - s.B)) * (1 / s.B))
    def near(s, X): D = s.way(X).c[0]; z = (D - .5 * s.L) / (.4 * s.L); return np.where(s.sh.inside(X), 1., 1 - H5(T(np.r_[[z], np.zeros((9, len(X)))])).c[0])
    def move(s, X): dx, dy = (X - s.sh.mid).T; i, z = 1 + 0 * dx, 0 * dx; return np.stack([np.stack(v, 1) for v in ([dy, -dx, -(dx * dx + dy * dy) / 2, i], [z, -i, -dx, z], [i, z, -dy, z], [z, z, -i, z], [z] * 4, [z, z, -i, z])])
def cutpairs(A, B):
    """common parts of the triangles A[i] and B[i] (anticlockwise), as triangles"""
    P = np.concatenate([A, np.repeat(A[:, 2:3], 3, 1)], 1); n = np.full(len(A), 3)
    for k in range(3):
        p, e = B[:, k], B[:, (k + 1) % 3] - B[:, k]; P, n, h = clip(P, n, cross(e[:, None], P - p[:, None])); B = B[h]
    return fan(P, n)
def clip(P, n, g):
    """polygons P (n corners each) where g, linear, is not negative"""
    w = P.shape[1]; i = np.arange(w); nx = np.where(i + 1 < n[:, None], i + 1, 0); r = np.arange(len(P))[:, None]; g1, Q = g[r, nx], P[r, nx]; live = i < n[:, None]
    with np.errstate(all='ignore'): X = P + (Q - P) * (g / (g - g1))[..., None]
    ok = np.stack([(g >= 0) & live, (g * g1 < 0) & live], 2).reshape(len(P), -1); V = np.stack([P, X], 2).reshape(len(P), -1, 2); o = np.argsort(~ok, 1, kind='stable'); c = ok.sum(1); m = max(int(c.max(initial=3)), 3); W = V[r, o[:, :m]]; W = np.where((np.arange(m) < c[:, None])[..., None], W, W[np.arange(len(P)), np.maximum(c - 1, 0)][:, None]); h = c > 2; return np.nan_to_num(W[h]), c[h], h
def fan(P, n): F = np.concatenate([np.stack([P[n > k + 1, 0], P[n > k + 1, k], P[n > k + 1, k + 1]], 1) for k in range(1, P.shape[1] - 1)]); return F[abs(cross(F[:, 1] - F[:, 0], F[:, 2] - F[:, 0])) > 1e-19]
def longest(F): return np.stack([np.hypot(*(F[:, (k + 1) % 3] - F[:, k]).T) for k in range(3)], 1)
def halve(F, bad):
    done = []
    for _ in range(60):
        if not len(F): return np.concatenate(done)
        l = longest(F); b = bad(F, l.max(1)); done.append(F[~b]); F, k = F[b], l[b].argmax(1); r = np.arange(len(F)); p, q, z = F[r, k], F[r, (k + 1) % 3], F[r, (k + 2) % 3]; m = (p + q) / 2; F = np.concatenate([np.stack([p, m, z], 1), np.stack([m, q, z], 1)])
    raise SystemExit('halving does not end')
def reach(F, a):
    """0: clear of the arc's disc, 1: crossed, 2: inside"""
    r = np.hypot(*(F - a.c).transpose(2, 0, 1)); e = np.roll(F, -1, 1) - F; t = np.clip(((a.c - F) * e).sum(2) / np.maximum((e * e).sum(2), 1e-300), 0, 1); d = np.hypot(*(F + t[..., None] * e - a.c).transpose(2, 0, 1)).min(1); z = a.deep(F); d = np.where((z <= 1e-13).all(1), 9., d); return np.where(d >= a.R - 1e-13, 0, np.where((r <= a.R + 1e-13).all(1) & (z >= -1e-13).all(1), 2, 1))
def split(F, arcs, cor, ng):
    """points of the triangles F outside the round parts: whole ones by a product rule with its point at the nearest corner, crossed ones along rays from the arc's middle"""
    x, w = np.polynomial.legendre.leggauss(ng); x = (x + 1) / 2; w = w / 2; Xs, Ws = [], []
    for a in arcs:
        k = reach(F, a); keep, C = [F[k == 0]], F[k == 1]
        if len(C) and not a.full:
            for sg in (-1, 1):
                P, n, _ = clip(np.concatenate([C, C[:, 2:3]], 1), np.full(len(C), 3), sg * np.concatenate([a.deep(C), a.deep(C[:, 2:3])], 1)); G = fan(P, n) if len(P) else np.zeros((0, 3, 2))
                if sg < 0: keep.append(G)
            C = G; k = reach(C, a); keep.append(C[k == 0]); C = C[k == 1]
        F = np.concatenate(keep)
        if not len(C): continue
        C = C - a.c; t0 = np.arctan2(C[..., 1].mean(1), C[..., 0].mean(1))[:, None]; wr = lambda v: np.mod(np.arctan2(v[..., 1], v[..., 0]) - t0 + np.pi, 2 * np.pi) - np.pi; th = wr(C); lo, hi = th.min(1), th.max(1); assert (hi - lo < np.pi).all(); e = np.roll(C, -1, 1) - C; A_, B_, C_ = (e * e).sum(2), (C * e).sum(2), (C * C).sum(2) - a.R**2; D = B_ * B_ - A_ * C_; q = np.sqrt(np.maximum(D, 0)); br = [th]
        for sg in (-1, 1): z = (-B_ + sg * q) / A_; br.append(np.where((D > 0) & (z > 0) & (z < 1), wr(C + z[..., None] * e), lo[:, None]))
        br = np.sort(np.concatenate(br, 1), 1); l = np.diff(br, axis=1); i, j = np.nonzero(l > 1e-13); th = br[i, j][:, None] + l[i, j][:, None] * x + t0[i]; wt = l[i, j][:, None] * w; n = np.stack([np.cos(th), np.sin(th)], 2); r1, r2 = np.full(th.shape, np.inf), np.zeros(th.shape)
        for s in range(3): p, d = C[i, s][:, None], e[i, s][:, None]; dn = cross(n, d); dn = np.where(abs(dn) < 1e-300, 1e-300, dn); r = cross(p, d) / dn; u = cross(p, n) / dn; hit = (u >= -1e-9) & (u <= 1 + 1e-9); r1 = np.where(hit, np.minimum(r1, r), r1); r2 = np.where(hit, np.maximum(r2, r), r2)
        r1 = np.maximum(r1, a.R); k = r2 - r1 > 1e-13; l = (r2 - r1)[k][:, None]; r = r1[k][:, None] + l * x; Xs.append((a.c + r[..., None] * n[k][:, None]).reshape(-1, 2)); Ws.append((l * w * r * wt[k][:, None]).ravel())
    if len(cor): r = np.min(np.hypot(F[:, :, None, 0] - cor[:, 0], F[:, :, None, 1] - cor[:, 1]), 2).argmin(1); F = F[np.arange(len(F))[:, None], (r[:, None] + np.arange(3)) % 3]
    a, b = np.meshgrid(x, x, indexing='ij'); g = np.stack([(1 - a).ravel(), (a * (1 - b)).ravel(), (a * b).ravel()], 1); gw = (w[:, None] * w * a).ravel(); J = abs(cross(F[:, 1] - F[:, 0], F[:, 2] - F[:, 0])); Xs.append(np.einsum('qi,tid->tqd', g, F).reshape(-1, 2)); Ws.append(np.outer(J, gw).ravel()); return np.concatenate(Xs), np.concatenate(Ws)
def scene(o):
    """bodies' shapes: the named one over the floor, or over a held disc"""
    g = o['gap'] * .8
    return [Shape(o['name'], o['ang'], [o['x'], g])] if o['by'] == 'wall' else [Shape(o['name'], o['ang'], [o['x'], 2.8 + g]), Shape(o['by'], 0, [o['x'], 2.8 - dict(disc=1.6, box=1.2)[o['by']]])]
class Sys:
    def __init__(s, o):
        s.o = o; sh = scene(o); s.b = [Body(z, o) for z in sh]; s.wall = len(sh) == 1; s.room = Room(o['H'], o['lev']); s.off = np.cumsum([0] + [b.n for b in s.b]); s.n = s.off[-1] + s.room.n; s.N = s.n + 4 * len(s.b); s.K, s.O = [0, 0], [0, 0]; s.npt = 0; s.area = 0.; A = s.b[0]; arcs = [a for z in sh for a in z.arcs]; cor = np.concatenate([z.cor for z in sh]); cs = o['cs'] * min(o['sc'] * .5**o['lev'], o['gap'] * .8)
        two = s.room.cells() if s.wall else s.b[1].small; box = lambda t: (t.min(1), t.max(1)); (l0, h0), (l1, h1) = box(A.small), box(two); I, J = np.nonzero((l0[:, None] <= h1).all(2) & (h0[:, None] >= l1).all(2)); P = cutpairs(A.small[I], two[J]); s.common = len(P); d2 = (lambda X: abs(X[:, 1])) if s.wall else sh[1].dist
        def bad(F, l):
            q = np.concatenate([F.reshape(-1, 2), F.mean(1)]); m = len(F); w = sh[0].dist(q) + d2(q); w = np.minimum(w[:3 * m].reshape(m, 3).min(1), w[3 * m:]); r = np.min([z.corner(F.reshape(-1, 2)).reshape(m, 3).min(1) for z in sh], 0); return (l > o['th'] * w) | (l > np.maximum(r, cs)) | (sum((reach(F, a) > 0).astype(int) for a in arcs) > 1)
        P = halve(P, bad); s.pieces = len(P); near = lambda F, l: l > np.maximum(np.min([z.corner(F.reshape(-1, 2)).reshape(len(F), 3).min(1) for z in sh], 0), cs)
        s.put(*split(P, arcs, cor, o['ng']), 'both')
        if not s.wall: [s.put(*split(halve(b.small, lambda F, l: near(F, l) | (sum((reach(F, a) > 0).astype(int) for a in arcs) > 1)), arcs, cor, o['ng']), k) for k, b in zip('AB', s.b)]
        C = s.room.cells(); m = C.mean(1); far = np.min([b.way(m).c[0] - longest(C).max(1) - b.L for b in s.b], 0) > 0; F = C[~far]
        for _ in range(4): i = np.arange(3); h = (F[:, i] + F[:, (i + 1) % 3]) / 2; F = np.concatenate([np.stack([F[:, 0], h[:, 0], h[:, 2]], 1), np.stack([h[:, 0], F[:, 1], h[:, 1]], 1), np.stack([h[:, 2], h[:, 1], F[:, 2]], 1), h]) if _ < o['cut'] else F
        s.put(*split(C[far], [], [], o['rg']), 'room'); X, w = split(F, [], [], o['rg']); k = ~np.any([z.inside(X) for z in sh], 0); s.put(X[k], w[k], 'room'); s.miss = s.area - (ROOM[0] * ROOM[1] - sum(z.area() for z in sh))
        for i, b in enumerate(s.b):
            X, w = split(halve(b.small, near), b.sh.arcs, b.sh.cor, 6)
            for c in range(0, len(X), 20000): x = X[c:c + 20000]; I, v = b.t.funcs(x); s.acc(s.O, np.where(I[:, :12] >= 0, I[:, :12] + s.off[i], -1), mul(b.both(x)[1].d2(), v[:, :, :12]), w[c:c + 20000])
        X, w = s.room.points(5); I, v = s.room.funcs(X); s.acc(s.O, np.where(I >= 0, I + s.off[-1], -1), v, w)
    def put(s, X, w, kind):
        for c in range(0, len(X), 12000):
            x, v = X[c:c + 12000], w[c:c + 12000]; g = [b.near(x) for b in s.b]; v = v * ((g[0] if kind == 'both' else 1 - g[0]) if s.wall else dict(both=g[0] * g[-1], A=g[0] * (1 - g[-1]), B=g[-1] * (1 - g[0]), room=(1 - g[0]) * (1 - g[-1]))[kind]); k = (v > 0) & np.all([b.sh.dist(x) > 1e-12 for b in s.b], 0)          # a sliver's point on a skin: 0/0, no weight
            if k.any(): s.add(x[k], v[k])
    def add(s, X, w):
        n = len(w); s.npt += n; s.area += w.sum(); y = T.xy(X)[1]; one = y * 0. + 1.; Z = [b.both(X) for b in s.b]; Ds = [z[0] for z in Z]; fs = [b.fade(D) for b, D in zip(s.b, Ds)]; I, V, tot = [], [], 0
        if s.wall: Ds.append(y); fs.append(1 - H5((y - .5) * 2.))
        for i, b in enumerate(s.b):
            W, q, den = fs[i], 0, one
            for c in range(len(Ds)):
                if c != i: u = (Ds[i] + Ds[c]).inv(); t = Ds[i] * u; W = W * (1 - fs[c] * H3(t)); q = u + q; den = den * (t * 2. + 1.)
            tot = W + tot; k, v = b.t.funcs(X); I += [np.where(k[:, :12] >= 0, k[:, :12] + s.off[i], -1), np.tile(s.n + 4 * i + np.arange(4), (n, 1))]; V += [mul((W * Z[i][1] * q * den.inv()).d2(), v[:, :, :12]), mul(W.d2(), b.move(X))]
        k, v = s.room.funcs(X); I.append(np.where(k >= 0, k + s.off[-1], -1)); V.append(mul((one - tot).d2(), v)); s.acc(s.K, np.concatenate(I, 1), np.concatenate(V, 2), w)
    def acc(s, out, I, V, w):
        r, c = np.nonzero(I >= 0); E = lambda q: sp.csr_matrix((q[r, c], (r, I[r, c])), shape=(len(w), s.N)); W = sp.diags(w)
        for m, qs in ((0, (V[3] - V[5], 2 * V[4])), (1, (V[1], V[2]))):
            for q in qs: e = E(q); out[m] = out[m] + e.T @ (W @ e)
    def solve(s, a, eps):
        S = (s.K[0] + a * s.K[1]).tocsc(); K = (S + eps * (s.O[0] + a * s.O[1])).tocsc(); mo = s.n + np.concatenate([4 * b + np.arange(3) for b in range(len(s.b))]); free = np.setdiff1d(np.arange(s.N), mo); d = K.diagonal()[free]; q = 1 / np.sqrt(d); Kf = K[free][:, free].multiply(q[:, None]).multiply(q[None, :]).tocsc(); F = -(K[free][:, mo].toarray() * q[:, None]); lu = sl.splu(Kf, permc_spec='MMD_AT_PLUS_A', options=dict(SymmetricMode=True), diag_pivot_thresh=0.); c = lu.solve(F); c += lu.solve(F - Kf @ c); U = np.zeros((s.N, len(mo))); U[free] = c * q[:, None]; U[mo, range(len(mo))] = 1; s.U = U; x = np.random.default_rng(1).normal(size=len(free))
        for _ in range(60): x /= np.linalg.norm(x); y = lu.solve(x); l = x @ y; x = y
        return np.diag(U.T @ (S @ U)), len(free), abs(l) * sl.eigsh(Kf, 1, return_eigenvectors=False, tol=1e-2)[0], abs(Kf @ c - F).max(), lu.U.diagonal().min()
def run(arg):
    o = dict(BASE)
    for v in arg.split(','): k, z = v.split('='); o[k] = type(BASE[k])(z)
    t = time.time(); s = Sys(o)
    for a in ((0., 2000.) if o['a'] < 0 else (o['a'],)): R, n, cond, res, piv = s.solve(a, o['eps'] * .5**o['lev']); print(json.dumps({'who': 'mix', **{k: o[k] for k in o if o[k] != BASE[k] or k in ('name', 'ang', 'by', 'gap', 'var', 'lev')}, 'a': a, 'R': [float('%.8g' % r) for r in R], 'n': n, 'nT': [b.n for b in s.b], 'cond': float('%.1e' % cond), 'res': float('%.0e' % res), 'miss': float('%.1e' % s.miss), 'common': s.common, 'pieces': s.pieces, 'pts': s.npt, 't': round(time.time() - t)}), flush=True)
if __name__ == '__main__':
    for v in sys.argv[1:]: run(v)
