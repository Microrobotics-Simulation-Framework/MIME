"""skin.py: discs with a TRUE round skin on straight split triangles: the free table times a weight that is nought with nought slope on the circle. Own program (sums by rays from a disc's middle).
python skin.py key=value: kind=wall|duo gap(of R)= N= a= sn= var=A|C|P H= L= B= eps= th= ng= turn="""
import os, sys, json, time; o = dict(kind='wall', gap=.1, N=32, a=0., sn=.05, var='A', H=.25, L=.5, B=.3, eps=1e-7, th=1., ng=6, turn=0., smax=.2, g=.6, name='', lev=0, rg=12)
for v in sys.argv[1:]: k, z = v.split('='); o[k] = type(o[k])(z)
os.environ['ROOM'] = '-2,2,-1.75,3.75' if o['name'] else '0,8,0,6'; os.environ['TAU'] = '0'; os.environ['HR'] = str(o['H'])
import numpy as np, inspect, textwrap, scipy.sparse as sp, scipy.sparse.linalg as sl
from scipy.special import ellipe, ellipkm1
from scipy.spatial import cKDTree
import tri; from tri import Tri, mono; from rule import Room
from taylor import T, H3, H5, poly
from twotri import cutpairs
src = inspect.getsource(Tri.table); src = src[src.index("def table"):]; a_ = "S[:3 * nv].reshape(nv, 3)[rim] = 0; S[3 * nv:][one & rim[u[:, 0]]] = 0;"; assert a_ in src; ns = dict(tri.__dict__); exec(src.replace(a_, 'pass;'), ns); FREE = ns['table']
R = 1. if o['name'] else .8; PLAIN = o['var'] == 'C'
def Eel(m, m1=None):
    m1 = 1 - m.c[0] if m1 is None else m1; v = m.c[0]; E, K = ellipe(v), ellipkm1(m1); e1 = (E - K) / (2 * v); e2 = -E / (4 * v * m1) - (E - K) / (2 * v * v); e3 = -(e1 / (4 * v * m1) - E * (1 - 2 * v) / (4 * v * v * m1 * m1)) - (-E / (2 * m1) / (2 * v * v) - (E - K) / v**3); return m.f(E, e1, e2, e3)
def mul(p, q): p = [p[i][:, None] if p[i].ndim < q[i].ndim else p[i] for i in range(6)]; return np.stack([p[0] * q[0], p[1] * q[0] + p[0] * q[1], p[2] * q[0] + p[0] * q[2], p[3] * q[0] + 2 * p[1] * q[1] + p[0] * q[3], p[4] * q[0] + p[1] * q[2] + p[2] * q[1] + p[0] * q[4], p[5] * q[0] + 2 * p[2] * q[2] + p[0] * q[5]])
class Disc_:
    def __init__(s, c, N, sn, g, smax, L, turn):
        s.c = np.array(c, float); r = [0., sn]
        while r[-1] < L: r.append(r[-1] + min((r[-1] - r[-2]) * (1 + g), smax))
        r = np.array(r) * L / r[-1]; th = 2 * np.pi * (np.arange(N) + turn) / N; s.r = r; V = np.concatenate([(R + q) * np.stack([np.cos(th), np.sin(th)], 1) for q in r]); V[len(r) * N - N:] *= 1 / np.cos(np.pi / N); E = []
        for i in range(len(r) - 1):
            for j in range(N): p, q, u, w = i * N + j, i * N + (j + 1) % N, i * N + N + j, i * N + N + (j + 1) % N; E += [[p, u, w], [p, w, q]] if (i + j) % 2 else [[p, u, q], [q, u, w]]
        E = np.array(E); s.t = Tri.__new__(Tri); s.t.__dict__.update(FREE(V, E)); s.t.c = s.c; s.n = s.t.n; W = V[E]; s.small = np.concatenate([np.stack([W[:, k], W[:, (k + 1) % 3], s.t.cen], 1) for k in range(3)]) + s.c; s.L, s.B = L, o['B']
    def way(s, X):
        x, y = T.xy(X); p = ((x - s.c[0]) * (x - s.c[0]) + (y - s.c[1]) * (y - s.c[1])).sqrt()
        if PLAIN: return p - R, p - R
        m = p * (4 * R) * ((p + R) * (p + R)).inv(); return (p - R) * ((p + R) * (Eel(m, ((p.c[0] - R) / (p.c[0] + R))**2) * (2 * R)).inv()).sqrt(), p - R
    def fade(s, D, p): return 1 - H5((p - (s.L - s.B)) * (1 / s.B))
    def move(s, X): dx, dy = X[:, 0] - s.c[0], X[:, 1] - s.c[1]; i, z = 1 + 0 * dx, 0 * dx; return np.stack([np.stack(v, 1) for v in ([dy, -dx, -(dx * dx + dy * dy) / 2, i], [z, -i, -dx, z], [i, z, -dy, z], [z, z, -i, z], [z] * 4, [z, z, -i, z])])
class Sharp_:
    def __init__(s, name, gap, lev): from polys import outline; s.t = Tri(*outline(name, gap, 0.), outline(name, 1., 0.), lev); s.c = s.t.c; s.n = s.t.n; s.P = s.t.P; W = s.t.V[s.t.E]; s.small = np.concatenate([np.stack([W[:, k], W[:, (k + 1) % 3], s.t.cen], 1) for k in range(3)]) + s.c
    def way(s, X): D = s.t.dist(*T.xy(X)); D.c = np.nan_to_num(D.c); return D, D
    def fade(s, D, p): return 1 - H5((D - .1) * (1 / .24))
    move = Disc_.move
    def inside(s, X): e = np.roll(s.P, -1, 0) - s.P; return np.all([e[i, 0] * (X[:, 1] - s.P[i, 1]) - e[i, 1] * (X[:, 0] - s.P[i, 0]) > 0 for i in range(len(s.P))], 0)
def split(P, A, B, ng):
    """points of the triangles P outside the circles A and B: whole ones by the product rule, cut ones along rays from the disc they cut"""
    x, w = np.polynomial.legendre.leggauss(ng); x = (x + 1) / 2; w = w / 2; a, b = np.meshgrid(x, x, indexing='ij'); g = np.stack([(1 - a).ravel(), (a * (1 - b)).ravel(), (a * b).ravel()], 1); gw = (w[:, None] * w * a).ravel(); D = [q for q in (A, B) if q is not None]; Xs, Ws = [], []
    st = np.zeros(len(P), int)
    for q in D: r = np.hypot(*(P - q.c).transpose(2, 0, 1)); d = np.min([tri.segd(P[:, i], P[:, (i + 1) % 3], q.c) for i in range(3)], 0); st = np.where((r <= R + 1e-13).all(1), -9, np.where(d < R - 1e-13, st + (1 if q is D[0] else 2), st))
    F = P[st == 0]; J = np.abs(np.linalg.det(F[:, 1:] - F[:, :1])); Xs.append(np.einsum('qi,tid->tqd', g, F).reshape(-1, 2)); Ws.append(np.outer(J, gw).ravel())
    for q, other, k in () if not D else ((D[0], D[1] if len(D) > 1 else None, (st == 1) | (st == 3)), (D[-1], None, st == 2)):
        F = P[k] - q.c
        if not len(F): continue
        t0 = np.arctan2(F[..., 1].mean(1), F[..., 0].mean(1))[:, None]; wr = lambda y, u: np.mod(np.arctan2(y, u) - (t0 if y.ndim == 2 else t0[..., None]) + np.pi, 2 * np.pi) - np.pi; th = wr(F[..., 1], F[..., 0]); lo, hi = th.min(1), th.max(1); assert (hi - lo < np.pi).all(); br = [th]; e = np.roll(F, -1, 1) - F
        for c in [np.zeros(2)] + ([other.c - q.c] if other else []):
            f = F - c; a_, b_, c_ = (e * e).sum(2), (f * e).sum(2), (f * f).sum(2) - R * R; D_ = b_ * b_ - a_ * c_; sq = np.sqrt(np.maximum(D_, 0))
            for sg in (-1, 1): z = (-b_ + sg * sq) / a_; y = F + z[..., None] * e; br.append(np.where((D_ > 0) & (z > 0) & (z < 1), wr(y[..., 1], y[..., 0]), lo[:, None]))
        if other: v = other.c - q.c; h = np.hypot(*v); tv = np.arctan2(v[1], v[0]); [br.append(np.mod(tv + sg * np.arcsin(R / h) - t0 + np.pi, 2 * np.pi) - np.pi) for sg in (-1, 1)]
        br = np.sort(np.clip(np.concatenate(br, 1), lo[:, None], hi[:, None]), 1); l = np.diff(br, axis=1); i, j = np.nonzero(l > 1e-13); th = br[i, j][:, None] + l[i, j][:, None] * x + t0[i]; wt = l[i, j][:, None] * w; n = np.stack([np.cos(th), np.sin(th)], 2); r1, r2 = np.full(th.shape, np.inf), np.zeros(th.shape)
        for s in range(3): p, d = F[i, s][:, None], e[i, s][:, None]; dn = n[..., 0] * d[..., 1] - n[..., 1] * d[..., 0]; dn = np.where(abs(dn) < 1e-300, 1e-300, dn); r = (p[..., 0] * d[..., 1] - p[..., 1] * d[..., 0]) / dn; u = (p[..., 0] * n[..., 1] - p[..., 1] * n[..., 0]) / dn; hit = (u >= -1e-9) & (u <= 1 + 1e-9); r1 = np.where(hit, np.minimum(r1, r), r1); r2 = np.where(hit, np.maximum(r2, r), r2)
        r1 = np.maximum(r1, R); iv = [(r1, r2)]
        if other: b = n @ v; dd = b * b - v @ v + R * R; hit = (dd > 0) & (b > 0); sq = np.sqrt(np.maximum(dd, 0)); iv = [(r1, np.where(hit, np.minimum(r2, b - sq), r2)), (np.where(hit, np.maximum(r1, b + sq), 1.), np.where(hit, r2, 0.))]
        for u, v_ in iv: k = v_ - u > 1e-13; l = (v_ - u)[k][:, None]; r = u[k][:, None] + l * x; Xs.append((q.c + r[..., None] * n[k][:, None]).reshape(-1, 2)); Ws.append((l * w * r * wt[k][:, None]).ravel())
    return np.concatenate(Xs), np.concatenate(Ws)
def halve(F, w, th):
    done = []
    for _ in range(40):
        if not len(F): break
        g = np.min([w(F[:, k]) for k in range(3)] + [w(F.mean(1))], 0); l = np.stack([np.hypot(*(F[:, (k + 1) % 3] - F[:, k]).T) for k in range(3)], 1); bad = l.max(1) > th * g; done.append(F[~bad]); F, k = F[bad], l[bad].argmax(1); r = np.arange(len(F)); p, q, z = F[r, k], F[r, (k + 1) % 3], F[r, (k + 2) % 3]; m = (p + q) / 2; F = np.concatenate([np.stack([p, m, z], 1), np.stack([m, q, z], 1)])
    return np.concatenate(done)
class Sys_:
    def __init__(s):
        N, wall = o['N'], o['kind'] == 'wall'; sh = bool(o['name']); g = o['gap'] * R; c = [0., 0.] if sh else [3.9, R + g] if wall else [3.05, 3.05]; mk = lambda c, t: Disc_(c, N, o['sn'], o['g'], o['smax'], o['L'], t); s.D = [mk(c, o['turn'])] + ([] if wall else [Sharp_(o['name'], o['gap'], o['lev'])] if sh else [mk([3.05 + 2 * R + g, 3.05], .3)]); s.wall = wall; s.room = Room(0); s.off = np.cumsum([0] + [d.n for d in s.D]); s.n = s.off[-1] + s.room.n; s.N = s.n + 4 * len(s.D); s.K = [0, 0]; s.O = [0, 0]; s.npt = 0
        A = s.D[0]; sm = A.small; way = lambda d, X: abs(d.way(X)[0].c[0]); box = lambda t: (t.min(1), t.max(1))
        if wall: q = [np.array(t) for a in (s.room.x, s.room.y) for t in (a[:-1], a[1:])]; x0, y0 = [v.ravel() for v in np.meshgrid(q[0], q[2], indexing='ij')]; x1, y1 = [v.ravel() for v in np.meshgrid(q[1], q[3], indexing='ij')]; k = lambda *v: np.stack([np.stack(p, 1) for p in v], 1); two = np.concatenate([k((x0, y0), (x1, y0), (x1, y1)), k((x0, y0), (x1, y1), (x0, y1))]); w = lambda X: way(A, X) + abs(X[:, 1])
        else: two = s.D[1].small; w = lambda X: way(A, X) + way(s.D[1], X)
        (l0, h0), (l1, h1) = box(sm), box(two); I, J = np.nonzero((l0[:, None] <= h1).all(2) & (h0[:, None] >= l1).all(2)); P = cutpairs(sm[I], two[J]); s.common = len(P); P = halve(P, w, o['th']); s.pieces = len(P); B = None if wall or sh else s.D[1]
        s.put(*split(P, A, B, o['ng']), 'both')
        if not wall: s.put(*split(sm, A, B, o['ng']), 'A'); s.put(*split(two, *((A, None) if sh else (B, A)), o['ng']), 'B')
        s.put(*s.room.points(o['rg']), 'room'); s.weak()
    def near(s, d, X):
        if isinstance(d, Sharp_): return 1 - H5((d.way(X)[0] - .34) * (1 / .12)).c[0]
        q = np.hypot(*(X - d.c).T) - R; return 1 - H5(T(np.r_[[(q - .55 * d.L) / (.4 * d.L)], np.zeros((9, len(X)))])).c[0]
    def put(s, X, w, kind):
        rd = [d for d in s.D if isinstance(d, Disc_)]; out = np.all([np.hypot(*(X - d.c).T) > R for d in rd], 0) & ((X[:, 1] > 0) | (not s.wall)) if kind == 'room' else np.ones(len(X), bool)
        for d in s.D:
            if isinstance(d, Sharp_): out &= ~d.inside(X)
        if kind in 'AB' or kind == 'both': out &= np.all([np.hypot(*(X - d.c).T) > R - 1e-9 for d in rd], 0)
        X, w = X[out], w[out]
        for c in range(0, len(X), 15000):
            x, v = X[c:c + 15000], w[c:c + 15000]; g = [s.near(d, x) for d in s.D]
            if s.wall: v = v * (g[0] * 0 + 1 if kind == 'both' else 1 - g[0]) if False else v * (g[0] if kind == 'both' else 1 - g[0])
            else: v = v * dict(both=g[0] * g[1], A=g[0] * (1 - g[1]), B=g[1] * (1 - g[0]), room=(1 - g[0]) * (1 - g[1]))[kind]
            k = (v > 0) & np.all([np.hypot(*(x - d.c).T) - R > 1e-12 for d in s.D if isinstance(d, Disc_)], 0)
            if k.any(): s.add(x[k], v[k])
    def add(s, X, w):
        s.npt += len(w); n = len(w); y = T.xy(X)[1]; one = y * 0. + 1.; Ds, fs = [], []
        for d in s.D: a, p = d.way(X); Ds.append(a); fs.append(d.fade(a, p))
        if s.wall: Ds.append(y); fs.append(1 - H5((y - .5) * 2.))
        m = len(s.D); I, V, tot = [], [], 0; Tt = lambda b, c: Ds[b] * (Ds[b] + Ds[c]).inv(); fac = lambda b, c: 1 - fs[c] * H3(Tt(b, c)); lin_ = lambda t: 1 - (1 - t) * (1 - t)
        ws, gs = [], []
        for b in range(m):
            W = fs[b]; G = fs[b]
            for c in range(len(Ds)):
                if c != b: W = W * fac(b, c); G = G * (1 - fs[c] * lin_(Tt(b, c))) if o['var'] == 'C' else G * fac(b, c)
            if o['var'] == 'C': G = G * sum((Ds[b] + Ds[c]).inv() for c in range(len(Ds)) if c != b)
            ws.append(W); gs.append(G); tot = W + tot
        for b, d in enumerate(s.D):
            E = mul(ws[b].d2(), d.move(X)); i, v = d.t.funcs(X); D = Ds[b]; q = D * 0. + 1. if isinstance(d, Sharp_) else D if o['var'] == 'P' else D * D; v = mul((gs[b] * q).d2(), v[:, :, :12]); i = i[:, :12]
            if o['var'] in 'AP':
                for c in range(len(Ds)):
                    if c == b: continue
                    S = Ds[b] + Ds[c]; t = Ds[b] * S.inv(); co = t * t * (1 - t) * (1 - t) * S * fs[b] * fs[c] * -1.; h = [Ds[b].dx() - Ds[c].dx(), Ds[b].dy() - Ds[c].dy()]; x_, y_ = T.xy(X); dx, dy = x_ - d.c[0], y_ - d.c[1]; gr = [(0. * x_, one * -1., dx * -1.), (one, 0. * x_, dy * -1.)]
                    for k in range(3): E[:, :, k] += (co * (h[0] * gr[0][k] + h[1] * gr[1][k])).d2()
            I += [np.where(i >= 0, i + s.off[b], -1), np.tile(s.n + 4 * b + np.arange(4), (n, 1))]; V += [v, E]
        i, v = s.room.funcs(X); W0 = one - tot
        I.append(np.where(i >= 0, i + s.off[-1], -1)); V.append(mul(W0.d2(), np.stack(list(v)))); s.acc(s.K, np.concatenate(I, 1), np.concatenate(V, 2), w)
    def acc(s, out, I, V, w):
        r, c = np.nonzero(I >= 0); E = lambda q: sp.csr_matrix((q[r, c], (r, I[r, c])), shape=(len(w), s.N)); W = sp.diags(w)
        for m, qs in ((0, (V[3] - V[5], 2 * V[4])), (1, (V[1], V[2]))):
            for q in qs: e = E(q); out[m] = out[m] + e.T @ (W @ e)
    def weak(s):
        for b, d in enumerate(s.D):
            X, w = split(d.small, d if isinstance(d, Disc_) else None, None, 6); D2 = isinstance(d, Disc_); k = np.hypot(*(X - d.c).T) - R > 1e-12 if D2 else w > 0; X, w = X[k], w[k]
            for c in range(0, len(X), 20000): x = X[c:c + 20000]; D = d.way(x)[0]; i, v = d.t.funcs(x); s.acc(s.O, np.where(i[:, :12] >= 0, i[:, :12] + s.off[b], -1), mul((D * D if D2 else D * 0. + 1.).d2(), v[:, :, :12]), w[c:c + 20000])
        X, w = s.room.points(5); i, v = s.room.funcs(X); s.acc(s.O, np.where(i >= 0, i + s.off[-1], -1), np.stack(list(v)), w)
    def solve(s, a, eps):
        K = (s.K[0] + a * s.K[1]).tocsc(); S = K; K = (K + eps * (s.O[0] + a * s.O[1])).tocsc(); mo = s.n + np.concatenate([4 * b + np.arange(3) for b in range(len(s.D))]); free = np.setdiff1d(np.arange(s.N), mo); q = 1 / np.sqrt(K.diagonal()[free]); Kf = K[free][:, free].multiply(q[:, None]).multiply(q[None, :]).tocsc(); F = -(K[free][:, mo].toarray() * q[:, None]); lu = sl.splu(Kf, permc_spec='MMD_AT_PLUS_A', options=dict(SymmetricMode=True), diag_pivot_thresh=0.); c = lu.solve(F); c += lu.solve(F - Kf @ c); U = np.zeros((s.N, len(mo))); U[free] = c * q[:, None]; U[mo, range(len(mo))] = 1
        x = np.random.default_rng(1).normal(size=len(free))
        for _ in range(60): x /= np.linalg.norm(x); y = lu.solve(x); l = x @ y; x = y
        return np.diag(U.T @ (S @ U)), len(free), abs(l) * sl.eigsh(Kf, 1, return_eigenvectors=False, tol=1e-2)[0], abs(Kf @ c - F).max()
if __name__ == '__main__':
    t = time.time(); s = Sys_()
    for a in ((0., 2000.) if o['a'] < 0 else (o['a'],)): r, n, cond, res = s.solve(a, o['eps']); print(json.dumps({**{k: o[k] for k in ('kind', 'gap', 'N', 'sn', 'var', 'H', 'th', 'ng', 'turn', 'eps', 'L', 'name', 'lev', 'rg')}, 'a': a, 'R': np.round(r, 5).tolist(), 'n': n, 'cond': float('%.1e' % cond), 'res': float('%.1e' % res), 'common': s.common, 'pieces': s.pieces, 'pts': s.npt, 't': round(time.time() - t)}), flush=True)
