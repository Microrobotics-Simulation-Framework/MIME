"""tri.py: an outline of straight sides with its own grid of triangles, each split in three, cubic functions with continuous slope (12 a triangle: value and slopes at the corners, slope across each side's middle).
The grid is laid out once in the body's frame, from the outline alone. The sums run over the pieces themselves, cut exactly at the partner disc."""
import numpy as np, triangle, os
from scipy.spatial import cKDTree
from shapes import Star, gauss
HC = float(os.environ.get('HC', .0003)); H0 = float(os.environ.get('H0', .16)); GR = float(os.environ.get('GR', .8)); OUT = .50; RIM = (.10, .34); TAU = float(os.environ.get('TAU', 1e-6))    # corner cell, largest cell, growth from a corner: level 0
EX = np.array([(i, j) for d in range(4) for i in range(d, -1, -1) for j in [d - i]])
def mono(x, y):
    """ten monomials and their slopes: (6, ..., 10)."""
    p = [np.ones_like(x), x, x * x, x**3]; q = [np.ones_like(y), y, y * y, y**3]; f = lambda a, b: np.stack([(np.prod(range(i - a + 1, i + 1)) * p[i - a] if i >= a else 0 * x) * (np.prod(range(j - b + 1, j + 1)) * q[j - b] if j >= b else 0 * x) for i, j in EX], -1)
    return np.stack([f(0, 0), f(1, 0), f(0, 1), f(2, 0), f(1, 1), f(0, 2)])
def lay(P, D, lev, HC=HC, H0=H0, GR=GR, OUT=OUT):
    """triangles between the outline P and the curve D = OUT. D(X): distance."""
    m = .5**lev; size = lambda X: m * np.minimum(H0, HC + GR * np.min(np.hypot(X[:, None, 0] - P[:, 0], X[:, None, 1] - P[:, 1]), 1))
    def walk(p, q):
        t = [0.]; L = np.hypot(*(q - p)); s = lambda t: size((p + min(t, 1) * (q - p))[None])[0] / L
        while t[-1] < 1: h = s(t[-1]); h = min(h, s(t[-1] + h)); t.append(t[-1] + h)
        t = np.array(t[:-1]) / t[-1] if len(t) > 2 else np.array([0.]); return p + t[:, None] * (q - p)
    n = len(P); a = np.concatenate([walk(P[i], P[(i + 1) % n]) for i in range(n)]); th = np.linspace(0, 2 * np.pi, 72 << lev if lev >= 0 else 36, endpoint=False); e = np.stack([np.cos(th), np.sin(th)], 1); lo, hi = 0 * th, 0 * th + 6
    for _ in range(60): r = (lo + hi) / 2; o = D(r[:, None] * e) < OUT; lo = np.where(o, r, lo); hi = np.where(o, hi, r)
    b = hi[:, None] * e; loop = lambda k, o: o + np.stack([np.arange(k), (np.arange(k) + 1) % k], 1)
    d = triangle.triangulate(dict(vertices=np.r_[a, b], segments=np.r_[loop(len(a), 0), loop(len(b), len(a))], holes=np.zeros((1, 2))), 'pq28YY')
    for _ in range(12):
        V, E = d['vertices'], d['triangles']; p, q = V[E[:, 1]] - V[E[:, 0]], V[E[:, 2]] - V[E[:, 0]]; ar = np.abs(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]) / 2; mx = .55 * size(V[E].mean(1))**2
        if (ar <= 1.2 * mx).all(): break
        d = triangle.triangulate(dict(vertices=V, triangles=E, segments=d['segments'], holes=np.zeros((1, 2)), triangle_max_area=mx[:, None]), 'rpq28YYa')
    V, E = d['vertices'], d['triangles']; p, q = V[E[:, 1]] - V[E[:, 0]], V[E[:, 2]] - V[E[:, 0]]; f = p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0] < 0; E[f] = E[f][:, ::-1]; return V, E
CACHE = {}
class Tri(Star):
    def __init__(s, P, c, base, lev, true=False):
        """P, c: outline and middle in place. base: (outline, middle) at the place the grid was laid."""
        s.P = np.array(P); s.c = np.array(c, float); s.true = true; s.lev = lev; s.L = OUT; P0 = base[0] - base[1]; key = (P0.tobytes(), lev)
        if key not in CACHE:
            from taylor import T
            z = Star.__new__(Star); z.P = P0; z.true = False; CACHE[key] = s.table(*lay(P0, lambda X: z.dist(*T.xy(X)).c[0], lev))
            if TAU:                                                      # functions hardly seen through the body's own fade: left out once, for every place
                b = CACHE[key]; o = Tri.__new__(Tri); o.__dict__.update(b); o.c = np.zeros(2); X, w = o.points(None, 5); I, V = o.funcs(X); D = z.dist(*T.xy(X)); from taylor import H5
                f = (1 - H5((D - RIM[0]) * (1 / (RIM[1] - RIM[0])))).d2()[:, :, None]; W = [f[0] * V[3] + 2 * f[1] * V[1] + f[3] * V[0], f[0] * V[4] + f[1] * V[2] + f[2] * V[1] + f[4] * V[0], f[0] * V[5] + 2 * f[2] * V[2] + f[5] * V[0]]; k = np.where(I >= 0, I, b['n']).ravel()
                e = lambda v: np.bincount(k, ((v[0]**2 + 2 * v[1]**2 + v[2]**2) * w[:, None]).ravel(), b['n'] + 1)[:-1]; al = e(V[3:]); ok = e(W) > TAU * al; b['alone'] = al[ok]; new = np.append(np.where(ok, np.cumsum(ok) - 1, -1), -1); b['I'] = new[b['I']]; b['n'] = int(ok.sum())
        s.__dict__.update(CACHE[key]); s.hmin = HC * .5**lev
    @staticmethod
    def table(V, E):
        nt = len(E); W = V[E]; cen = W.mean(1); h = np.sqrt(np.abs(np.linalg.det(W[:, 1:] - W[:, :1]))); Z = (W - cen[:, None]) / h[:, None, None]     # own coordinates
        ed = np.sort(np.stack([E[:, [0, 1]], E[:, [1, 2]], E[:, [2, 0]]], 1), 2); u, inv, cnt = np.unique(ed.reshape(-1, 2), axis=0, return_inverse=True, return_counts=True); inv = inv.reshape(nt, 3); ne = len(u)
        nb = np.full((nt, 3), -1); o = np.argsort(inv.ravel(), kind='stable'); si = inv.ravel()[o]; t = np.nonzero(si[1:] == si[:-1])[0]; a, b = o[t], o[t + 1]; nb[a // 3, a % 3] = b // 3; nb[b // 3, b % 3] = a // 3
        tn = V[u[:, 1]] - V[u[:, 0]]; nr = np.stack([tn[:, 1], -tn[:, 0]], 1) / np.hypot(*tn.T)[:, None]
        # sub-triangle k has corners k, k+1 and the middle. 30 unknowns a triangle, 30 equations
        A = np.zeros((nt, 30, 30)); R = np.zeros((30, 12)); r = 0; ev = lambda X: mono(X[:, 0], X[:, 1])
        for k in range(3):
            for v in (k, (k + 1) % 3):
                M = ev(Z[:, v])
                for d in range(3): A[:, r, 10 * k:10 * k + 10] = M[d]; R[r, 3 * v + d] = 1; r += 1
            M = ev((Z[:, k] + Z[:, (k + 1) % 3]) / 2); n = nr[inv[:, k]]; A[:, r, 10 * k:10 * k + 10] = M[1] * n[:, :1] + M[2] * n[:, 1:]; R[r, 9 + k] = 1; r += 1
        M = ev(0 * Z[:, 0])
        for k in (1, 2):
            for d in range(3): A[:, r, :10] = M[d]; A[:, r, 10 * k:10 * k + 10] = -M[d]; r += 1
        for k in range(3):                                              # side from corner k to the middle, between pieces k and k-1
            M = ev(Z[:, k] / 2); t = Z[:, k]; g = M[1] * t[:, 1:] - M[2] * t[:, :1]; A[:, r, 10 * k:10 * k + 10] = g; j = (k - 1) % 3; A[:, r, 10 * j:10 * j + 10] = -g; r += 1
        C = np.linalg.solve(A, np.broadcast_to(R, (nt, 30, 12))).reshape(nt, 3, 10, 12)               # slopes here per own unit; one scale a row of the matrix is taken by the diagonal
        # numbers: 3 a corner, 1 a side; none on the body's skin (closed inner loop)
        nv = len(V); S = np.ones(3 * nv + ne); rim = np.zeros(nv, bool); one = cnt == 1; z = np.hypot(*V.T)
        import scipy.sparse as sp, scipy.sparse.csgraph as cg
        B = u[one]; lab = cg.connected_components(sp.csr_matrix((np.ones(len(B)), (B[:, 0], B[:, 1])), (nv, nv)), False)[1]; far = lab[np.argmax(z)]; q = np.zeros(nv, bool); q[B.ravel()] = 1; rim = q & (lab != far); outer = np.nonzero(q & (lab == far))[0]
        S[:3 * nv].reshape(nv, 3)[rim] = 0; S[3 * nv:][one & rim[u[:, 0]]] = 0; num = np.where(S > 0, np.cumsum(S) - 1, -1).astype(int)
        I = np.concatenate([(3 * E[:, :, None] + np.arange(3)).reshape(nt, 9), 3 * nv + inv], 1)
        # shared slopes are per true length: turn own units into true ones
        f = np.r_[[1, 0, 0] * 3, 0, 0, 0]; C = C * np.where(f, 1., h[:, None, None, None] * np.ones(12)); return dict(outer=outer, V=V, E=E, cen=cen, h=h, Z=Z, C=C, I=num[I], n=int(S.sum()), nb=nb, tree=cKDTree(cen), nt=nt, vt=cKDTree(V))
    def bary(s, X, t):
        W = s.V[s.E[t]]; a, b, d = W[:, 0], W[:, 1], W[:, 2]; cr = lambda p, q: p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]; J = cr(b - a, d - a); return np.stack([cr(b - X, d - X), cr(d - X, a - X), cr(a - X, b - X)], 1) / J[:, None]
    def find(s, X):
        """triangle of each point (own frame), -1 outside the grid."""
        out = np.full(len(X), -1); left = np.arange(len(X)); _, near = s.tree.query(X, 3)
        for k in range(3):
            t = near[left, k]; o = np.arange(len(left)); done = np.full(len(left), -1)
            for _ in range(60):
                if not len(o): break
                l = s.bary(X[left[o]], t[o]); m = l.argmin(1); ok = l[np.arange(len(o)), m] >= -1e-10; done[o[ok]] = t[o[ok]]; nx = s.nb[t[o], (m + 1) % 3]; go = ~ok & (nx >= 0); t[o[go]] = nx[go]; o = o[go]
            out[left] = done; left = left[done < 0]
            if not len(left): return out
        for c in range(0, len(left), 500):                              # behind the body: look at every triangle
            q = left[c:c + 500]; L = np.stack([s.bary(np.repeat(X[q], s.nt, 0), np.tile(np.arange(s.nt), len(q)))[:, i].reshape(len(q), s.nt) for i in range(3)]).min(0); m = L.argmax(1); out[q] = np.where(L[np.arange(len(q)), m] > -1e-8, m, -1)
        return out
    def funcs(s, X):
        Y = X - s.c; t = s.find(Y); ok = t >= 0; t = np.where(ok, t, 0); s.miss = Y[~ok]; h = s.h[t]; l = s.bary(Y, t); k = (l.argmin(1) + 1) % 3; z = (Y - s.cen[t]) / h[:, None]        # smallest weight at corner m: the piece facing it is m+1
        M = mono(z[:, 0], z[:, 1]); C = s.C[t, k]; V = np.einsum('dna,nab->dnb', M, C) / np.stack([h**0, h, h, h * h, h * h, h * h])[:, :, None]
        I = np.where(ok[:, None], s.I[t], -1); return np.pad(I, ((0, 0), (0, 4)), constant_values=-1), np.pad(V, ((0, 0), (0, 0), (0, 4)))
    def points(s, o, ng, fine=True, room=None):
        """points of all pieces, cut at the partner disc o. Pieces reached by o's own cells are laid in o's polar places, broken at its cells."""
        Q = getattr(s, 'Q', np.eye(2)); W = s.V[s.E] @ Q.T; T = np.concatenate([np.stack([W[:, k], W[:, (k + 1) % 3], s.cen @ Q.T], 1) for k in range(3)]) + s.c; T = T if room is None else clip(T, room)
        return pieces(T, o, ng, fine)
    def onepiece(s, X=None):
        """CONTROL (not split): rows that must vanish for the three pieces of a triangle to be one cubic: third slopes equal, scaled as energy."""
        r = []; c = []; v = []; m = 0
        J = np.concatenate([(s.C[:, 0, 6:] - s.C[:, k, 6:]) for k in (1, 2)], 1) / s.h[:, None, None]        # nt, 8, 12
        t, i, j = np.nonzero((s.I[:, None, :] >= 0) & (np.abs(J) > 0)); return t * 8 + i, s.I[t, j], J[t, i, j], 8 * s.nt
def segd(p, q, c):
    e = q - p; t = np.clip(((c - p) * e).sum(1) / (e * e).sum(1), 0, 1); return np.hypot(*(p + t[:, None] * e - c).T)
def clip(T, L):
    """triangles cut at the walls of the room (0, L[0]) x (0, L[1])."""
    for a, sg, e in ((0, 1, 0.), (1, 1, 0.), (0, -1, L[0]), (1, -1, L[1])):
        d = sg * (T[..., a] - e); keep = (d >= 0).all(1); mix = (d > 0).any(1) & ~keep; o = [T[keep]]
        for q, z in zip(T[mix], d[mix]):
            P = []
            for i in range(3):
                j = (i + 1) % 3
                if z[i] >= 0: P.append(q[i])
                if z[i] * z[j] < 0: P.append(q[i] + z[i] / (z[i] - z[j]) * (q[j] - q[i]))
            o.append(np.array([[P[0], P[i], P[i + 1]] for i in range(1, len(P) - 1)]))
        T = np.concatenate(o)
    return T
def pieces(T, o, ng, fine=True):
    """points of the triangles T less the disc o; those reached by its own cells are laid in its polar places, broken at its cells"""
    x, w = np.polynomial.legendre.leggauss(ng); x = (x + 1) / 2; w = w / 2
    if o is None: from types import SimpleNamespace; o = SimpleNamespace(c=np.array([1e3, 1e3]), R=1e-3, L=0., nth=8, ang=0., knots=lambda: np.zeros(1)); fine = False
    r = np.hypot(*(T - o.c).transpose(2, 0, 1)); inn = (r <= o.R).all(1); T, r = T[~inn], r[~inn]
    d = np.min([segd(T[:, i], T[:, (i + 1) % 3], o.c) for i in range(3)], 0); cut = d < o.R + (o.L if fine else 1e-12); F = T[~cut]
    a, b = np.meshgrid(x, x, indexing='ij'); g = np.stack([(1 - a).ravel(), (a * (1 - b)).ravel(), (a * b).ravel()], 1); gw = (w[:, None] * w * a).ravel(); J = np.abs(np.linalg.det(F[:, 1:] - F[:, :1]))
    P = [np.einsum('qi,tid->tqd', g, F).reshape(-1, 2)]; Q = [np.outer(J, gw).ravel()]; kn = o.R + o.knots(); dth = 2 * np.pi / o.nth
    TC = []                                                         # a piece holding the disc's middle: three, each with a corner there
    for q in T[cut] - o.c:
        e = np.roll(q, -1, 0) - q; c = q[:, 0] * e[:, 1] - q[:, 1] * e[:, 0]; TC += [np.stack([q[i], q[(i + 1) % 3], 0 * q[0]]) for i in range(3)] if (c > 0).all() or (c < 0).all() else [q]
    for q in TC:
        t0 = np.arctan2(*q.mean(0)[::-1]); qq = q[np.hypot(*q.T) > 0]; th = np.mod(np.arctan2(qq[:, 1], qq[:, 0]) - t0 + np.pi, 2 * np.pi) - np.pi; B = [th]
        for i in range(3):
            p, e = q[i], q[(i + 1) % 3] - q[i]; A_, B_, C_ = e @ e, p @ e, p @ p - o.R**2; D = B_ * B_ - A_ * C_
            if D > 0:
                z = (-B_ + np.array([-1, 1]) * np.sqrt(D)) / A_; z = z[(z > 0) & (z < 1)]; y = p + z[:, None] * e; B.append(np.mod(np.arctan2(y[:, 1], y[:, 0]) - t0 + np.pi, 2 * np.pi) - np.pi)
        lo, hi = th.min(), th.max()
        if hi - lo > np.pi: raise ValueError('piece round the middle')
        if fine: k = np.arange(np.ceil((lo + t0 - o.ang) / dth), np.floor((hi + t0 - o.ang) / dth) + 1); B.append(k * dth + o.ang - t0)
        B = np.sort(np.concatenate(B)); B = B[(B >= lo) & (B <= hi)]; l = np.diff(B); m = l > 1e-14; B = B[:-1][m]; l = l[m]
        tt = (B[:, None] + l[:, None] * x).ravel(); wt = (l[:, None] * w).ravel(); n = np.stack([np.cos(tt + t0), np.sin(tt + t0)], 1); r1 = np.full(len(tt), np.inf); r2 = np.zeros(len(tt))
        for i in range(3):
            p, e = q[i], q[(i + 1) % 3] - q[i]; dn = n[:, 0] * e[1] - n[:, 1] * e[0]; dn = np.where(np.abs(dn) < 1e-300, 1e-300, dn); R = (p[0] * e[1] - p[1] * e[0]) / dn; u = (p[0] * n[:, 1] - p[1] * n[:, 0]) / dn; hit = (u >= -1e-9) & (u <= 1 + 1e-9); r1 = np.where(hit, np.minimum(r1, R), r1); r2 = np.where(hit, np.maximum(r2, R), r2)
        r1 = np.maximum(r1, o.R); K = np.concatenate([r1[:, None], np.clip(np.tile(kn if fine else kn[:1], (len(tt), 1)), r1[:, None], np.maximum(r1, r2)[:, None]), np.maximum(r1, r2)[:, None]], 1); L = np.diff(K, axis=1); i, j = np.nonzero(L > 1e-15)
        rr = K[i, j][:, None] + L[i, j][:, None] * x; ww = L[i, j][:, None] * w * wt[i][:, None] * rr; P.append(o.c + (rr[..., None] * n[i][:, None]).reshape(-1, 2)); Q.append(ww.ravel())
    return np.concatenate(P), np.concatenate(Q)
def rest(L, H, rim, keep=None):
    """the room's cells less the convex curve rim (corners counter-clockwise): whole cells (index), and triangles of the cut ones"""
    nx, ny = round(L[0] / H), round(L[1] / H); whole, tri = [], []; q = np.roll(rim, -1, 0); n = np.stack([(q - rim)[:, 1], -(q - rim)[:, 0]], 1); side = lambda P, i: (P - rim[i]) @ n[i]        # > 0 outside
    def half(P, d):
        o = []
        for i in range(len(P)):
            j = (i + 1) % len(P)
            if d[i] >= 0: o.append(P[i])
            if d[i] * d[j] < 0: o.append(P[i] + d[i] / (d[i] - d[j]) * (P[j] - P[i]))
        return np.array(o)
    for a in range(nx):
        for b in range(ny):
            P = H * np.array([[a, b], [a + 1, b], [a + 1, b + 1], [a, b + 1.]]); D = (P[:, None] - rim) * n; D = D.sum(2)
            if (D.min(0) >= 0).any(): whole.append((a, b)); continue                         # one side of the rim has the cell outside
            if (D <= 0).all(): continue
            for i in np.nonzero((D > 0).any(0))[0]:
                d = side(P, i); o = half(P, d)
                if len(o) > 2: tri += [[o[0], o[k], o[k + 1]] for k in range(1, len(o) - 1)]
                P = half(P, -d)
                if len(P) < 3: break
    return np.array(whole).reshape(-1, 2), np.array(tri).reshape(-1, 3, 2)
