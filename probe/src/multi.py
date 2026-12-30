"""Many bodies in a room, plane flow, stream function: every body carries its own grid, the room keeps its own.
psi = sum_i wi (motion i + constant i + functions i) + (1 - sum wi) room,  wi = fi prod_j (1 - fj h(Di / (Di + Dj))), j over bodies and walls.
From an earlier program of the round (R9ADD's two.py): the spline class, the grading, the two stages of the step."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, numba as nb
from scipy.interpolate import BSpline, PPoly
try: import pypardiso
except ImportError: pypardiso = None
GX = {n: np.polynomial.legendre.leggauss(n) for n in range(1, 21)}; Re = np.real
class Spl:
    """cubic splines on breaks (clamped, double knots on request) or periodic uniform"""
    def __init__(s, brk, periodic=False, double=()):
        s.b = np.asarray(brk, float); m = len(s.b) - 1; s.per = m if periodic else 0
        if periodic: h = s.b[1] - s.b[0]; t = s.b[0] + h * np.arange(-3, m + 4)
        else: t = np.sort(np.r_[[s.b[0]] * 3, s.b, [s.b[-1]] * 3, double])
        n = len(t) - 4; s.n = m if periodic else n; s.C = np.zeros((m, 4, 4)); sp_ = np.searchsorted(t, (s.b[1:] + s.b[:-1]) / 2) - 1; s.f = sp_ - 3; s.lo, s.hi = t[:n], t[4:n + 4]
        for i in range(n):
            c = np.zeros(n); c[i] = 1; pp = PPoly.from_spline(BSpline(t, c, 3))
            for k in range(m):
                if 0 <= i - s.f[k] < 4: s.C[k, i - s.f[k]] = pp.c[:, sp_[k]][::-1]
    def __call__(s, x):
        k = np.clip(np.searchsorted(s.b, Re(x), 'right') - 1, 0, len(s.b) - 2); d = (x - s.b[k])[:, None]; i = s.f[k][:, None] + np.arange(4)
        if s.per: i = i % s.per
        c0, c1, c2, c3 = np.moveaxis(s.C[k], 2, 0); return i, ((c3 * d + c2) * d + c1) * d + c0, (3 * c3 * d + 2 * c2) * d + c1, 6 * c3 * d + 2 * c2
    def ints(s, w=lambda x: 1 + 0 * x):        # integral of w f^2 and w f'^2, every function
        g, q = GX[6]; h = np.diff(s.b); x = (s.b[:-1, None] + h[:, None] * (g + 1) / 2).ravel(); q = (h[:, None] * q / 2).ravel() * w(x); i, a, b, _ = s(x)
        return [np.bincount(i.ravel(), (v * v * q[:, None]).ravel(), s.n) for v in (a, b)]
def grade(D, h0, g, H, lev):                    # breaks from 0 to D: first cell h0, growth g, at most H
    s = np.linspace(0, D, 4001); h = lev * ((h0 + g * s)**-4. + (H / lev)**-4.)**-.25; x = np.r_[0, np.cumsum(.5 * (1 / h[1:] + 1 / h[:-1]) * np.diff(s))]; n = int(np.ceil(x[-1] - 1e-9)); return np.interp(np.linspace(0, x[-1], n + 1), x, s)
# ---- jets: value, x, y, xx, xy, yy
def mul(a, b): return [a[0] * b[0], a[1] * b[0] + a[0] * b[1], a[2] * b[0] + a[0] * b[2], a[3] * b[0] + 2 * a[1] * b[1] + a[0] * b[3], a[4] * b[0] + a[1] * b[2] + a[2] * b[1] + a[0] * b[4], a[5] * b[0] + 2 * a[2] * b[2] + a[0] * b[5]]
def comp(a, f, f1, f2): return [f, f1 * a[1], f1 * a[2], f2 * a[1]**2 + f1 * a[3], f2 * a[1] * a[2] + f1 * a[4], f2 * a[2]**2 + f1 * a[5]]
def one_minus(a): return [1 - a[0]] + [-v for v in a[1:]]
def fade(z):                                    # 1 -> 0, two continuous slopes
    z = np.where(Re(z) < 0, 0, np.where(Re(z) > 1, 1, z)); return 1 - z**3 * (10 - 15 * z + 6 * z * z), -30 * z * z * (1 - z)**2, -60 * z * (1 - z) * (1 - 2 * z)
HDEG = 3
def film(z):                                    # across a film, 0 -> 1: the cubic is the flow of a thin film
    if HDEG == 5: a, b, c = fade(z); return 1 - a, -b, -c
    return z * z * (3 - 2 * z), 6 * z * (1 - z), 6 - 12 * z
def rot(a): return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
class Wall:                                     # the line n.x = e, fluid where n.x > e
    def __init__(s, n, e, L): s.n, s.e, s.L, s.B = np.array(n, float), e, L, L
    def dist(s, c, x, y): o = 1 + 0 * x; z = 0 * x; return [s.n[0] * x + s.n[1] * y - s.e, s.n[0] * o, s.n[1] * o, z, z, z]
class Disc:
    def __init__(s, R, L, B, H, h0=.015, g=.4, lev=1., rat=1.):
        s.R, s.L, s.B, s.H = R, L, B, H; s.area, s.gy2 = np.pi * R * R, R * R / 2
        s.sb = grade(L, h0, g, H * rat, lev); s.P = Spl(s.sb); s.nt = max(8, round(2 * np.pi * (R + L) / (H * rat))); s.T = Spl(np.linspace(0, 2 * np.pi, s.nt + 1), True)
        s.n = s.P.n * s.nt; s.on = np.repeat(np.arange(s.P.n) >= 2, s.nt); a, a1 = s.P.ints(lambda r: R + r); q, _ = s.P.ints(lambda r: 1 / (R + r)); b, b1 = s.T.ints(); s.alone = (np.outer(a1, b) + np.outer(q, b1)).ravel()
    def dist(s, c, x, y): dx, dy = x - c[0], y - c[1]; r = np.sqrt(dx * dx + dy * dy); C, S = dx / r, dy / r; return [r - s.R, C, S, S * S / r, -S * C / r, C * C / r]
    def own(s, c, x, y):
        dx, dy = x - c[0], y - c[1]; r = np.sqrt(dx * dx + dy * dy); C, S = dx / r, dy / r; t0 = np.arctan2(Re(dy), Re(dx)); t = t0 - Re(c[2])
        if np.iscomplexobj(r): t = t + 1j * ((Re(dx) * np.imag(dy) - Re(dy) * np.imag(dx)) / Re(r)**2 - np.imag(c[2]))
        t = t - 2 * np.pi * np.floor(Re(t) / (2 * np.pi)); ip, p0, p1, p2 = s.P(r - s.R); it, q0, q1, q2 = s.T(t); f = lambda a, b: (a[:, :, None] * b[:, None, :]).reshape(len(r), 16)
        fr, ft, frr, frt, ftt = f(p1, q0), f(p0, q1), f(p2, q0), f(p1, q1), f(p0, q2); rr, C, S = r[:, None], C[:, None], S[:, None]; q = fr / rr + ftt / rr**2; m = frt / rr - ft / rr**2
        return (ip[:, :, None] * s.nt + it[:, None, :]).reshape(len(r), 16), [f(p0, q0), C * fr - S * ft / rr, S * fr + C * ft / rr, C * C * frr - 2 * S * C * m + S * S * q, S * C * (frr - q) + (C * C - S * S) * m, S * S * frr + 2 * S * C * m + C * C * q]
    def feats(s, c): return [('disc', c[:2], s.R)]
    def rays(s, c, focus, gt):                  # places on the outline, normals, arc and angle weights; focus: (direction, half width) to crowd towards
        b = s.T.b[:-1] + c[2]
        for d, w in focus:
            a = np.arctan2(Re(d[1]), Re(d[0])) + (1j * (Re(d[0]) * np.imag(d[1]) - Re(d[1]) * np.imag(d[0])) / (Re(d[0])**2 + Re(d[1])**2) if np.iscomplexobj(d) else 0); z = min(w / s.R, .5); q = z * (np.pi * .95 / z)**(np.arange(KF) / (KF - 1.)); b = np.concatenate([b, [a], a + q, a - q])
        b = b - 2 * np.pi * np.floor(Re(b) / (2 * np.pi)); b = b[np.argsort(Re(b))]; d = np.r_[b[1:], b[:1] + 2 * np.pi] - b; g, w = GX[gt]; t = (b[:, None] + d[:, None] * (g + 1) / 2).ravel(); w = (d[:, None] * w / 2).ravel()
        n = np.stack([np.cos(t), np.sin(t)], 1); return c[:2] + s.R * n, n, w * s.R, w
KF = 11
def meet(p, n, F):
    """way along the normals until a feature of the partner is as near as the own outline"""
    kind, a, b = F; out = np.full(len(p), np.inf, np.result_type(p, np.asarray(a)))
    with np.errstate(all='ignore'):
        if kind == 'disc': q = p - a; den = b - (q * n).sum(1); k = Re(den) > 1e-14; out[k] = ((q * q).sum(1) - b * b)[k] / (2 * den[k])
        else:                                   # straight side from a to b, fluid on its right
            t = b - a; l = np.sqrt((t * t).sum()); t = t / l; m = np.array([t[1], -t[0]]); den = 1 - n @ m; s = ((p - a) @ m) / den; k = (Re(den) > 1e-14) & (Re(s) > 0); u = ((p + np.where(k, s, 0)[:, None] * n - a) @ t); k &= (Re(u) >= 0) & (Re(u) <= Re(l)); out[k] = s[k]
    return out
@nb.njit(cache=True, fastmath=True)
def gather(A, idx, ptr, F, G, w):               # A += F' w G, points in runs with the same functions
    nd, _, m = F.shape; loc = np.empty((m, m)); act = np.empty(m, np.int64); f = np.empty((nd, m)); g = np.empty((nd, m))
    for r in range(len(ptr) - 1):
        a, b = ptr[r], ptr[r + 1]; k = 0
        for i in range(m):
            if idx[a, i] >= 0: act[k] = i; k += 1
        loc[:k, :k] = 0
        for p in range(a, b):
            for d in range(nd):
                for i in range(k): f[d, i] = F[d, p, act[i]] * w[p]; g[d, i] = G[d, p, act[i]]
            for d in range(nd):
                for i in range(k):
                    v = f[d, i]
                    for j in range(k): loc[i, j] += v * g[d, j]
        for i in range(k):
            for j in range(k): A[idx[a, act[i]], idx[a, act[j]]] += loc[i, j]
class Many:
    def __init__(s, L, H, bodies, rho=0., nu=1., rb=0., tau=1e-6, gt=6, gs=6, gr=8, Lw=None, chi0=.25, lift4=True):
        s.L, s.H, s.B, s.rho, s.nu, s.rb, s.tau, s.gt, s.gs, s.gr, s.chi0 = L, H, bodies, rho, nu, rb, tau, gt, gs, gr, chi0
        s.X = Spl(np.linspace(0, L[0], round(L[0] / H) + 1)); s.Y = Spl(np.linspace(0, L[1], round(L[1] / H) + 1)); s.o = np.cumsum([0] + [4 + b.n for b in bodies]); s.r0 = s.o[-1]; s.N = s.r0 + s.X.n * s.Y.n; s.nbod = len(bodies); s.Lm = max(b.L for b in bodies); Lw = Lw or s.Lm
        s.W = [Wall((1, 0), 0, Lw), Wall((-1, 0), -L[0], Lw), Wall((0, 1), 0, Lw), Wall((0, -1), -L[1], Lw)]; i, j = np.meshgrid(np.arange(s.X.n), np.arange(s.Y.n), indexing='ij')
        a, a1 = s.X.ints(); b, b1 = s.Y.ints(); s.alone = np.r_[np.concatenate([np.r_[np.full(4, 1e-300), q.alone] for q in bodies]), (np.outer(a1, b) + np.outer(a, b1)).ravel()]
        wall = ((i < 2) | (j < 2) | (i > s.X.n - 3) | (j > s.Y.n - 3)).ravel(); s.may = np.r_[np.concatenate([np.r_[np.ones(4, bool), q.on] for q in bodies]), ~wall]; s.told = np.concatenate([o + np.arange(3) for o in s.o[:-1]])
    def share(s, D, b): return fade((D - s.chi0 * b.L) / ((1 - s.chi0) * b.L))[0]
    def points(s, C):
        """on every body's normals up to where a partner is as near, or a wall, or the layers end; the rest on whole room cells; a smooth share splits the two"""
        C = np.asarray(C); xs, ws, own = [], [], []; g, gw = GX[s.gs]
        for i, b in enumerate(s.B):
            fo = []
            for j, q in enumerate(s.B):
                if j != i:
                    d = C[j, :2] - C[i, :2]; gap = Re(np.sqrt((d * d).sum())) - b.R - q.R
                    if gap < b.L + q.L: fo.append((d, .5 * np.sqrt(2 * max(gap, 1e-9) * b.R * q.R / (b.R + q.R))))
            for w in s.W:
                gap = Re(w.n @ C[i, :2]) - w.e - b.R
                if gap < s.Lm: fo.append((-w.n + 0 * C[i, :2], .5 * np.sqrt(2 * max(gap, 1e-9) * b.R)))
            p, n, wa, wb = b.rays(C[i], fo, s.gt); e = np.full(len(p), s.Lm, p.dtype)
            for j, q in enumerate(s.B):
                if j != i:
                    for F in q.feats(C[j]): z = meet(p, n, F); e = np.where(Re(z) < Re(e), z, e)
            for w in s.W:
                den = -(n @ w.n); h = p @ w.n - w.e; k = Re(den) > 1e-12; z = np.where(k, h / np.where(k, den, 1), np.inf); e = np.where(Re(z) < Re(e), z, e)
            br = np.r_[b.sb, s.Lm] if b.L < s.Lm - 1e-9 else b.sb; lo = np.minimum(br[:-1][None], Re(e)[:, None]); ha = br[1:][None]; hi = np.where(ha < Re(e)[:, None], ha, e[:, None]); k = Re(hi) - lo > 1e-14; r_, c_ = np.nonzero(k); a, d = lo[k], hi[k] - lo[k]
            z = a[:, None] + d[:, None] * (g + 1) / 2; X = p[r_][:, None] + z[..., None] * n[r_][:, None]; xs.append(X.reshape(-1, 2)); ws.append((d[:, None] * gw / 2 * (wa[r_][:, None] + wb[r_][:, None] * z)).ravel())
        x = np.concatenate(xs); w = np.concatenate(ws); q = 1.
        for b, c in zip(s.B, C): q = q * (1 - s.share(b.dist(c, x[:, 0], x[:, 1])[0], b))
        w = w * (1 - q); H = s.H; I, J = np.meshgrid(np.arange(len(s.X.b) - 1), np.arange(len(s.Y.b) - 1), indexing='ij'); I, J = I.ravel(), J.ravel(); mid = H * np.c_[I + .5, J + .5]; near = np.zeros(len(I), bool)
        for b, c in zip(s.B, C): near |= Re(b.dist(Re(c), mid[:, 0], mid[:, 1])[0]) < b.L + .72 * H
        out = [x]; ow = [w]
        for k, m in ((near, s.gr), (~near, 4)):
            g, gw = GX[m]; u, v = [t.ravel() for t in np.meshgrid((g + 1) / 2, (g + 1) / 2)]; W = np.outer(gw, gw).ravel() * H * H / 4; X = np.stack([(H * (I[k][:, None] + u)).ravel(), (H * (J[k][:, None] + v)).ravel()], 1); W = np.tile(W, k.sum())
            if m == s.gr and k.any():
                ok = np.ones(len(X), bool); q = np.ones(len(X), C.dtype)
                for b, c in zip(s.B, C): D = b.dist(c, X[:, 0], X[:, 1])[0]; ok &= Re(D) > s.chi0 * b.L; q = q * (1 - s.share(D, b))
                X, W = X[ok], (W * q)[ok]
            out.append(X); ow.append(W)
        s.npt = (len(w), len(ow[1]), len(ow[2])); return np.concatenate(out), np.concatenate(ow)
    def rows(s, C, x, w):
        """blocks of points under the same bodies: index array (-1: none), d/dx, d/dy, xx, xy, yy of every function there, sums' weights, runs"""
        C = np.asarray(C); X, Y = x[:, 0], x[:, 1]; DB = [b.dist(c, X, Y) for b, c in zip(s.B, C)]; code = sum((Re(D[0]) < b.L).astype(int) << i for i, (D, b) in enumerate(zip(DB, s.B))); res = []
        for cd in np.unique(code):
            k = np.flatnonzero(code == cd); A = [i for i in range(s.nbod) if cd >> i & 1]; px, py = X[k], Y[k]; n = len(k); T = [[v[k] for v in DB[i]] for i in A]; Wd = []
            wd = [w_.dist(None, px, py) for w_ in s.W]; P = T + [D for D in wd if (Re(D[0]) < s.W[0].L).any()]; Ls = [(s.B[i].L, s.B[i].B) for i in A] + [(s.W[0].L, s.W[0].B)] * (len(P) - len(T)); f = [comp(D, *(lambda a, b, c: (a, b / B, c / B**2))(*fade((D[0] - (L - B)) / B))) for D, (L, B) in zip(P, Ls)]
            for i in range(len(A)):
                W = f[i]
                for j in range(len(P)):
                    if j != i: S = [a + b for a, b in zip(P[i], P[j])]; t = mul(P[i], comp(S, 1 / S[0], -1 / S[0]**2, 2 / S[0]**3)); W = mul(W, one_minus(mul(f[j], comp(t, *film(t[0])))))
                Wd.append(W)
            m = 20 * len(A) + 16; idx = np.full((n, m), -1); F = np.zeros((5, n, m), np.result_type(X, C)); room = [1 + 0 * px] + [0 * px] * 5; keys = []
            for q, i in enumerate(A):
                b, c, W = s.B[i], C[i], [v[:, None] for v in Wd[q]]; room = [a - v for a, v in zip(room, Wd[q])]; ii, a = b.own(c, px, py); dx, dy = (px - c[0])[:, None], (py - c[1])[:, None]; o, z = 1 + 0 * dx, 0 * dx; cat = lambda *v: np.concatenate(v, 1)
                a = [cat(dy, -dx, -(dx * dx + dy * dy) / 2, o, a[0]), cat(z, -o, -dx, z, a[1]), cat(o, z, -dy, z, a[2]), cat(z, z, -o, z, a[3]), cat(z, z, z, z, a[4]), cat(z, z, -o, z, a[5])]; F[:, :, 20 * q:20 * q + 20] = mul(W, a)[1:]; idx[:, 20 * q:20 * q + 20] = np.c_[np.tile(s.o[i] + np.arange(4), (n, 1)), s.o[i] + 4 + ii]; keys.append(ii[:, 0] * 1000000 + ii[:, -1])
            on = Re(room[0]) > 0
            if on.any(): i, a, a1, a2 = s.X(px); j, b, b1, b2 = s.Y(py); g = lambda p, q: (p[:, :, None] * q[:, None, :]).reshape(n, 16); F[:, :, -16:] = mul([v[:, None] for v in room], [g(a, b), g(a1, b), g(a, b1), g(a2, b), g(a1, b1), g(a, b2)])[1:]; idx[:, -16:] = np.where(on[:, None], s.r0 + (i[:, :, None] * s.Y.n + j[:, None, :]).reshape(n, 16), -1); keys.append(np.where(on, idx[:, -16], -1))
            K = np.stack(keys); o = np.lexsort(K); K = K[:, o]; ptr = np.r_[0, 1 + np.flatnonzero((K[:, 1:] != K[:, :-1]).any(0)), n]; res.append((idx[o], F[:, o], w[k][o], ptr, k[o], len(A)))
        s.per_point = max(20 * r[5] + 16 for r in res); return res
    def mass(s, R, visc=True):
        """mass and viscous matrices from rows; the real part and, with a complex pose, the first-order part"""
        M, K = np.zeros((s.N, s.N)), np.zeros((s.N, s.N)); cx = np.iscomplexobj(R[0][1]); dM, dK = (np.zeros_like(M), np.zeros_like(M)) if cx else (None, None)
        for idx, F, w, ptr, _, _ in R:
            G = np.stack([F[2] - F[4], 2 * F[3]]) if visc else None
            for A, dA, Q, c in ((M, dM, F[:2], s.rho),) + (((K, dK, G, s.nu),) if visc else ()):
                gather(A, idx, ptr, *([np.ascontiguousarray(Re(Q))] * 2), c * np.ascontiguousarray(Re(w)))
                if cx: q, d = np.ascontiguousarray(Re(Q)), np.ascontiguousarray(np.imag(Q)) / EPS; gather(dA, idx, ptr, q, d, c * np.ascontiguousarray(Re(w))); gather(dA, idx, ptr, d, q, c * np.ascontiguousarray(Re(w))); gather(dA, idx, ptr, q, q, c * np.ascontiguousarray(np.imag(w)) / EPS)
        for o, b in zip(s.o, s.B): m = s.rb * b.area; M[o, o] += m; M[o + 1, o + 1] += m; M[o + 2, o + 2] += m * b.gy2
        return (M, K, dM, dK) if cx else (M, K)
    def carry(s, R, V, x):
        """rate + transport: v.(dv/dt + u.grad v), rows at a pose with imaginary part EPS x speed; x the state"""
        N = np.zeros((s.N, s.N)); M = np.zeros((s.N, s.N))
        for idx, F, w, ptr, _, _ in R:
            f, d = Re(F), np.imag(F) / EPS; q = np.where(idx >= 0, x[idx], 0); ux, uy = (q * f[1]).sum(1)[:, None], -(q * f[0]).sum(1)[:, None]; A = np.ascontiguousarray(f[:2]); gather(M, idx, ptr, A, A, s.rho * w); gather(N, idx, ptr, A, np.stack([d[0] + ux * f[2] + uy * f[3], d[1] + ux * f[3] + uy * f[4]]), s.rho * w)
        for o, b in zip(s.o, s.B): m = s.rb * b.area; M[o, o] += m; M[o + 1, o + 1] += m; M[o + 2, o + 2] += m * b.gy2
        return M, N
    def on(s, M): return np.flatnonzero(s.may & (np.diag(M) > s.tau * max(s.rho, 1e-300) * s.alone))
    def assemble(s, C, visc=True): x, w = s.points(C); return s.mass(s.rows(C, x, w), visc)
EPS = 1e-30
class LU:                                       # own scale for every function
    def __init__(s, A, sym):
        g = A.diagonal() if sym else np.sqrt(np.asarray(A.multiply(A).sum(1)).ravel()); d = np.where(g > 0, abs(g), 1)**-.5; s.d = d; s.A = (sp.diags(d) @ A @ sp.diags(d)).tocsr(); s.A.sort_indices()
        if pypardiso: s.p = pypardiso.PyPardisoSolver(mtype=11); s.p.factorize(s.A)
        else: s.f = sla.splu(s.A.tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=.01)
    def __call__(s, b):
        go = (lambda r: s.p.solve(s.A, r)) if pypardiso else s.f.solve; b = s.d * b; x = go(b); x = x + go(b - s.A @ x); return s.d * x
    def free(s):
        if pypardiso: s.p.free_memory(everything=True)
def lin(A, b, f, y, sym=True):                  # unknowns f, the others as told in y -> state, what the told ones need
    y = y.copy(); q = LU(sp.csr_matrix(A[np.ix_(f, f)]) if isinstance(A, np.ndarray) else A[f][:, f], sym); y[f] = q((b - A @ y)[f]); q.free(); return y, A @ y - b
def held(s, C, a, V=None, full=False):
    """one step from rest, a = density / step: all forces for unit motions of every body (3n x 3n, load on the fluid)"""
    s.rho, s.rb = max(a, 0.), 0.; r = s.rho; s.rho = r or 1.; M, K = s.assemble(C); s.rho_ = r; f = s.on(M); s.rho = r; A = (M if r else 0) + K; free = np.setdiff1d(f, s.told); g = A[free, free]; free = free[g > 0]; q = LU(sp.csr_matrix(A[np.ix_(free, free)]), True); Y = np.zeros((s.N, len(s.told)))
    for i, t in enumerate(s.told): Y[t, i] = 1; Y[free, i] = q(-A[free, t])
    q.free(); J = Y.T @ A @ Y; s.nun = len(free); return (J, Y, A, free) if full else J
def march(s, dt, T, pose=None, rate=None, c0=None, push=None, fault=None, say=None, V0=None, stop=None):
    """told poses (n x 3) and speeds, or free bodies under push(t). Stage 1: carrying, x linear in time from a to b with a jump at the start, energy only lost by the jump. Stage 2: (M1 + dt K1) x1 = M1 b + dt f, symmetric positive"""
    told = pose is not None; c = np.array(pose(0.) if told else c0, float); nbod = s.nbod; x = np.zeros(s.N); q = np.array(rate(0.) if told else (V0 if V0 is not None else 0 * c), float); x[s.told] = q.ravel(); M0 = s.assemble(c, False)[0]; act = s.on(M0); out = []; dot = lambda M, a: a @ (M @ a) / 2; xo = x; n = 0
    if V0 is not None or (told and abs(q).max() > 0): f = np.setdiff1d(act, s.told); x = lin(M0, 0 * x, f, x)[0]; xo = x
    M0 = sp.csr_matrix(M0); Z = lambda f: np.setdiff1d(f, s.told) if told else f; nT = round(T / dt)
    for n in range(1, nT + 1):
        t = n * dt; at = (lambda u: np.array(pose(t - dt + u * dt), float)) if told else (lambda u: c + u * dt * q); c1 = at(1.); M1, K1 = s.assemble(c1); new = s.on(M1); M1, K1 = sp.csr_matrix(M1), sp.csr_matrix(K1); both = np.union1d(act, new); A = [[M0 / 2, 0], [0, M1 / 2]]
        for u in (.5 - 12**-.5, .5 + 12**-.5):
            cu, vu = at(u), np.array(rate(t - dt + u * dt), float) if told else q; px, pw = s.points(cu); Mq, N = s.carry(s.rows(cu + 1j * EPS * vu, px, pw), vu, x + u * (x - xo)); S = dt / 2 * ((N - N.T) / 2 if fault != 'skew' else N); Mq, S = sp.csr_matrix(Mq), sp.csr_matrix(S); p = (1 - u, u); del N
            for i in (0, 1):
                for j in (0, 1): A[i][j] = A[i][j] + p[i] * p[j] * S + (j - i) * Mq / 4
        y = np.zeros(2 * s.N); f = Z(both); fa = f[M0.diagonal()[f] > 0]
        if told: y[s.told], y[s.N + s.told] = q.ravel(), q.ravel()
        y, R = lin(sp.bmat(A, format='csr'), np.r_[M0 @ x, np.zeros(s.N)], np.r_[fa, f + s.N], y, False); a, b = y[:s.N], y[s.N:]; Ra, Rb = R[s.told] * told, R[s.N + s.told] * told; W1 = Ra @ a[s.told] + Rb @ b[s.told]
        r = M1 @ b; y = np.zeros(s.N); q1 = None
        if told: q1 = np.array(rate(t), float); y[s.told] = q1.ravel()
        else: r[s.told] += dt * np.ravel(push(t))
        x1, R2 = lin(M1 + dt * K1, r, Z(new), y); R2 = R2[s.told] * told; D = dt * (x1 @ (K1 @ x1)); E0, Eb, E1 = dot(M0, x), dot(M1, b), dot(M1, x1); W = W1 + (R2 @ x1[s.told] if told else dt * np.ravel(push(t)) @ x1[s.told]); l1, l2 = dot(M0, a - x), dot(M1, x1 - b); o_, n_ = set(act), set(new)
        out.append(dict(t=t, F=((Ra + Rb + R2) / dt).reshape(nbod, 3) if told else np.array(push(t)), q=x1[s.told].reshape(nbod, 3), c=c1, E=E1, W=W, D=D, false=E1 - E0 + D - W, handed=Eb - W1, loss1=l1, loss2=l2, book=E1 - E0 + D + l1 + l2 - W, n=len(new), born=len(n_ - o_), dropped=len(o_ - n_), pts=sum(s.npt), per_point=s.per_point))
        if say: say(out[-1])
        xo, x, c, act, M0 = x, x1, c1, new, M1; q = q1 if told else x1[s.told].reshape(nbod, 3)
        if not np.isfinite(E1) or (stop and stop(out[-1])): break
    s.x = x; return out
