"""Two grids, plane flow, stream function: a room grid and a ring grid that rides with a disc. Modes ADD, FADE."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from scipy.interpolate import BSpline, PPoly
from scipy.special import kve
GX = {n: np.polynomial.legendre.leggauss(n) for n in range(1, 21)}
def lift(z, f, df):                       # first order in the imaginary part: complex step stays exact
    r = np.real(z); return f(r) + (1j * np.imag(z) * df(r) if np.iscomplexobj(z) else 0)
acos = lambda z: lift(z, np.arccos, lambda r: -1 / np.sqrt(1 - r * r))
asin = lambda z: lift(z, np.arcsin, lambda r: 1 / np.sqrt(1 - r * r))
class Spl:
    """Cubic splines on breaks t (clamped) or periodic uniform (n functions): value and two derivatives of the four alive."""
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
        k = np.clip(np.searchsorted(s.b, np.real(x), 'right') - 1, 0, len(s.b) - 2); d = (x - s.b[k])[:, None]; c = s.C[k]
        i = s.f[k][:, None] + np.arange(4)
        if s.per: i = i % s.per
        c0, c1, c2, c3 = np.moveaxis(c, 2, 0)
        return i, ((c3 * d + c2) * d + c1) * d + c0, (3 * c3 * d + 2 * c2) * d + c1, 6 * c3 * d + 2 * c2
def smooth(s):                            # 1 -> 0 with two continuous slopes
    s = np.where(np.real(s) < 0, 0, np.where(np.real(s) > 1, 1, s))
    return 1 - s**3 * (10 - 15 * s + 6 * s * s), -30 * s * s * (1 - s)**2, -60 * s * (1 - s) * (1 - 2 * s)
def grade(D, h0, g, H, lev):
    s = np.linspace(0, D, 4001); h = lev * ((h0 + g * s)**-4. + (H / lev)**-4.)**-.25
    x = np.r_[0, np.cumsum(.5 * (1 / h[1:] + 1 / h[:-1]) * np.diff(s))]; n = int(np.ceil(x[-1] - 1e-9)); return np.interp(np.linspace(0, x[-1], n + 1), x, s)
class Two:
    def __init__(s, L=(12, 12), H=.5, R=.8, D=2., mode='FADE', rule='own', B=2., h0=.25, g=.4, Href=.5, rat=1., rho=0., nu=1., gr=5, gt=4, rb=1., data=False, tip=.5):
        s.tip = tip * H
        s.L, s.H, s.R, s.D, s.mode, s.rule, s.rho, s.nu, s.gr, s.gt, s.rb, s.data = L, H, R, D, mode, rule, rho, nu, gr, gt, rb, data
        s.area, s.gy2, s.ell = np.pi * R * R, R * R / 2, D
        s.X = Spl(np.linspace(0, L[0], round(L[0] / H) + 1)); s.Y = Spl(np.linspace(0, L[1], round(L[1] / H) + 1))
        lev = H / Href; s.rk = R + grade(D, h0, g, H * rat, lev); s.P = Spl(s.rk)
        nt = max(8, round(2 * np.pi * (R + D) / (H * rat))); s.T = Spl(np.linspace(0, 2 * np.pi, nt + 1), True)
        s.nb = s.P.n * nt; s.nr = s.X.n * s.Y.n; s.N = 4 + s.nb + s.nr; s.band = (R + D - B * H, B * H) if mode == 'FADE' else (R, D)
        a = np.arange(s.nb).reshape(s.P.n, nt); s.body = (a[2:] if mode == 'FADE' else a[2:-2]).ravel() + 4
        i, j = np.meshgrid(np.arange(s.X.n), np.arange(s.Y.n), indexing='ij'); s.ri, s.rj = i.ravel(), j.ravel()
        s.wall = (s.ri < 2) | (s.rj < 2) | (s.ri > s.X.n - 3) | (s.rj > s.Y.n - 3)
    def alive(s, c):                       # which room functions are on
        c = np.real(c); far, near = 0., 0.
        for S, i, x in ((s.X, s.ri, c[0]), (s.Y, s.rj, c[1])):
            lo = S.b[np.maximum(i - 3, 0)] - x; hi = S.b[np.minimum(i + 1, len(S.b) - 1)] - x
            far = far + np.maximum(abs(lo), abs(hi))**2; near = near + np.maximum(np.maximum(lo, -hi), 0)**2
        far, near = far**.5, near**.5
        if s.mode == 'FADE': on = (far > s.band[0] + s.tip) | s.filmed(c)
        elif s.rule == 'inner': on = near >= s.R + s.D / 2
        else: on = (near >= s.R) & (far > s.R + s.D)
        return on
    def filmed(s, c):                      # room functions that reach a place where a near wall's weight may be under one (those that do not have no energy and stay nought)
        on = np.zeros(s.nr, bool); c = np.real(np.asarray(c)); a = [np.maximum(np.maximum(S.lo[i] - v, v - S.hi[i]), 0) for S, i, v in ((s.X, s.ri, c[0]), (s.Y, s.rj, c[1]))]
        for k, sg, e in s.films(c): h = (s.X.lo[s.ri], s.Y.lo[s.rj])[k] if sg > 0 else s.L[k] - (s.X.hi[s.ri], s.Y.hi[s.rj])[k]; on |= h + np.maximum(np.maximum(a[0], a[1]) - max(s.reach(c)), 0) < 2 * s.ell
        return on
    def lists(s, c):
        on = s.alive(c); w = on & s.wall; return np.r_[np.arange(4), s.body, 4 + s.nb + np.flatnonzero(on & ~s.wall)], 4 + s.nb + np.flatnonzero(w)
    def points(s, c):
        """ring: radii ride, each circle cut at the room's lines; outside: rows, cut at the rim; whole cells beyond"""
        R1 = s.R + s.D; ed = np.unique(np.r_[s.rk, s.band[0]]); g, gw = GX[s.gr]; xs, ys, ws, rs, ts = [], [], [], [], []
        g4, w4 = GX[s.gt]; rq = (ed[:-1, None] + np.diff(ed)[:, None] * (g + 1) / 2).ravel(); rw = (np.diff(ed)[:, None] * gw / 2).ravel()
        cz = np.asarray(c); lx, ly = s.X.b, s.Y.b; kn = s.T.b[:-1] + cz[2]
        for r, w in zip(rq, rw):
            u = (lx - cz[0]) / r; u = acos(u[abs(np.real(u)) < 1]); v = (ly - cz[1]) / r; v = asin(v[abs(np.real(v)) < 1])
            t = np.concatenate([kn, u, -u, v, np.pi - v]); t = t - 2 * np.pi * np.floor(np.real(t) / (2 * np.pi)); t = t[np.argsort(np.real(t))]
            d = np.r_[t[1:], t[:1] + 2 * np.pi] - t; mid = np.real(t + d / 2); k = (np.real(d) > 1e-13) & (abs(np.real(cz[0]) + r * np.cos(mid) - s.L[0] / 2) < s.L[0] / 2) & (abs(np.real(cz[1]) + r * np.sin(mid) - s.L[1] / 2) < s.L[1] / 2); q = (t[k, None] + d[k, None] * (g4 + 1) / 2).ravel()
            ts.append(q); ws.append((d[k, None] * w4 / 2).ravel() * w * r); rs.append(np.full(q.size, r))
        r = np.concatenate(rs); t = np.concatenate(ts); w = np.concatenate(ws); ring = (cz[0] + r * np.cos(t), cz[1] + r * np.sin(t), w, r, t)
        x0, y0 = np.real(cz[0]), np.real(cz[1]); H = s.H; I = np.arange(len(lx) - 1); J = np.arange(len(ly) - 1); m = 1e-9
        A, Bb = max(np.floor((x0 - R1 - m) / H), 0), min(np.ceil((x0 + R1 + m) / H), len(I)); C, E = max(np.floor((y0 - R1 - m) / H), 0), min(np.ceil((y0 + R1 + m) / H), len(J))
        ii, jj = np.meshgrid(I, J, indexing='ij'); o = ~((ii >= A) & (ii < Bb) & (jj >= C) & (jj < E)); gg, gh = np.meshgrid(g4, g4); wg = np.outer(w4, w4).ravel() * H * H / 4
        xo = (H * (ii[o][:, None] + (gg.ravel() + 1) / 2)).ravel(); yo = (H * (jj[o][:, None] + (gh.ravel() + 1) / 2)).ravel(); wo = np.tile(wg, o.sum())
        X0, X1, Y0, Y1 = lx[int(A)], lx[int(Bb)], ly[int(C)], ly[int(E)]; ins = lx[int(A):int(Bb) + 1]
        e = (ins - cz[0]) / R1; e = e[abs(np.real(e)) < 1]; e = R1 * np.sqrt(1 - e * e); br = np.concatenate([ly[int(C):int(E) + 1] + 0 * cz[1], cz[1] + e, cz[1] - e, [cz[1] - R1, cz[1] + R1]])
        br = br[(np.real(br) >= Y0) & (np.real(br) <= Y1)]; br = br[np.argsort(np.real(br))]; xs, ys, ws = [xo], [yo], [wo]
        g8, w8 = GX[8]; z = (g8 + 1) / 2; zz = z * z * (3 - 2 * z); zw = 3 * z * (1 - z) * w8
        for a, b in zip(br[:-1], br[1:]):
            if np.real(b - a) < 1e-12: continue
            for yq, wq in zip(a + (b - a) * zz, (b - a) * zw):
                h2 = R1 * R1 - (yq - cz[1])**2; p = ins + 0 * cz[0]; hole = np.real(h2) > 0
                if hole: q = np.sqrt(h2); p = np.concatenate([p, [cz[0] - q, cz[0] + q]]); p = p[np.argsort(np.real(p))]
                l, d = p[:-1], np.diff(p); k = np.real(d) > 1e-13
                if hole: k &= abs(np.real(l + d / 2 - cz[0])) > np.real(q)
                xq = (l[k, None] + d[k, None] * (g4 + 1) / 2).ravel(); xs.append(xq); ys.append(np.full(xq.size, yq)); ws.append((d[k, None] * w4 / 2).ravel() * wq)
        return ring, tuple(np.concatenate(v) for v in (xs, ys, ws))
    def rows(s, c, v=(0, 0, 0)):
        """per point set: index array and d/dx, d/dy, xx, xy, yy, and the rate's d/dx, d/dy of every function; v = velocity of the riding frame (lab)"""
        c = np.asarray(c); ring, out = s.points(c); res = []
        x, y, w = ring[:3]; X = s.room(x, y); ip, it, a0, a, W, dW, D = s.shape(c, ring); W = W[:, None]; dW = [q[:, None] for q in dW]
        dx, dy = (x - c[0])[:, None], (y - c[1])[:, None]; ca, sa = np.cos(c[2]), np.sin(c[2]); o = 1 + 0 * dx; z = 0 * dx
        cat = lambda *a: np.concatenate(a, 1); l0 = cat(ca * dy - sa * dx, -(ca * dx + sa * dy), -(dx**2 + dy**2) / 2, o)
        l = [cat(-sa * o, -ca * o, -dx, z), cat(ca * o, -sa * o, -dy, z), cat(z, z, -o, z), cat(z, z, z, z), cat(z, z, -o, z)]
        def mul(w0, dw, a0, da):
            return [w0 * da[0] + dw[0] * a0, w0 * da[1] + dw[1] * a0, w0 * da[2] + 2 * dw[0] * da[0] + dw[2] * a0, w0 * da[3] + dw[0] * da[1] + dw[1] * da[0] + dw[3] * a0, w0 * da[4] + 2 * dw[1] * da[1] + dw[4] * a0]
        fade = s.mode == 'FADE'; vx, vy = v[0] - v[2] * dy, v[1] + v[2] * dx
        def carried(g): return [-(vx * g[0] + vy * g[1]), -(vx * g[2] + vy * g[3]) - v[2] * g[1], -(vx * g[3] + vy * g[4]) + v[2] * g[0]]      # rate of a function that rides, and its slopes
        r0 = cat(W * l0, W * a0 if fade else a0); ride = [cat(q1, q2) for q1, q2 in zip(mul(W, dW, l0, l), mul(W, dW, a0, a) if fade else a)]; rt = carried(ride)
        if fade:
            wr = carried(dW); G = s.wall_weight(x, y, c, D) if s.films(c) else None
            if G is not None:              # near a wall every riding function fades out on the wall: weight times G
                g0, dG, gd = G[0][:, None], [q[:, None] for q in G[1]], carried([q[:, None] for q in G[2]]); g1, ga, gb = G[3]; g1, ga, gb = g1[:, None], ga[:, None], gb[:, None]
                gr = [g1 * gd[0], g1 * gd[1] + ga * gd[0], g1 * gd[2] + gb * gd[0]]; both = lambda f0, df, fr: [g0 * fr[0] + f0 * gr[0], g0 * fr[1] + dG[0] * fr[0] + df[0] * gr[0] + f0 * gr[1], g0 * fr[2] + dG[1] * fr[0] + df[1] * gr[0] + f0 * gr[2]]
                rt, wr = both(r0, ride, rt), both(W, dW, wr); ride, dW, W = mul(g0, dG, r0, ride), mul(g0, dG, W, dW), g0 * W
            ro = mul(1 - W, [-q for q in dW], X[1], X[2]); rot = [-wr[1] * X[1] - wr[0] * X[2][0], -wr[2] * X[1] - wr[0] * X[2][1]]
        else: ro = X[2]; rot = [0 * ro[0], 0 * ro[0]]
        rt = rt[1:]
        ib = 4 + (ip[:, :, None] * s.T.n + it[:, None, :]).reshape(len(x), 16); i4 = np.tile(np.arange(4), (len(x), 1))
        res.append((np.concatenate([i4, ib, X[0]], 1), [cat(q1, q2) for q1, q2 in zip(ride + rt, ro + rot)], w))
        w0 = w; x, y, w = out; X = s.room(x, y); s.xy = [ring[:2], out[:2]]; res.append((X[0], X[2] + [0 * X[1], 0 * X[1]], w)); s.npt = (len(w0), len(x)); return res
    def films(s, c): return [(k, sg, e) for k in (0, 1) for sg, e in ((1, 0.), (-1, s.L[k])) if sg * (np.real(c[k]) - e) - s.reach(c)[k] < 2 * s.ell]      # walls nearer than twice the ring's depth
    def reach(s, c): return s.R, s.R
    def wall_weight(s, x, y, c, D):
        """G = product over near walls of 3 t^2 - 2 t^3, t = to the wall / (to the wall + m x to the body), m = 1 where both add to under the ring's depth, fading to 0 at twice it. -> G, its lab derivatives, those of d (to the body), dG/dd and its slopes"""
        d, dd = D; o, z = 1 + 0 * x, 0 * x; J = [o, [z, z, z, z, z]]; A1, Ax, Ay = z, z, z
        for k, sg, e in s.films(c):
            h = sg * ((x, y)[k] - e); u = (d + h) / s.ell - 1; m, m1, m2 = smooth(u); m1, m2 = m1 / s.ell, m2 / s.ell**2; q = h + m * d; q = np.where(abs(q) < 1e-300, 1e-300, q); t = h / q
            qd, qh, qdd, qdh, qhh = m1 * d + m, 1 + m1 * d, m2 * d + 2 * m1, m2 * d + m1, m2 * d; td, th = -h * qd / q**2, 1 / q - h * qh / q**2
            tdd = -h * qdd / q**2 + 2 * h * qd**2 / q**3; tdh = -qd / q**2 - h * qdh / q**2 + 2 * h * qd * qh / q**3; thh = -2 * qh / q**2 - h * qhh / q**2 + 2 * h * qh**2 / q**3
            g, g1, g2 = t * t * (3 - 2 * t), 6 * t * (1 - t), 6 - 12 * t; fd, fh = g1 * td, g1 * th; fdd, fdh, fhh = g2 * td * td + g1 * tdd, g2 * td * th + g1 * tdh, g2 * th * th + g1 * thh
            nx, ny = (sg, 0.) if k == 0 else (0., sg); n = [nx, ny]; P = [fd * dd[0] + fh * nx, fd * dd[1] + fh * ny]
            for a, b, i in ((0, 0, 2), (0, 1, 3), (1, 1, 4)): P.append(fdd * dd[a] * dd[b] + fdh * (dd[a] * n[b] + dd[b] * n[a]) + fhh * n[a] * n[b] + fd * dd[i])
            F0, F = J; fx, fy = fdd * dd[0] + fdh * nx, fdd * dd[1] + fdh * ny      # slopes of dG/dd
            A1, Ax, Ay = A1 * g + F0 * fd, Ax * g + A1 * P[0] + F[0] * fd + F0 * fx, Ay * g + A1 * P[1] + F[1] * fd + F0 * fy
            J = [F0 * g, [F[0] * g + F0 * P[0], F[1] * g + F0 * P[1], F[2] * g + 2 * F[0] * P[0] + F0 * P[2], F[3] * g + F[0] * P[1] + F[1] * P[0] + F0 * P[3], F[4] * g + 2 * F[1] * P[1] + F0 * P[4]]]
        return J[0], J[1], dd, (A1, Ax, Ay)
    def shape(s, c, ring):
        """ring functions (two index parts, value, lab derivatives) and the weight with its lab derivatives"""
        x, y, w, r, t = ring; th = t - c[2]; th = th - 2 * np.pi * np.floor(np.real(th) / (2 * np.pi))
        ip, p0, p1, p2 = s.P(r); it, t0, t1, t2 = s.T(th); C, S = np.cos(t), np.sin(t); rr = r[:, None]; f = lambda a, b: (a[:, :, None] * b[:, None, :]).reshape(len(r), 16)
        def polar(fr, ft, frr, frt, ftt):
            C_, S_ = C[:, None], S[:, None]; q = fr / rr + ftt / rr**2; m = frt / rr - ft / rr**2
            return [C_ * fr - S_ * ft / rr, S_ * fr + C_ * ft / rr, C_ * C_ * frr - 2 * S_ * C_ * m + S_ * S_ * q, S_ * C_ * (frr - q) + (C_ * C_ - S_ * S_) * m, S_ * S_ * frr + 2 * S_ * C_ * m + C_ * C_ * q]
        W, W1, W2 = smooth((r - s.band[0]) / s.band[1]); W1, W2 = W1 / s.band[1], W2 / s.band[1]**2; z = 0 * W[:, None]; dW = [q[:, 0] for q in polar(W1[:, None], z, W2[:, None], z, z)]
        return ip, it, f(p0, t0), polar(f(p1, t0), f(p0, t1), f(p2, t0), f(p1, t1), f(p0, t2)), W, dW, (r - s.R, [C, S, S * S / r, -S * C / r, C * C / r])
    def room(s, x, y):
        i, a, a1, a2 = s.X(x); j, b, b1, b2 = s.Y(y); f = lambda p, q: (p[:, :, None] * q[:, None, :]).reshape(len(x), 16)
        return 4 + s.nb + (i[:, :, None] * s.Y.n + j[:, None, :]).reshape(len(x), 16), f(a, b), [f(a1, b), f(a, b1), f(a2, b), f(a1, b1), f(a, b2)]
    def mats(s, c, x=None, v=(0, 0, 0)):
        """mass (with the body), viscous, and with a state x: rate + transport N and its skew half"""
        M = K = N = 0; mk = lambda d, i: sp.csr_matrix((d.ravel(), i.ravel(), np.arange(0, i.size + 1, i.shape[1])), (i.shape[0], s.N))
        for i, F, w in s.rows(c, v):
            fx, fy, xx, xy, yy, tx, ty = F; w = w[:, None]; Bx, By = mk(fx, i), mk(fy, i); wx, wy = mk(w * fx, i).T, mk(w * fy, i).T
            M = M + s.rho * (wx @ Bx + wy @ By); K = K + s.nu * (mk(w * (xx - yy), i).T @ mk(xx - yy, i) + 4 * mk(w * xy, i).T @ mk(xy, i))
            if x is not None:
                q = x[i]; ux, uy = (q * fy).sum(1)[:, None], -(q * fx).sum(1)[:, None]
                N = N + s.rho * (wy @ mk(ty + ux * xy + uy * yy, i) + wx @ mk(tx + ux * xx + uy * xy, i))
        mb = s.rb * s.area; M = M + sp.csr_matrix(([mb, mb, mb * s.gy2], ([0, 1, 2], [0, 1, 2])), (s.N, s.N))
        if x is None: return M.tocsr(), K.tocsr()
        N = N + sp.csr_matrix(([-mb * v[2], mb * v[2]], ([0, 1], [1, 0])), (s.N, s.N)); return M.tocsr(), K.tocsr(), N.tocsr()
    def wallset(s, f):                     # room coefficients of a field f(x, y) (its wall rows are the data)
        gv = lambda S: np.convolve(np.r_[[S.b[0]] * 2, S.b, [S.b[-1]] * 2], np.ones(3) / 3, 'valid')
        def col(S): q = gv(S); i, a, _, _ = S(q); A = np.zeros((S.n, S.n)); A[np.arange(S.n)[:, None], i] = a; return q, A
        x, A = col(s.X); y, B = col(s.Y); return np.linalg.solve(B, np.linalg.solve(A, f(x[:, None], y[None, :])).T).T.ravel()
def split(P, n, p0, d):
    """convex polygons P (count, most corners, 2) with n corners, cut by the line d.(x - p0) = 0: parts on the side >= 0 and on the other"""
    m = P.shape[1]; k = np.arange(m); nx = np.where(k[None] + 1 < n[:, None], k[None] + 1, 0); r = np.arange(len(P))[:, None]; g = ((P - p0) * np.asarray(d)).sum(-1); g1, Q = g[r, nx], P[r, nx]; live = k[None] < n[:, None]; out = []
    with np.errstate(all='ignore'): X = P + (Q - P) * (g / (g - g1))[..., None]
    for sg in (1, -1):
        a = (np.real(g) * sg >= 0) & live; x = (np.real(g) * np.real(g1) < 0) & live; ok = np.stack([a, x], 2).reshape(len(P), -1); V = np.stack([P, X], 2).reshape(len(P), -1, 2)
        o = np.argsort(~ok, 1, kind='stable'); c = ok.sum(1); w = max(int(c.max(initial=3)), 3); W = V[r, o[:, :w]]; W = np.where((np.arange(w) < c[:, None])[..., None], W, W[np.arange(len(P)), np.maximum(c - 1, 0)][:, None]); W = np.where(np.isfinite(W), W, 0)
        q = np.roll(W, -1, 1); ar = abs(np.real((W[..., 0] * q[..., 1] - W[..., 1] * q[..., 0]).sum(1))) / 2; h = (c > 2) & (ar > 1e-15); out.append((W[h], c[h], h))
    return out
def fill(P, n, g):
    """Gauss points on polygons, as four-sided parts from the first corner"""
    X, Wt = [], []; z, w = GX[g]; a, b = [q.ravel() for q in np.meshgrid((z + 1) / 2, (z + 1) / 2)]; wa = np.outer(w, w).ravel() / 4
    for k in range(1, P.shape[1] - 1, 2):
        h = n > k + 1; A, B, C = P[h, 0], P[h, k], P[h, k + 1]; D = P[h, min(k + 2, P.shape[1] - 1)]; f = lambda u: u[:, None, :]
        va, vb = a[None, :, None], b[None, :, None]; x = (1 - va) * (1 - vb) * f(A) + va * (1 - vb) * f(B) + va * vb * f(C) + (1 - va) * vb * f(D)
        e = (1 - vb) * f(B - A) + vb * f(C - D); q = (1 - va) * f(D - A) + va * f(C - B); X.append(x.reshape(-1, 2)); Wt.append(((e[..., 0] * q[..., 1] - e[..., 1] * q[..., 0]) * wa).ravel())
    return np.concatenate(X), np.concatenate(Wt)
class Box(Two):
    """a sharp box a x b with its own straight graded lattice; double knots on the four face lines; sums on the exact pieces"""
    def __init__(s, L=(12, 12), H=.5, box=(2., 1.6), D=1.4, B=2., h0=.05, g=.4, Href=.5, rho=0., nu=1., gt=4, gp=5, rb=1., **k):
        Two.__init__(s, L, H, .1, D, 'FADE', '', B, .25, .4, Href, 1., rho, nu, 5, gt, rb, **k); a, b = s.box = np.array(box) / 2; s.gp = gp; s.area, s.gy2 = 4 * a * b, (a * a + b * b) / 3; lev = H / Href
        def axis(h):
            u = grade(D, h0, g, H, lev); q = np.linspace(0, h, 2001); d = lev * ((h0 + g * q)**-4. + (H / lev)**-4.)**-.25; x = np.r_[0, np.cumsum(.5 * (1 / d[1:] + 1 / d[:-1]) * np.diff(q))]; n = int(np.ceil(x[-1] - 1e-9)); v = np.interp(np.linspace(0, x[-1], n + 1), x, q)
            t = np.r_[-h - u[::-1], -h + v[1:], (h - v[::-1])[1:], (h + u)[1:]]; return Spl(t, double=[-h, h])
        s.P, s.T = axis(a), axis(b); s.nb = s.P.n * s.T.n; s.N = 4 + s.nb + s.nr; i, j = np.meshgrid(np.arange(s.P.n), np.arange(s.T.n), indexing='ij'); i, j = i.ravel(), j.ravel(); e = 1e-9
        s.body = 4 + np.flatnonzero(~((s.P.lo[i] < a - e) & (s.P.hi[i] > -a + e) & (s.T.lo[j] < b - e) & (s.T.hi[j] > -b + e))); s.b0 = s.box + D - B * H; s.Bw = B * H; s.R1 = s.box + D; s.ell = D * 2**.5
        x, y = s.P.b, s.T.b; k, l = np.meshgrid(np.arange(len(x) - 1), np.arange(len(y) - 1), indexing='ij'); k, l = k.ravel(), l.ravel(); o = ~((abs(x[k] + x[k + 1]) / 2 < a) & (abs(y[l] + y[l + 1]) / 2 < b)); k, l = k[o], l[o]
        s.cells = np.stack([np.c_[x[k], y[l]], np.c_[x[k + 1], y[l]], np.c_[x[k + 1], y[l + 1]], np.c_[x[k], y[l + 1]]], 1); s.near = (np.maximum(abs(x[k]), abs(x[k + 1])) <= s.b0[0] + e) & (np.maximum(abs(y[l]), abs(y[l + 1])) <= s.b0[1] + e)
        s.T.n = s.T.n
    def alive(s, c):                       # off only where the weight is one on the whole support: all four corners inside the inner rectangle
        c = np.real(np.asarray(c)); on = False; ca, sa = np.cos(c[2]), np.sin(c[2])
        for p in (s.X.lo[s.ri], s.X.hi[s.ri]):
            for q in (s.Y.lo[s.rj], s.Y.hi[s.rj]): u, v = p - c[0], q - c[1]; on = on | (abs(ca * u + sa * v) > s.b0[0] + s.tip) | (abs(-sa * u + ca * v) > s.b0[1] + s.tip)
        return on | s.filmed(c)
    def points(s, c):
        c = np.asarray(c); ca, sa = np.cos(c[2]), np.sin(c[2]); Q = np.array([[ca, sa], [-sa, ca]]); P0 = s.cells @ Q + c[:2]; lines = [(np.array([v, 0]), np.array([1., 0])) for v in s.X.b] + [(np.array([0, v]), np.array([0, 1.])) for v in s.Y.b]; near = s.near & (not s.films(c))
        P, n = P0[~near], np.full((~near).sum(), 4); pad = lambda A, w: np.concatenate([A, np.repeat(A[:, -1:], w - A.shape[1], 1)], 1)
        def cut(P, n, ls, keep=None):
            for p, d in ls:
                g = np.real((P - p) @ d); hit = (g.min(1) < -1e-14) & (g.max(1) > 1e-14)
                if not hit.any(): continue
                parts = [(P[~hit], n[~hit])] + [q[:2] for q in split(P[hit], n[hit], p, d)]; w = max(q[0].shape[1] for q in parts); P = np.concatenate([pad(q[0], w) for q in parts]); n = np.concatenate([q[1] for q in parts])
            return P, n
        P, n = cut(P, n, lines); P, n = s.images(P, n) if getattr(s, 'images', None) else (P, n); q = np.real(P.mean(1)); k = (q > 0).all(1) & (q < s.L).all(1); P, n = P[k], n[k]; Z = [fill(P, n, s.gp)] + ([fill(P0[near], np.full(near.sum(), 4), s.gp)] if near.any() else []); x = np.concatenate([q[0] for q in Z]); w = np.concatenate([q[1] for q in Z]); s.pieces = len(P)
        i, j = np.meshgrid(np.arange(len(s.X.b) - 1), np.arange(len(s.Y.b) - 1), indexing='ij'); X, Y = s.X.b, s.Y.b; i, j = i.ravel(), j.ravel(); G = np.stack([np.c_[X[i], Y[j]], np.c_[X[i + 1], Y[j]], np.c_[X[i + 1], Y[j + 1]], np.c_[X[i], Y[j + 1]]], 1); out = []
        U = np.real((G - c[:2]) @ Q.T); far = (U[..., 0].min(1) >= s.R1[0]) | (U[..., 0].max(1) <= -s.R1[0]) | (U[..., 1].min(1) >= s.R1[1]) | (U[..., 1].max(1) <= -s.R1[1]); out = [fill(G[far], np.full(far.sum(), 4), 4)]; R, n = G[~far] + 0 * c[0], np.full((~far).sum(), 4)
        for d, h in ((Q[0], s.R1[0]), (-Q[0], s.R1[0]), (Q[1], s.R1[1]), (-Q[1], s.R1[1])):
            p = c[:2] + h * d; (A, na, _), (R, n, _) = split(R, n, p, d)
            if len(A): out.append(fill(A, na, 4))
        return (x[:, 0], x[:, 1], w), (np.concatenate([q[0][:, 0] for q in out]), np.concatenate([q[0][:, 1] for q in out]), np.concatenate([q[1] for q in out]))
    def shape(s, c, ring):
        x, y, w = ring; ca, sa = np.cos(c[2]), np.sin(c[2]); u, v = ca * (x - c[0]) + sa * (y - c[1]), -sa * (x - c[0]) + ca * (y - c[1]); ip, p0, p1, p2 = s.P(u); it, t0, t1, t2 = s.T(v); f = lambda a, b: (a[:, :, None] * b[:, None, :]).reshape(len(x), 16)
        lab = lambda gu, gv, uu, uv, vv: [ca * gu - sa * gv, sa * gu + ca * gv, ca * ca * uu - 2 * ca * sa * uv + sa * sa * vv, ca * sa * (uu - vv) + (ca * ca - sa * sa) * uv, sa * sa * uu + 2 * ca * sa * uv + ca * ca * vv]
        def one(z, b): sg = np.sign(np.real(z)); a, d, e = smooth((sg * z - b) / s.Bw); return a, sg * d / s.Bw, e / s.Bw**2
        (a, a1, a2), (b, b1, b2) = one(u, s.b0[0]), one(v, s.b0[1])
        qx, qy = np.maximum(abs(np.real(u)) - s.box[0], 0), np.maximum(abs(np.real(v)) - s.box[1], 0); sx, sy = np.sign(np.real(u)), np.sign(np.real(v)); ex, ey = np.where(qx > 0, sx * u - s.box[0], 0), np.where(qy > 0, sy * v - s.box[1], 0); d = np.sqrt(ex * ex + ey * ey); gx, gy = ex / d, ey / d; cr = 1. * ((qx > 0) & (qy > 0))
        D = d, lab(sx * gx, sy * gy, cr * gy * gy / d, -cr * sx * sy * gx * gy / d, cr * gx * gx / d)
        return ip, it, f(p0, t0), lab(f(p1, t0), f(p0, t1), f(p2, t0), f(p1, t1), f(p0, t2)), a * b, lab(a1 * b, a * b1, a2 * b, a1 * b1, a * b2), D
    def reach(s, c): ca, sa = abs(np.cos(np.real(c[2]))), abs(np.sin(np.real(c[2]))); return s.box[0] * ca + s.box[1] * sa, s.box[0] * sa + s.box[1] * ca
def factor(A, sym=True):                             # own scale for every function; one whose energy is nought (no point sees it) stays nought
    g = np.real(A.diagonal()); n = len(g); k = np.flatnonzero(g > 0); A = A[k][:, k] if len(k) < n else A; d = g[k]**-.5
    B = (sp.diags(d) @ A @ sp.diags(d)).tocsc(); F = sla.splu(B, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0., options=dict(SymmetricMode=True)) if sym else sla.splu(B, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=.1)
    def go(b): x = np.zeros(n, np.result_type(A.dtype, b)); x[k] = d * F.solve(d * b[k]); return x
    return go
solve = lambda A, b: factor(A)(b)
def cond(A):
    k = np.flatnonzero(A.diagonal() > 0); A = A[k][:, k]; d = 1 / np.sqrt(A.diagonal()); S = (sp.diags(d) @ A @ sp.diags(d)).tocsc(); S = (S + S.T) / 2
    if S.shape[0] < 1500: e = np.linalg.eigvalsh(S.toarray()); return e[-1], e[0]
    hi = sla.eigsh(S, 1, return_eigenvectors=False, tol=1e-3)[0]
    try: return hi, sla.eigsh(S, 1, sigma=0, return_eigenvectors=False, tol=1e-3)[0]
    except RuntimeError: return hi, 0.
def exact(a, R, nu=1.):
    """disc moving at unit speed along x: stream function's radial part and the reaction on it. a = 0: r ln r + b r + c / r"""
    if a == 0:                             # psi = A(r ln r + b r) + C/r with psi(R)=R, psi'(R)=1, b chosen so that psi ~ small at r = 6
        b = -np.log(6.); m = np.array([[R * np.log(R) + b * R, 1 / R], [np.log(R) + 1 + b, -1 / R**2]]); A, C = np.linalg.solve(m, [R, 1.])
        return (lambda r: A * (r * np.log(r) + b * r) + C / r), -4 * np.pi * nu * A
    k = np.sqrt(a / nu); K1 = kve(1, k * R); dK = -kve(0, k * R) - K1 / (k * R); A, Bc = np.linalg.solve([[1 / R, K1], [-1 / R**2, k * dK]], [R, 1.])
    return (lambda r: A / r + Bc * kve(1, k * r) * np.exp(-k * (r - R))), np.pi * a * (2 * A - R * R)
def onestep(s, c, a, ang=0., full=False):
    """least energy of a |u|^2/2 + viscous, disc at unit speed at angle ang, exact values on the walls"""
    s.rho, s.rb = a, 0.; M, K = s.mats(c); A = M + K; f, F = exact(a, s.R, s.nu); e = np.array([np.cos(ang), np.sin(ang)])
    def psi(x, y):
        dx, dy = x - c[0], y - c[1]; r = np.sqrt(dx * dx + dy * dy); r_ = np.where(np.real(r) < s.R, s.R, r); return (1 - smooth((r - s.R) / 1.5)[0]) * f(r_) * (e[0] * dy - e[1] * dx) / np.where(abs(r) < 1e-9, 1, r)
    x = np.zeros(s.N, A.dtype); act, w = s.lists(c); x[w] = s.wallset(psi)[w - 4 - s.nb]; ca, sa = np.cos(c[2]), np.sin(c[2]); x[0], x[1] = ca * e[0] + sa * e[1], -sa * e[0] + ca * e[1]
    fr = act[3:]; b = -(A[fr] @ x); x[fr] = solve(A[fr][:, fr], b); g = A @ x; q = np.array([ca * g[0] - sa * g[1], sa * g[0] + ca * g[1]])
    return (q @ e, F, x, A, fr, act) if full else (q @ e, F)
def turn(q, a): ca, sa = np.cos(a), np.sin(a); return np.array([ca * q[0] - sa * q[1], sa * q[0] + ca * q[1], q[2]])     # riding frame -> lab
def march(s, dt, T, pose=None, rate=None, c0=None, push=None, fault=None, say=None):
    """told motion (pose(t), rate(t) in the lab) or free (push = force x, y, torque in the lab, function of t). M over ALL functions, on or off. Two stages:
    1. moving and carrying, outside the solve: x linear in time from a to b, a jump at the start, S skew, two times q in the step:
       sum_q w_q [(y.Mq x_t - y_t.Mq x)/2 + y.Sq x] + y_b.M1 b/2 + y_a.M0 a/2 = y_a.M0 x0:      E1(b) = E0(x0) - |a - x0|^2 in M0 / 2 + work of the told speeds
    2. symmetric positive: (M1 + dt K1) x1 = M1 b + dt f:      E1(x1) = E1(b) - |x1 - b|^2 in M1 / 2 - dt x1.K1 x1 + dt f.x1"""
    told = pose is not None; c = np.array(pose(0.) if told else c0, float); x = np.zeros(s.N); q = np.array(rate(0.) if told else (0, 0, 0), float); x[:3] = turn(q, -c[2]); act, _ = s.lists(c); out = []; dot = lambda M, a: a @ (M @ a) / 2; M0 = s.mats(c)[0]; xo = x
    def go(A, b, f, held_, sym=True):                # one solve for the unknowns f, the others as told in held_
        y = held_.copy(); y[f] = factor(A[f][:, f], sym)((b - A @ y)[f]); return y, A @ y - b
    for n in range(1, round(T / dt) + 1):
        t = n * dt; at = (lambda u: np.array(pose(t - dt + u * dt), float)) if told else (lambda u: c + u * dt * q); c1 = at(1.); M1, K1 = s.mats(c1); new, _ = s.lists(c1); both = np.union1d(act, new); A = [[M0 / 2, 0], [0, M1 / 2]]
        for u in (.5 - 12**-.5, .5 + 12**-.5):
            Mq, _, N = s.mats(at(u), x + u * (x - xo) if n > 1 else x, np.array(rate(t - dt + u * dt), float) if told else q); S = dt / 2 * ((N - N.T) / 2 if fault != 'skew' else N); p = (1 - u, u)
            for i in (0, 1):
                for j in (0, 1): A[i][j] = A[i][j] + p[i] * p[j] * S + (j - i) * Mq / 4
        y = np.zeros(2 * s.N); f = both[3:] if told else both
        if told: y[:3], y[s.N:s.N + 3] = turn(q, -c[2]), turn(q, -c1[2])
        y, R = go(sp.bmat(A, format='csr'), np.r_[M0 @ x, np.zeros(s.N)], np.r_[f, f + s.N], y, False); a, b = y[:s.N], y[s.N:]; Ra, Rb = R[:3] * told, R[s.N:s.N + 3] * told; W1 = Ra @ a[:3] + Rb @ b[:3]
        r = M1 @ b; y = np.zeros(s.N)
        if told: q1 = np.array(rate(t), float); y[:3] = turn(q1, -c1[2])
        else: r[:3] += dt * turn(push(t), -c1[2])
        x1, R2 = go(M1 + dt * K1, r, new[3:] if told else new, y); R2 = R2[:3] * told; D = dt * (x1 @ (K1 @ x1)); E0, Eb, E1 = dot(M0, x), dot(M1, b), dot(M1, x1); W = W1 + (R2 @ x1[:3] if told else dt * turn(push(t), -c1[2]) @ x1[:3]); l1, l2 = dot(M0, a - x), dot(M1, x1 - b)
        o_, n_ = set(act), set(new)
        out.append(dict(t=t, F=(turn(Ra, c[2]) + turn(Rb + R2, c1[2])) / dt if told else push(t), q=turn(x1[:3], c1[2]), c=c1, E=E1, W=W, D=D, handed=Eb - W1, loss=l1 + l2, loss1=l1, loss2=l2, book=E1 - E0 + D + l1 + l2 - W, n=len(new), born=len(n_ - o_), dropped=len(o_ - n_), pts=sum(s.npt)))
        if say: print(' '.join('%s=%s' % (k, np.array2string(np.asarray(v), precision=5)) for k, v in out[-1].items()), flush=True)
        xo, x, c, act, M0 = x, x1, c1, new, M1; q = q1 if told else turn(x1[:3], c1[2])
    return out
def held(s, c, a, V, old=None):
    """one step in a room at rest: disc or box held at the lab speeds V (x, y, turn); a = density / step; old = the flow the matter brings, a function of points. -> force x, y, torque that hold it"""
    s.rho, s.rb = a, 0.; M, K = s.mats(c); A = M + K; b = np.zeros(s.N, A.dtype)
    if old is not None:
        for i, F, w in s.rows(c):
            x, y = s.xy.pop(0); u = old(np.c_[np.real(x), np.real(y)]); b += np.bincount(i.ravel(), (a * w[:, None] * (F[1] * u[:, :1] - F[0] * u[:, 1:])).ravel(), s.N)
    x = np.zeros(s.N, A.dtype); act, _ = s.lists(c); fr = act[3:]; x[:3] = turn(np.asarray(V, float), -c[2]); x[fr] = solve(A[fr][:, fr], (b - A[:, :3] @ x[:3])[fr]); s.nun = len(fr); return turn((A @ x - b)[:3], c[2])
