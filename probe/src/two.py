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
    def __init__(s, brk, periodic=False):
        s.b = np.asarray(brk, float); m = len(s.b) - 1; s.per = m if periodic else 0; s.n = m if periodic else m + 3
        if periodic: h = s.b[1] - s.b[0]; t = s.b[0] + h * np.arange(-3, m + 4)
        else: t = np.r_[[s.b[0]] * 3, s.b, [s.b[-1]] * 3]
        s.C = np.zeros((m, 4, 4))
        for i in range(m + 3):
            c = np.zeros(m + 3); c[i] = 1; pp = PPoly.from_spline(BSpline(t, c, 3)); 
            for k in range(m):
                if 0 <= i - k < 4: s.C[k, i - k] = pp.c[:, k + 3][::-1]
    def __call__(s, x):
        k = np.clip(np.searchsorted(s.b, np.real(x), 'right') - 1, 0, len(s.b) - 2); d = (x - s.b[k])[:, None]; c = s.C[k]
        i = k[:, None] + np.arange(4)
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
    def __init__(s, L=(12, 12), H=.5, R=.8, D=2., mode='FADE', rule='own', B=2., h0=.25, g=.4, Href=.5, rat=1., rho=0., nu=1., gr=5, gt=4, rb=1., data=False):
        s.L, s.H, s.R, s.D, s.mode, s.rule, s.rho, s.nu, s.gr, s.gt, s.rb, s.data = L, H, R, D, mode, rule, rho, nu, gr, gt, rb, data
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
        if s.mode == 'FADE': on = far > s.band[0]
        elif s.rule == 'inner': on = near >= s.R + s.D / 2
        else: on = (near >= s.R) & (far > s.R + s.D)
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
            d = np.r_[t[1:], t[:1] + 2 * np.pi] - t; k = np.real(d) > 1e-13; q = (t[k, None] + d[k, None] * (g4 + 1) / 2).ravel()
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
        x, y, w, r, t = ring; X = s.room(x, y); th = t - c[2]; th = th - 2 * np.pi * np.floor(np.real(th) / (2 * np.pi))
        ip, p0, p1, p2 = s.P(r); it, t0, t1, t2 = s.T(th); C, S = np.cos(t), np.sin(t); rr = r[:, None]; f = lambda a, b: (a[:, :, None] * b[:, None, :]).reshape(len(r), 16)
        def polar(fr, ft, frr, frt, ftt):
            C_, S_ = C[:, None], S[:, None]; q = fr / rr + ftt / rr**2; m = frt / rr - ft / rr**2
            return [C_ * fr - S_ * ft / rr, S_ * fr + C_ * ft / rr, C_ * C_ * frr - 2 * S_ * C_ * m + S_ * S_ * q, S_ * C_ * (frr - q) + (C_ * C_ - S_ * S_) * m, S_ * S_ * frr + 2 * S_ * C_ * m + C_ * C_ * q]
        W, W1, W2 = smooth((r - s.band[0]) / s.band[1]); W1, W2 = W1 / s.band[1], W2 / s.band[1]**2; W, W1, W2 = W[:, None], W1[:, None], W2[:, None]
        dW = polar(W1, 0 * W, W2, 0 * W, 0 * W); dx, dy = (x - c[0])[:, None], (y - c[1])[:, None]; ca, sa = np.cos(c[2]), np.sin(c[2]); o = 1 + 0 * dx; z = 0 * dx
        cat = lambda *a: np.concatenate(a, 1); l0 = cat(ca * dy - sa * dx, -(ca * dx + sa * dy), -(dx**2 + dy**2) / 2, o)
        l = [cat(-sa * o, -ca * o, -dx, z), cat(ca * o, -sa * o, -dy, z), cat(z, z, -o, z), cat(z, z, z, z), cat(z, z, -o, z)]
        def mul(w0, dw, a0, da):
            return [w0 * da[0] + dw[0] * a0, w0 * da[1] + dw[1] * a0, w0 * da[2] + 2 * dw[0] * da[0] + dw[2] * a0, w0 * da[3] + dw[0] * da[1] + dw[1] * da[0] + dw[3] * a0, w0 * da[4] + 2 * dw[1] * da[1] + dw[4] * a0]
        bl = mul(W, dW, l0, l); a0 = f(p0, t0); a = polar(f(p1, t0), f(p0, t1), f(p2, t0), f(p1, t1), f(p0, t2)); fade = s.mode == 'FADE'
        if fade: a = mul(W, dW, a0, a)
        ride = [cat(q1, q2) for q1, q2 in zip(bl, a)]; vx, vy = v[0] - v[2] * dy, v[1] + v[2] * dx
        rt = [-(vx * ride[2] + vy * ride[3]) - v[2] * ride[1], -(vx * ride[3] + vy * ride[4]) + v[2] * ride[0]]
        if fade:
            g0 = vx * dW[0] + vy * dW[1]; gx = vx * dW[2] + vy * dW[3] + v[2] * dW[1]; gy = vx * dW[3] + vy * dW[4] - v[2] * dW[0]
            ro = mul(1 - W, [-q for q in dW], X[1], X[2]); rot = [gx * X[1] + g0 * X[2][0], gy * X[1] + g0 * X[2][1]]
        else: ro = X[2]; rot = [0 * ro[0], 0 * ro[0]]
        ib = 4 + (ip[:, :, None] * s.T.n + it[:, None, :]).reshape(len(r), 16); i4 = np.tile(np.arange(4), (len(r), 1))
        res.append((np.concatenate([i4, ib, X[0]], 1), [cat(q1, q2) for q1, q2 in zip(ride + rt, ro + rot)], w))
        x, y, w = out; X = s.room(x, y); res.append((X[0], X[2] + [0 * X[1], 0 * X[1]], w)); s.npt = (len(r), len(x)); return res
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
        mb = s.rb * np.pi * s.R**2; M = M + sp.csr_matrix(([mb, mb, mb * s.R**2 / 2], ([0, 1, 2], [0, 1, 2])), (s.N, s.N))
        if x is None: return M.tocsr(), K.tocsr()
        N = N + sp.csr_matrix(([-mb * v[2], mb * v[2]], ([0, 1], [1, 0])), (s.N, s.N)); return M.tocsr(), K.tocsr(), N.tocsr()
    def wallset(s, f):                     # room coefficients of a field f(x, y) (its wall rows are the data)
        gv = lambda S: np.convolve(np.r_[[S.b[0]] * 2, S.b, [S.b[-1]] * 2], np.ones(3) / 3, 'valid')
        def col(S): q = gv(S); i, a, _, _ = S(q); A = np.zeros((S.n, S.n)); A[np.arange(S.n)[:, None], i] = a; return q, A
        x, A = col(s.X); y, B = col(s.Y); return np.linalg.solve(B, np.linalg.solve(A, f(x[:, None], y[None, :])).T).T.ravel()
def solve(A, b):
    d = 1 / np.sqrt(abs(np.real(A.diagonal()))); S = (sp.diags(d) @ A @ sp.diags(d)).tocsc(); return d * sla.splu(S, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0., options=dict(SymmetricMode=True)).solve(d * b)
def cond(A):
    d = 1 / np.sqrt(A.diagonal()); S = (sp.diags(d) @ A @ sp.diags(d)).tocsc(); S = (S + S.T) / 2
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
    """told motion (pose(t), rate(t) in the lab) or free (push = force x, y, torque in the lab, function of t). Step:
    1. on the old list, norm-keeping: (M0 + S dt/2) x' = (M0 - S dt/2) x0   2. on the new list: ((M0 + M1)/2 + dt K1) x1 = M0 x' + dt f. M0 is one matrix over ALL functions, on or off."""
    told = pose is not None; c = np.array(pose(0.) if told else c0, float); x = np.zeros(s.N); q = np.array(rate(0.) if told else (0, 0, 0), float); x[:3] = turn(q, -c[2]); M = None; out = []
    act, _ = s.lists(c); E0 = 0.
    for n in range(1, round(T / dt) + 1):
        t = n * dt; M0, _, N = s.mats(c, x, q); S = (N - N.T) / 2 if fault != 'skew' else N; fr = act[3:] if told else act; h = dt / 2
        r = -dt * (S @ x); xp = x.copy(); G = (M0 + h * S)[fr][:, fr]; xp[fr] += solve(G, r[fr]); Ft = (M0 @ (xp - x) + h * (S @ (xp + x)))[:3] / dt      # what holds the told speeds in the transport
        Et = xp @ (M0 @ xp) / 2; E0 = x @ (M0 @ x) / 2; c1 = np.array(pose(t), float) if told else c + dt * q; M1, K1 = s.mats(c1); new, _ = s.lists(c1); A = (M0 + M1) / 2 + dt * K1; b = M0 @ xp; x1 = np.zeros(s.N)
        if told: x1[:3] = turn(rate(t), -c1[2]); fr = new[3:]
        else: fr = new; b[:3] += dt * turn(push(t), -c1[2])
        x1[fr] = solve(A[fr][:, fr], (b - A[:, :3] @ x1[:3] if told else b)[fr]); Fc = (A @ x1 - M0 @ xp)[:3] / dt; E1 = x1 @ (M1 @ x1) / 2; D = dt * (x1 @ (K1 @ x1)); W = dt * (Ft @ x[:3] * told + Fc @ x1[:3])
        d = x1 - xp; loss = d @ (M0 @ d) / 2; F = turn(Fc, c1[2]) + (turn(Ft, c[2]) if told else 0); a, b_ = set(act), set(new)
        out.append(dict(t=t, F=F, q=turn(x1[:3], c1[2]), c=c1, E=E1, W=W, D=D, handed=Et - dt * (Ft @ x[:3]) * told, loss=loss, book=E1 - E0 + D + loss - W, n=len(new), born=len(b_ - a), dropped=len(a - b_), pts=sum(s.npt)))
        if say: print(' '.join('%s=%s' % (k, np.array2string(np.asarray(v), precision=5)) for k, v in out[-1].items()), flush=True)
        x, c, act = x1, c1, new; q = turn(x1[:3], c1[2]) if not told else np.array(rate(t), float)
    return out
