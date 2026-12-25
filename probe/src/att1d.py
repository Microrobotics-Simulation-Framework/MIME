"""1-D test code: node-mass transport (W), point fit (P), skew-form control (C).
Periodic lattice on [0,1). Own code; dense algebra; runs of seconds."""
import sys
import numpy as np

TAU = 2 * np.pi


class Lattice:
    def __init__(s, xs, kind='p1', wall=None):
        s.xs = np.asarray(xs, float); s.N = len(s.xs); s.kind = kind
        s.hs = np.diff(np.append(s.xs, s.xs[0] + 1.0))
        s.nd = s.N if kind == 'p1' else 2 * s.N
        s.wall = wall  # None or dict(x=..., delta=...)
        s.ndt = s.nd + (1 if wall else 0)

    def basis(s, x):
        x = np.mod(x, 1.0)
        c = np.searchsorted(s.xs, x, side='right') - 1
        c = np.where(c < 0, s.N - 1, c)
        xi = (np.mod(x - s.xs[c], 1.0)) / s.hs[c]
        cn = (c + 1) % s.N
        if s.kind == 'p1':
            idx = np.stack([c, cn], 1); val = np.stack([1 - xi, xi], 1)
        elif s.kind == 'b2':
            idx = np.stack([c, s.N + c, cn], 1)
            val = np.stack([(1 - xi) ** 2, 2 * xi * (1 - xi), xi ** 2], 1)
        if s.wall:
            d = np.abs(np.mod(x - s.wall['x'] + .5, 1.0) - .5)
            w = np.minimum(1.0, d / s.wall['delta'])
            val = val * w[:, None]
            if s.wall.get('node', True):
                idx = np.concatenate([idx, np.full((len(x), 1), s.nd)], 1)
                val = np.concatenate([val, (1 - w)[:, None]], 1)
        return idx, val

    def read(s, u, x):
        idx, val = s.basis(x)
        return (u[idx] * val).sum(1)

    def nodal(s, f):
        """coefficients that interpolate f at nodes (and midpoints for b2)."""
        u = np.zeros(s.ndt); u[:s.N] = f(s.xs)
        if s.kind == 'b2':
            xm = s.xs + s.hs / 2; un = np.append(u[:s.N], u[0])
            u[s.N:2 * s.N] = 2 * f(xm) - (un[:-1] + un[1:]) / 2
        return u


def table(lat, w, xo, xn, lat2=None):
    io, vo = lat.basis(xo); i_n, vn = (lat2 or lat).basis(xn)
    T = np.zeros((lat.ndt, lat.ndt))
    for a in range(io.shape[1]):
        for b in range(i_n.shape[1]):
            np.add.at(T, (io[:, a], i_n[:, b]), w * vo[:, a] * vn[:, b])
    return T


def nodemass(lat, w, x):
    i, v = lat.basis(x); m = np.zeros(lat.ndt)
    for a in range(i.shape[1]): np.add.at(m, i[:, a], w * v[:, a])
    return m


def wedge(G, m, mp, u, info=None):
    """writing 2. G antisymmetric, m old masses, mp new masses."""
    a = np.sqrt(np.maximum(m, 0)); b = np.sqrt(np.maximum(mp, 0)); c = a + b
    act = c > 0; n = act.sum()
    S = G[np.ix_(act, act)] / np.outer(c[act], c[act])
    p = a[act] * u[act]
    y = np.linalg.solve(np.eye(n) + S, np.sqrt(2) * p)
    wv = np.sqrt(2) * y - p
    us = np.zeros_like(u); live = b[act] > 0
    ia = np.where(act)[0]
    us[ia[live]] = wv[live] / b[act][live]
    if info is not None:
        info['drop'] = .5 * (wv[~live] ** 2).sum()
        info['normS'] = np.linalg.norm(S, 2) if n else 0.
        info['maxS'] = np.abs(S).max() if n else 0.
        info['pnew'] = wv; info['act'] = act
    return us


def rootmass(dtF, m, mp, u):
    """writing 1 (dt folded into dtF = T - T')."""
    s = np.sqrt(m); sp = np.sqrt(mp); sb = (s + sp) / 2
    act = sb > 0; n = act.sum()
    dtA = dtF[np.ix_(act, act)] / (2 * np.outer(sb[act], sb[act]))
    p = s[act] * u[act]
    pp = np.linalg.solve(np.eye(n) + dtA / 2, (np.eye(n) - dtA / 2) @ p)
    us = np.zeros_like(u); live = sp[act] > 0; ia = np.where(act)[0]
    us[ia[live]] = pp[live] / sp[act][live]
    return us


def pointfit(lat, w, xn, c):
    i, v = lat.basis(xn); A = np.zeros((lat.ndt, lat.ndt)); r = np.zeros(lat.ndt)
    for a in range(i.shape[1]):
        np.add.at(r, i[:, a], w * v[:, a] * c)
        for b in range(i.shape[1]):
            np.add.at(A, (i[:, a], i[:, b]), w * v[:, a] * v[:, b])
    return np.linalg.lstsq(A, r, rcond=1e-13)[0]


def plain(lat, w, xn, c):
    i, v = lat.basis(xn); m = np.zeros(lat.ndt); r = np.zeros(lat.ndt)
    for a in range(i.shape[1]):
        np.add.at(r, i[:, a], w * v[:, a] * c); np.add.at(m, i[:, a], w * v[:, a])
    return np.where(m > 0, r / np.where(m > 0, m, 1), 0)


# ---- control C: skew form, unit density, consistent mass, Crank-Nicolson (uniform hats)
def skew_cn(u, h, dt, adv=None, tol=1e-14):
    N = len(u); I = np.arange(N); R = (I + 1) % N
    M = np.zeros((N, N)); M[I, I] = 2 * h / 3; M[I, R] += h / 6; M[R, I] += h / 6
    g = np.array([.5 - .5 / np.sqrt(3), .5 + .5 / np.sqrt(3)])

    def Nmat(a):
        K = np.zeros((N, N))
        for xi in g:
            aq = a[I] * (1 - xi) + a[R] * xi; dq = (a[R] - a[I]) / h
            for (ti, tv) in ((I, 1 - xi), (R, xi)):
                for (vi, vv, dv) in ((I, 1 - xi, -1 / h), (R, xi, 1 / h)):
                    np.add.at(K, (ti, vi), .5 * h * tv * (aq * dv + .5 * dq * vv))
        return K
    up = u.copy()
    for _ in range(200):
        a = (u + up) / 2 if adv is None else adv
        K = Nmat(a)
        un = np.linalg.solve(M + dt / 2 * K, (M - dt / 2 * K) @ u)
        if np.abs(un - up).max() < tol: up = un; break
        up = un
    return up, M


# ---- a material: points with masses, free flight from u0
class Flight:
    def __init__(s, u0, du0, rho0, a=0., b=1., n=4096):
        X = a + (b - a) * (np.arange(n) + .5) / n
        s.X = X; s.w = rho0(X) * (b - a) / n; s.u0 = u0; s.c = u0(X); s.J1 = du0(X)

    def x(s, t): return s.X + t * s.c
    def J(s, t): return 1 + t * s.J1


def err(lat, u, fl, t):
    e = lat.read(u, fl.x(t)) - fl.c
    return np.sqrt((fl.w * e * e).sum() / (fl.w * fl.c ** 2).sum())


def run_w(lat, fl, dt, nst, u=None, plant=None, rng=None, writing='B'):
    """transport only with given places. returns dict of worst identity defects."""
    if u is None: u = lat.nodal(fl.u0)
    out = dict(mass=0., mom=0., en=0., normS=0., maxS=0., drop=0., neg=0.)
    K0 = None
    for k in range(nst):
        xo = fl.x(k * dt); xn = fl.x((k + 1) * dt)
        T = table(lat, fl.w, xo, xn); m = T.sum(1); mp = T.sum(0)
        mg = nodemass(lat, fl.w, xn)
        out['mass'] = max(out['mass'], np.abs(mp - mg).max() / mg.max())
        if plant is not None:
            j = rng.choice(np.where(mp > 1e-3 * mp.max())[0]); mp = mp.copy(); mp[j] *= 1 + plant
        info = {}
        us = wedge(T - T.T, m, mp, u, info) if writing == 'B' else rootmass(T - T.T, m, mp, u)
        K = .5 * (m * u * u).sum(); Kn = .5 * (mp * us * us).sum()
        if K0 is None: K0 = K
        P = (m * u).sum(); Pn = (mp * us).sum()
        out['en'] = max(out['en'], abs(Kn + info.get('drop', 0) - K) / K0)
        out['mom'] = max(out['mom'], abs(Pn - P) / (m * np.abs(u)).sum())
        out['drop'] += info.get('drop', 0) / K0
        out['normS'] = max(out['normS'], info.get('normS', 0)); out['maxS'] = max(out['maxS'], info.get('maxS', 0))
        out['neg'] = min(out['neg'], m.min())
        u = us
    out['u'] = u
    return out


def lat_uniform(N, kind='p1'): return Lattice(np.arange(N) / N, kind)


def lat_levels(N, kind='p1'):
    """cells 1/N on [0,.5), 1/(2N) on [.5,1): a level jump at .5 and at 0."""
    return Lattice(np.concatenate([np.arange(N // 2) / N, .5 + np.arange(N) / (2 * N)]), kind)


def rho_jump(R): return lambda X: np.where((X > .25) & (X < .75), R, 1.0)
