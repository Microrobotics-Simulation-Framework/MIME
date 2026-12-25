"""1-D test: several materials on one body mesh, one velocity field of hats on a fixed lattice, backward Euler, three ways to carry inertia.
rule P: fixed material points; R: the same, points re-made on each step's pieces; C: skew transport of the lattice field at unit density, then read with the new density; M: the mesh carries its own velocity (no lattice)."""
import sys, json
import numpy as np
from scipy.linalg import solve_banded
G4, W4 = np.polynomial.legendre.leggauss(4); G4, W4 = (G4 + 1) / 2, W4 / 2
G3, W3 = np.polynomial.legendre.leggauss(3); G3, W3 = (G3 + 1) / 2, W3 / 2
PHI = .6


class Law:
    """per element: kind 0 neo-Hookean bar, 1 isothermal gas about pressure E, 2 skeleton that cannot close below J = PHI; E modulus, eta viscosity"""
    def __init__(s, kind, E, eta): s.k, s.E, s.eta = kind, E, eta
    def all(s, J):
        E, k = s.E, s.k; Je = (J - PHI) / (1 - PHI)
        with np.errstate(all='ignore'):
            e = np.select([k == 0, k == 1], [E / 2 * ((J * J - 1) / 2 - np.log(J)), E * (J - 1 - np.log(J))], E * (1 - PHI) / 2 * ((Je * Je - 1) / 2 - np.log(Je)))
        d = np.select([k == 0, k == 1], [E / 2 * (J - 1 / J), E * (1 - 1 / J)], E / 2 * (Je - 1 / Je)); h = np.select([k == 0, k == 1], [E / 2 * (1 + 1 / J ** 2), E / J ** 2], E / 2 / (1 - PHI) * (1 + 1 / Je ** 2))
        ok = (J > 0) & ((k != 2) | (J > PHI)); return (e if ok.all() else np.inf), d, h


def case(name, n):
    """-> rest nodes X, element density, law, start velocity(X), ring?, period or walls"""
    A, B = .2, .5
    def seg(parts): return np.concatenate([np.linspace(a, b, max(1, int(round((b - a) * n))) + 1)[:-1] for a, b in parts] + [[parts[-1][1]]])
    mode = lambda x: np.cos(np.pi * (x - A) / (B - A)); ring = True
    base = name.split('-')[0]; r = float(name.split('-')[1]) if '-' in name else 2.
    if base in ('bar', 'porous'):   # thrown and vibrating in a gas that fills the ring; density r times the gas's
        X = seg([(0, A), (A, B), (B, 1.)]); v0 = lambda x: .3 + np.where((x > A) & (x < B), .2 * mode(x), np.where(x <= A, .2 - .4 * np.sin(np.pi / 2 * (A - x) / .7) ** 2, -.2 + .4 * np.sin(np.pi / 2 * (x - B) / .7) ** 2))
        v0 = lambda x: .3 + np.where((x >= A) & (x <= B), .2 * mode(x), -.2 * np.cos(np.pi * ((x - B) % 1.) / .7))
    elif base == 'vac': X = seg([(A, B)]); v0 = lambda x: .5 + .2 * mode(x)
    elif base == 'gas': X = seg([(0, .25), (.25, .75), (.75, 1.)]); v0 = lambda x: .3 + .15 * np.sin(2 * np.pi * x)
    elif base == 'wall': X = seg([(0, .1), (.1, .4), (.4, 1.)]); ring = False; v0 = lambda x: np.where(x < .1, -.5 * x / .1, np.where(x < .4, -.5, -.5 * (1 - x) / .6))
    m = (X[1:] + X[:-1]) / 2
    ins = {'bar': (m > A) & (m < B), 'porous': (m > A) & (m < B), 'vac': m > 0, 'gas': (m > .25) & (m < .75), 'wall': (m > .1) & (m < .4)}[base]
    rho = np.where(ins, r if base != 'vac' else 1., 1.); kind = np.where(ins, {'bar': 0, 'porous': 2, 'vac': 0, 'gas': 1, 'wall': 0}[base], 1)
    E = np.where(ins, 1. * max(1., r if base in ('bar', 'wall') else 1.), 1. if base != 'wall' else .2); eta = np.where(ins & (base == 'porous'), .02, 0.)
    return X, rho, Law(kind, E, eta), v0, ring, base == 'vac'


class Lat:
    def __init__(s, N, ring): s.N, s.ring, s.h = N, ring, 1. / N; s.n = N if ring else N + 1
    def B(s, x):
        g = x * s.N; c = np.floor(g).astype(int); c = c if s.ring else np.clip(c, 0, s.N - 1); f = g - c; return (c % s.n if s.ring else c), ((c + 1) % s.n if s.ring else c + 1), f
    def V(s, x): i, j, f = s.B(x); V = np.zeros((len(x), s.n)); k = np.arange(len(x)); V[k, i] += 1 - f; V[k, j] += f; return V
    def read(s, u, x): i, j, f = s.B(x); return (1 - f) * u[i] + f * u[j]
    def mass(s, w, x): i, j, f = s.B(x); a = np.zeros((s.n, s.n)); np.add.at(a, (i, i), w * (1 - f) ** 2); np.add.at(a, (j, j), w * f * f); np.add.at(a, (i, j), w * f * (1 - f)); np.add.at(a, (j, i), w * f * (1 - f)); return a
    def rhs(s, w, x, c): i, j, f = s.B(x); return np.bincount(i, w * (1 - f) * c, s.n) + np.bincount(j, w * f * c, s.n)


def pieces(lat, x, G, W):
    """Gauss points of element-in-cell pieces: element, place in it, share of its length"""
    c0 = np.floor(x[0] * lat.N) + 1; c1 = np.ceil(x[-1] * lat.N) - 1; cut = np.arange(c0, c1 + 1) / lat.N; y = np.unique(np.concatenate([x, cut])); a, b = y[:-1], y[1:]; k = b - a > 1e-15; a, b = a[k], b[k]
    e = np.clip(np.searchsorted(x, (a + b) / 2) - 1, 0, len(x) - 2); l = x[e + 1] - x[e]; p = a[:, None] + (b - a)[:, None] * G; xi = (p - x[e][:, None]) / l[:, None]; return np.repeat(e, len(G)), xi.ravel(), ((b - a) / l)[:, None].repeat(len(G), 1).ravel() * np.tile(W, len(a))


def skew(lat, u, dt):
    """(M + dt/2 N) u+ = (M - dt/2 N) u at unit density on the whole lattice"""
    n, h = lat.n, lat.h; M = np.zeros((n, n)); Q = np.zeros((n, n)); i = np.arange(lat.N); j = (i + 1) % n if lat.ring else i + 1
    np.add.at(M, (i, i), h / 3); np.add.at(M, (j, j), h / 3); np.add.at(M, (i, j), h / 6); np.add.at(M, (j, i), h / 6)
    um = (u[i] + u[j]) / 2   # int u (psi_i psi_j' - psi_i' psi_j) over a cell = int u / h = mean of u
    np.add.at(Q, (i, j), um / 2); np.add.at(Q, (j, i), -um / 2)
    if not lat.ring:
        k = np.arange(1, n - 1); r = np.zeros(n); A = M + dt / 2 * Q; b = (M - dt / 2 * Q) @ u; r[k] = np.linalg.solve(A[np.ix_(k, k)], b[k]); return r
    return np.linalg.solve(M + dt / 2 * Q, (M - dt / 2 * Q) @ u)


def fit(A, b, live):
    """least-norm least squares, scaled"""
    d = 1 / np.sqrt(A.diagonal()[live]); u = np.zeros(len(b)); S = A[np.ix_(live, live)] * np.outer(d, d); e, Q = np.linalg.eigh(S); k = e > 1e-13 * e[-1]; f = lambda r: Q[:, k] @ ((Q[:, k].T @ r) / e[k]); r = d * b[live]; y = f(r); y = y + f(r - S @ y); u[live] = d * y; return u


def newton(mass_solve, x, L, Sx, laws, l0, M, g, dt, live, per, z0):
    """min 1/2 z M z - g z + sum l0 psi(J(x + dt S z)) + dt x viscosity"""
    z = z0.copy(); D = np.diff(np.eye(len(x)), axis=0) / l0[:, None] @ Sx; J0 = np.diff(x) / l0
    def en(z): e, _, _ = laws.all(J0 + dt * D @ z); return .5 * z @ M @ z - g @ z + (l0 @ e if np.ndim(e) else np.inf) + .5 * dt * (l0 * laws.eta) @ (D @ z) ** 2
    if not np.isfinite(en(z)): z = z * 0
    e0 = en(z)
    for it in range(60):
        _, d, H = laws.all(J0 + dt * D @ z); gr = M @ z - g + D.T @ (dt * l0 * (d + laws.eta * (D @ z))); A = M + D.T @ ((dt * l0 * (dt * H + laws.eta))[:, None] * D); s = fit(A, -gr, live); dec = -gr @ s; t = 1.
        while en(z + t * s) > e0 - 1e-4 * t * dec + 1e-13 * abs(e0) and t > 1e-8: t /= 2
        z = z + t * s; e0 = en(z)
        if dec < 1e-24 + 1e-15 * abs(e0) and t == 1: break
    return z


def runM(name, n, dt, T, keep=None):
    """the mesh's own velocity, consistent mass, tridiagonal (ring: wrapped through a dense solve when small, else Sherman-Morrison)"""
    X, rho, L, v0, ring, vac = case(name, n); l = np.diff(X); m = rho * l; x = X.copy(); ne = len(l); per = ring and not vac; nn = ne if per else ne + 1; v = v0(X[:nn]).astype(float); I = np.arange(ne); Jj = (I + 1) % nn if per else I + 1
    def solve(d, o, r):   # symmetric, diag d, off-diagonal o (o[i]: i to Jj[i])
        if not per:
            f = np.ones(nn, bool); f[[0, -1]] = vac; ab = np.zeros((3, nn)); ab[1] = np.where(f, d, 1); ab[0, 1:] = o * f[:-1] * f[1:]; ab[2, :-1] = o * f[:-1] * f[1:]; return solve_banded((1, 1), ab, r * f)
        g = -d[0]; ab = np.zeros((3, nn)); ab[1] = d; ab[1, 0] -= g; ab[1, -1] -= o[-1] ** 2 / g; ab[0, 1:] = o[:-1]; ab[2, :-1] = o[:-1]; u = np.zeros(nn); u[0] = g; u[-1] = o[-1]; y = solve_banded((1, 1), ab, r); q = solve_banded((1, 1), ab, u); f = o[-1] / g; return y - q * (y[0] + f * y[-1]) / (1 + q[0] + f * q[-1])
    Md = np.bincount(I, m / 3, nn) + np.bincount(Jj, m / 3, nn); mv = lambda z: Md * z + np.bincount(I, m / 6 * z[Jj], nn) + np.bincount(Jj, m / 6 * z[I], nn); df = lambda z: (z[Jj] - z[I]) / l
    if not ring: v[[0, -1]] = 0
    E0 = .5 * v @ mv(v); E = E0; up = -9; ns = int(round(T / dt)); out = {}
    for k in range(ns):
        b = mv(v); z = v.copy(); J0 = np.diff(x) / l; en = lambda z: (lambda e: .5 * z @ mv(z) - b @ z + (l @ e if np.ndim(e) else np.inf) + .5 * dt * (l * L.eta) @ df(z) ** 2)(L.all(J0 + dt * df(z))[0]); e0 = en(z)
        for it in range(60):
            _, d, H = L.all(J0 + dt * df(z)); q = dt * (d + L.eta * df(z)); gr = mv(z) - b + np.bincount(Jj, q, nn) - np.bincount(I, q, nn); c = dt * (dt * H + L.eta) / l; s = solve(Md + np.bincount(I, c, nn) + np.bincount(Jj, c, nn), m / 6 - c, -gr); dec = -gr @ s; t = 1.
            while en(z + t * s) > e0 - 1e-4 * t * dec + 1e-13 * abs(e0) and t > 1e-8: t /= 2
            z = z + t * s; e0 = en(z)
            if dec < 1e-24 + 1e-15 * abs(e0) and t == 1: break
        v = z; x = x + dt * (v[np.arange(ne + 1) % nn] if per else v); En = .5 * v @ mv(v) + l @ L.all(np.diff(x) / l)[0]; up = max(up, (En - E) / E0); E = En
    V = v[np.arange(ne + 1) % nn] if per else v; return dict(X=X, V=V, x=x, E=E / E0, up=up, E0=E0)


def run(name, N, ratio, dt, T, rule, pq=4, dm=0., seed=0, free_=0):
    """ratio: mesh elements a lattice cell; pq: fixed points: pieces of 4 Gauss points a lattice cell / 4 (points a cell = max(4 ratio, about 4 pq))"""
    X, rho, L, v0, ring, vac = case(name, N * ratio); l = np.diff(X); m = rho * l; ne = len(l); lat = Lat(N, ring); x = X.copy(); per = ring and not vac
    sub = max(1, int(np.ceil(pq / ratio))); ef = np.repeat(np.arange(ne), 4 * sub); xf = np.tile(((np.arange(sub)[:, None] + G4) / sub).ravel(), ne); sf = np.tile(np.tile(W4 / sub, sub), ne)
    pos = lambda x, e, xi: x[e] * (1 - xi) + x[e + 1] * xi; gp = (lambda x: (ef, xf, sf)) if rule == 'P' else (lambda x: pieces(lat, x, G3, W3))
    g = np.arange(lat.n) / N; e, xi, sh = gp(x); w = m[e] * sh; free = np.ones(lat.n, bool)
    if not ring: free[[0, -1]] = False
    rng = np.random.default_rng(seed); A = lat.mass(w, pos(x, e, xi)); live = free & (A.diagonal() > 0); u = fit(A, lat.rhs(w, pos(x, e, xi), v0(pos(X, e, xi))), live); ns = int(round(T / dt)); o = dict(T=0., Tup=-9., Tn=0, F1=0., proj=0., half=0., mom=0., momp=0., up=-9., wmax=0.); E0 = None; Jmin = 9; dJ = 0; mm = m.sum(); jump = 0
    xs = x   # places where the last solve measured its inertia
    for k in range(ns):
        ein, xin, wn_ = e, xi, w; Kold = .5 * w @ lat.read(u, pos(xs, e, xi)) ** 2; Pold = w @ lat.read(u, pos(xs, e, xi)); Eel = l @ L.all(np.diff(x) / l)[0]
        if E0 is None: E0 = Kold + Eel; Et = E0; U0 = np.sqrt(2 * Kold * mm)
        Jo, Jn = np.diff(xs) / l, np.diff(x) / l; dJ = max(dJ, np.abs(Jn / Jo - 1).max()); o['F1'] += .5 * np.bincount(e, w * lat.read(u, pos(xs, e, xi)) ** 2, ne) @ (Jo / Jn - 1)
        if rule == 'C':
            if vac: j = np.flatnonzero(lat.mass(w, pos(xs, e, xi)).diagonal() > 0); jj = np.arange(lat.n); cen = np.median(j); dd = (jj[:, None] - j[None] + lat.n // 2) % lat.n - lat.n // 2; u = u[j[np.argmin(np.abs(dd), 1)]]   # empty nodes: the nearest node with mass
            us = skew(lat, u, dt)
        e, xi, sh = gp(x); w = m[e] * sh; xq = pos(x, e, xi); c = lat.read(us, xq) if rule == 'C' else lat.read(u, pos(xs, e, xi)); Kst = .5 * w @ (c * c); Pst = w @ c
        t_ = (Kst - Kold) / E0; o['T'] += t_; o['Tup'] = max(o['Tup'], t_); o['Tn'] += t_ > 1e-15; o['mom'] = max(o['mom'], abs(Pst - Pold) / U0)
        ws = w.copy()
        if dm: ws[rng.integers(len(w))] *= 1 + dm
        A = lat.mass(ws, xq); live = free & (A.diagonal() > 0); b = lat.rhs(w, xq, c); S = lat.V(x); live |= free & (S != 0).any(0)
        up_ = fit(A, b, free & (A.diagonal() > 0)); r = lat.read(up_, xq) - c; o['proj'] += .5 * w @ lat.read(up_, xq) ** 2 / E0 - Kst / E0; o['momp'] = max(o['momp'], abs(w @ r) / U0)
        J2 = A.copy(); idx = np.flatnonzero(live & (J2.diagonal() == 0)); J2[idx, idx] = 1e-300
        u = up_ if free_ else newton(None, x, L, S, L, l, J2, b, dt, live, per, up_); xs = x; x = x + dt * S @ u; v = lat.read(u, xq); o['half'] += .5 * w @ (v - c) ** 2 / E0
        if np.diff(x).min() <= 0: return dict(o, stop='fold', k=k)
        En = .5 * w @ v ** 2 + l @ L.all(np.diff(x) / l)[0]; o['up'] = max(o['up'], (En - Et) / E0); Et = En; Jmin = min(Jmin, (np.diff(x) / l).min())
    return dict(o, stop='end', E=Et / E0, X=X, x=x, V=lat.read(u, xs), xs=xs, lat=lat, u=u, dJ=dJ, Jmin=Jmin, gap=float(x[np.flatnonzero(np.diff(rho) != 0)[0] + 1]) if name[:4] == 'wall' else 0., rho=rho, E0=E0)


def err(o, ref):
    """relative velocity error in the mass norm, read at fixed material places of the bar and gas alike; and at places alone"""
    y = (np.arange(4000) + .5) / 4000 * (o['X'][-1] - o['X'][0]) + o['X'][0]; r = o['rho'][np.clip(np.searchsorted(o['X'], y) - 1, 0, len(o['rho']) - 1)]; v = o['lat'].read(o['u'], np.interp(y, o['X'], o['xs'])); q = np.interp(y, ref['X'], ref['V']); px = np.interp(y, o['X'], o['x']) - np.interp(y, ref['X'], ref['x'])
    return float(np.sqrt((r * (v - q) ** 2).sum() / (r * q ** 2).sum())), float(np.sqrt((r * px ** 2).sum() / r.sum()))
