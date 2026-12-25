"""Drag law (mu/kappa) u in a layer or a disc. Exact answers; steady and in time; a freely moving porous disc."""
import sys, json, numpy as np, scipy.sparse as sp
from scipy.special import ive
from fem import *


def exact_layer(y0, H, k, G=1.0):
    """drag layer 0<y<y0, fluid y0<y<H, no slip at 0 and H, mu = 1. Returns u(y), flux in the fluid"""
    l = np.sqrt(k); T = lambda s: np.tanh(s)
    # below: u = G k (1 - e^{-y/l}) + a (e^{(y-y0)/l} - e^{-(y+y0)/l}); above: u = -G/2 (y-H)(y-y0) + ui (H-y)/(H-y0)
    e = np.exp(-y0 / l); D = H - y0
    # ui = G k (1-e) + a (1 - e^2);  slope: G k e/l + a (1+e^2)/l = G D/2 - ui/D
    a = (G * D / 2 - G * k * (1 - e) / D - G * k * e / l) / ((1 + e * e) / l + (1 - e * e) / D)
    ui = G * k * (1 - e) + a * (1 - e * e)
    u = lambda y: np.where(y < y0, G * k * (1 - np.exp(-np.minimum(y, y0) / l)) + a * (np.exp((np.minimum(y, y0) - y0) / l) - np.exp(-(np.minimum(y, y0) + y0) / l)),
                           -G / 2 * (y - H) * (y - y0) + ui * (H - y) / D)
    return u, G * D ** 3 / 12 + ui * D / 2, ui


def layer(mode, k, frac, m=1, ncy=8, y0c=3, **kw):
    """h = 1/m; interface at (y0c + frac) of the coarse cell"""
    H = float(ncy); y0 = y0c + frac; h = 1.0 / m
    if k == 0:
        u, Q, ui = (lambda y: np.where(y > y0, -.5 * (y - H) * (y - y0), 0.0)), (H - y0) ** 3 / 12, 0.0
    else:
        u, Q, ui = exact_layer(y0, H, k)
    geo = Plane(y0)
    G = Grid(2, ncy * m, h, geo, mode, np.sqrt(k), perx=True, **kw)
    H_ = visc(G) + mass(G, (G.sd == 1) / k)
    S = Saddle(G)
    f = G.Vu.T @ G.w
    v, lam = S.solve(H_, f, np.zeros(G.B.shape[0]))
    Qh = float((G.w * (G.sd == 0)) @ (G.Vu @ v)) / (2 * h)
    Fh = float((G.w * (G.sd == 1) / k) @ (G.Vu @ v)) / (2 * h)
    ev = S.eigs()
    return dict(case='layer', mode=mode, kh2=k / h ** 2, frac=frac, m=m, Q=Q, errQ=Qh / Q - 1, wallQ=(H - y0) ** 3 / 12 / Q - 1,
                L2=relL2(G, v, lambda x, y: (u(y), 0 * y)), eig=ev, res=S.res, lost=S.nlost)


class ExDisc:
    """Stokes flow past a disc (drag 4 pi A, A = 1, mu = 1); k = 0: no slip; else drag law inside. psi = f(r) sin th"""
    def __init__(s, R, k, c):
        s.R, s.k, s.c = R, k, c; l = np.sqrt(k); s.l = l
        L = np.log(R)
        if k == 0:                       # f = r ln r + B r + C / r, f = f' = 0
            s.B, s.C = np.linalg.solve([[R, 1 / R], [1, -1 / R ** 2]], [-R * L, -L - 1])
            return
        z = R / l
        r1 = ive(1, z); r0 = ive(0, z)   # E I1(r/l) scaled so that the scaled values carry exp((r-R)/l)
        d1 = (r0 - r1 / z) / l; d2 = (r1 - d1 * l / z + r1 / z ** 2) / l ** 2
        D = 2 * k / R ** 2               # from the pressure
        # unknown B, C, E: f, f', f'' continuous
        M = np.array([[R, 1 / R, -r1], [1, -1 / R ** 2, -d1], [0, 2 / R ** 3, -d2]])
        s.B, s.C, s.E = np.linalg.solve(M, [D * R - R * L, D - L - 1, -1 / R]); s.D = D

    def f(s, r):
        out = r * np.log(r) + s.B * r + s.C / r; do = np.log(r) + 1 + s.B - s.C / r ** 2
        if s.k == 0:
            return np.where(r > s.R, out, 0), np.where(r > s.R, do, 0)
        z = r / s.l; sc = np.exp((np.minimum(r, s.R) - s.R) / s.l)
        i1 = ive(1, z) * sc; i0 = ive(0, z) * sc
        return np.where(r > s.R, out, s.D * r + s.E * i1), np.where(r > s.R, do, s.D + s.E * (i0 - i1 / z) / s.l)

    def __call__(s, x, y):
        X, Y = x - s.c[0], y - s.c[1]; r = np.maximum(np.hypot(X, Y), 1e-12); C, S = X / r, Y / r
        f, fp = s.f(r)
        ur, ut = f / r * C, -fp * S
        return ur * C - ut * S, ur * S + ut * C


def fluidforce(G, v, lam, kind, mu=1.0):
    """force (or torque) on the body from the fluid outside: minus the residual against a field that is 1 on the body"""
    t = G.chi(kind)
    # the test field is a plain lattice field: build its tables from the plain grid
    e = np.zeros((3, G.nq)); r2 = np.sqrt(2)
    L = G.Lp
    n = G.nn
    vx, vy = t[:n], t[G.nf:G.nf + n]
    gx = [L[0] @ vx, L[1] @ vx, L[0] @ vy, L[1] @ vy]
    te = np.stack([r2 * gx[0], r2 * gx[3], gx[1] + gx[2]])
    s = (G.S @ v).reshape(3, -1) * mu
    p = G.Pm @ lam
    o = G.w * (G.sd == 0)
    return -float((o * ((te * s).sum(0) + p * (gx[0] + gx[3]))).sum())


def plain_tables(G):
    """gradient tables of the unweighted lattice functions at the same points (for the force read-out)"""
    if G.mode == 'rigid':
        g = Grid.__new__(Grid)
    h = G.h; x, y = G.x, G.y
    nx = G.nx
    I = G.cell // G.ny; J = G.cell % G.ny
    NX, DX = q2(x / h - I); NY, DY = q2(y / h - J)
    nodes = np.stack([(2 * I + a) + G.Wx * (2 * J + b) for b in range(3) for a in range(3)], 1)
    P = np.repeat(np.arange(G.nq), 9)
    Vx = np.stack([DX[:, a] * NY[:, b] for b in range(3) for a in range(3)], 1) / h
    Vy = np.stack([NX[:, a] * DY[:, b] for b in range(3) for a in range(3)], 1) / h
    mk = lambda V: sp.csr_matrix((V.ravel(), (P, nodes.ravel())), shape=(G.nq, G.nn))
    G.Lp = (mk(Vx), mk(Vy))


def pose(seed, L, h0):
    r = np.random.default_rng(1000 + seed)
    return L / 2 + (r.random(2) - .5) * h0


def disc(mode, kh2, seed, N, R=1.0, L=4.0, eig=True, **kw):
    """kh2: permeability over the cell squared; box data from the exact field"""
    h = L / N; c = pose(seed, L, L / 12); k = kh2 * h * h
    ex = ExDisc(R, k, c)
    G = Grid(N, N, h, Disc(c, R), mode, np.sqrt(k) if k else None, **kw); plain_tables(G)
    H = visc(G)
    if mode != 'rigid':
        H = H + mass(G, (G.sd == 1) / k)
    S = Saddle(G); v0 = G.diri(ex)
    v, lam = S.solve(H, -(H @ v0), -(G.B @ v0)); v = v + v0
    F = fluidforce(G, v, lam, 'x')
    out = dict(case='disc', mode=mode, kh2=kh2, seed=seed, N=N, errF=F / (4 * np.pi) - 1, F=F, L2=relL2(G, v, ex, G.sd == 0), res=S.res, lost=S.nlost, ncut=G.ncut)
    if mode != 'rigid':
        out['errFin'] = float((G.w * (G.sd == 1) / k) @ (G.Vu @ v)) / (4 * np.pi) - 1
    if eig:
        out['eig'] = S.eigs(0)
    return out


def pmarch(mode, kh2, seed, N, dt=0.05, steps=40, wrong=None, free=None, lift=False, F=1.0, R=0.8, L=4.0):
    """closed box, porous disc: fixed and stirred, or free (its solid part of mass 'free' pushed by a force); in time, density 1"""
    from laws import Model, Newton
    h = L / N; c = pose(seed, L, L / 6) + .2; k = kh2 * h * h; G = Grid(N, N, h, Disc(c, R), mode, np.sqrt(k)); f = None; pk = 0.0
    al = (G.sd == 1) / k
    if free is not None: G.extend(2, lift)
    else: f = F * (G.Vu.T @ (-G.w * (G.y - 2)) + G.Vv.T @ (G.w * (G.x - 2)))
    M = Model(G, 1.0, Newton(1.0), al, None, free, f=f, Fext=(F, .3 * F), wrong=wrong); v = np.zeros(M.nd); dp = []; df, E, sd, ei, mo = [], [], [], [], []
    w = G.w
    for q in range(steps):
        vn = v
        if q == steps // 2: M.f = 0 * M.f; M.Fext = 0 * M.Fext
        v = M.solve(vn, vn, dt, tol=1e-9, itmax=8); T = M.ledger(v, vn, dt); sz = abs(T['work']) + abs(T['dKin']) + T['num_kin'] + T['heat_visc'] + T['heat_drag']; pk = max(pk, sz); df.append(abs(T['defect'])); dp.append(abs(T['defect']) * sz / pk); e = T['dKin'] + T['num_kin']
        # the same ledger with drag read as a store of alpha dt / 2 |u|^2
        a = lambda z: .5 * dt * float((w * al) @ ((M.Uu @ z) ** 2 + (M.Uv @ z) ** 2))
        dd = T['work'] - e - T['heat_visc'] - (a(v) - a(vn)) - a(v - vn); sd.append(abs(dd) / (abs(T['work']) + abs(T['dKin']) + T['heat_visc']))
        E.append(.5 * float(w @ ((G.Vu @ v) ** 2 + (G.Vv @ v) ** 2)) + (.5 * free * float((v[-2:] ** 2).sum()) if free is not None else 0))
        if free is not None:                             # what the solid loses to the drag, the fluid gets
            dr = float((w * al) @ (M.Uu @ v)); mo.append(abs(free / dt * (v[-2] - vn[-2]) - M.Fext[0] - dr) / (abs(dr) + abs(M.Fext[0]) + 1e-300))
        if q % 20 == 0: ei.append(M.sad.eigs(0)[0])
    a = np.array(df)
    return dict(case='pmarch', mode=mode, kh2=kh2, seed=seed, N=N, wrong=wrong, free=free, lift=lift, defmax=float(a.max()), defpeak=max(dp), defmin2=float(a[1:].min()), detect=float((a[1:] > 1e-6).mean()), selfdef=float(max(sd)), exch=max(mo) if mo else None,
                Emid=E[steps // 2 - 1], Eend=E[-1], U=float(v[-2]), eig=ei)


def limit(mode, seed, N, R=1.0, L=4.0, ks=(1, .1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8)):
    """box data held at the exact field of the SOLID disc; the drag as the permeability falls, against the solid disc's solve"""
    h = L / N; c = pose(seed, L, L / 12); ex = ExDisc(R, 0, c); r = disc('rigid', 0, seed, N, eig=False); out = []
    for q in ks:
        k = q * h * h; G = Grid(N, N, h, Disc(c, R), mode, np.sqrt(k)); plain_tables(G); H = visc(G) + mass(G, (G.sd == 1) / k)
        S = Saddle(G); v0 = G.diri(ex); v, lam = S.solve(H, -(H @ v0), -(G.B @ v0)); out.append(fluidforce(G, v + v0, lam, 'x') / (4 * np.pi) - 1)
    # reference for a permeable disc in the SAME box data: the solid disc of radius R - ell (first order in ell)
    return dict(case='limit', mode=mode, seed=seed, N=N, kh2=list(ks), rigid=r['errF'], F=out)
