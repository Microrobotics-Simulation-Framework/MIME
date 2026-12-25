"""Viscosity that depends on the rate: channel, a disc in circular flow (exact torque), a disc in a closed stirred box."""
import numpy as np
from porous import *
from laws import *
from scipy.optimize import brentq


def law_of(d):
    return Carreau(1.0, d.get('muinf', 0.0), d.get('lam', 1.0), d['n']) if d['law'] == 'carreau' else Power(d['n'], 1.0, d.get('dl', 0.0))


def passes(h, tol): return next((i + 1 for i, q in enumerate(h) if q < tol), None)


def channel(ny, how, g=1.0, itmax=200, **d):
    """0 < y < 1, two walls, force g; exact by the stress line tau = g |1/2 - y|"""
    law = law_of(d); G = Grid(2, ny, 1 / ny, perx=True, ng=6)
    y, w = np.polynomial.legendre.leggauss(200); s = (y + 1) / 4; w = w / 4             # distance from the middle, 0..1/2
    if d['law'] == 'power': rate = lambda t: t ** (1 / d['n'])
    else: rate = np.vectorize(lambda t: brentq(lambda q: law.mus(q) * q - t, 0, 1e12 * (1 + t), xtol=1e-300, rtol=1e-14) if t > 0 else 0.0)
    ex = 2 * float(w @ (s * rate(g * s)))            # flux = 2 int_0^1/2 s gammadot ds
    M = Model(G, 0.0, law, f=g * (G.Vu.T @ G.w)); v0 = Model(G, 0.0, Newton(1.0), f=M.f).solve(np.zeros(M.nd), None, 1.0)
    if d['law'] == 'power': v0 = v0 * ex / (float(G.w @ (G.Vu @ v0)) / (2 / ny)) if d.get('scale', 1) else v0
    v = dual(M, v0, itmax) if how == 'dual' else M.solve(v0, None, 1.0, how=how, itmax=itmax); q = float(G.w @ (G.Vu @ v)) / (2 / ny)
    e, gd = M.rate(v)
    return dict(case='channel', ny=ny, how=how, g=g, **d, Q=ex, err=q / ex - 1, p8=passes(M.hist, 1e-8), its=len(M.hist), last=M.hist[-1], halv=M.nls, eig=M.sad.eigs(), hist=M.hist[:40], rmin=float(gd.min()), rmax=float(gd.max()))


def spin(N, how, n, seed=0, dl=0.0, R=1.0, L=4.0, itmax=200, law='power'):
    """power law round a disc at rest: u_th = r - R^(2/n) r^(1-2/n), rate (2/n)(R/r)^(2/n), torque 2 pi R^2 (2/n)^n"""
    cc = pose(seed, L, L / 12); G = Grid(N, N, L / N, Disc(cc, R), 'rigid', ng=6, nc=10); plain_tables(G)
    def ue(x, y):
        X, Y = x - cc[0], y - cc[1]; r = np.maximum(np.hypot(X, Y), R); q = 1 - (R / r) ** (2 / n); return -Y * q, X * q
    lw = Power(n, 1.0, dl); M0 = Model(G, 0.0, Newton(1.0)); v0 = M0.solve(G.diri(ue), None, 1.0); M = Model(G, 0.0, lw)
    v = dual(M, v0, itmax) if how == 'dual' else M.solve(v0, None, 1.0, how=how, itmax=itmax); T = fluidforce(G, v, M.lam, 'r', lw.mus(M.rate(v)[1])); Te = 2 * np.pi * R * R * (2 / n) ** n
    return dict(case='spin', N=N, how=how, n=n, seed=seed, dl=dl, err=T / Te - 1, L2=relL2(G, v, ue), p8=passes(M.hist, 1e-8), its=len(M.hist), last=M.hist[-1], halv=M.nls, eig=M.sad.eigs(0), hist=M.hist[:60])


def stir(N, how, F, seed=0, itmax=200, R=0.7, L=4.0, **d):
    """steady, closed box, fixed disc off the centre, turning force of size F"""
    cc = pose(seed, L, L / 6) + .35; G = Grid(N, N, L / N, Disc(cc, R), 'rigid', ng=6)
    f = F * (G.Vu.T @ (-G.w * (G.y - 2)) + G.Vv.T @ (G.w * (G.x - 2)))
    vN = Model(G, 0.0, Newton(1.0), f=f).solve(np.zeros(2 * G.nf), None, 1.0); M = Model(G, 0.0, law_of(d), f=f); v = dual(M, vN, itmax) if how == 'dual' else M.solve(vN, None, 1.0, how=how, itmax=itmax)
    e, gd = M.rate(v); mu = M.law.mus(gd); KN = visc(G); z = v - vN; P = float(f @ v)
    return dict(case='stir', N=N, how=how, F=F, seed=seed, **d, power=P, diffN=float(np.sqrt(z @ (KN @ z) / (vN @ (KN @ vN)))), p8=passes(M.hist, 1e-8), its=len(M.hist), last=M.hist[-1], halv=M.nls,
                rmin=float(gd.min()), rmax=float(gd.max()), contrast=float(mu.max() / mu.min()), eig=M.sad.eigs(0), hist=M.hist[:60], bal=float(G.w @ (mu * gd ** 2)) / P - 1)


def march(N, F, dt, steps, seed=0, wrong=None, how='newton', R=0.7, L=4.0, itmax=200, **d):
    """in time, density 1, from rest, force off after half the steps: the ledger"""
    cc = pose(seed, L, L / 6) + .35; G = Grid(N, N, L / N, Disc(cc, R), 'rigid', ng=6)
    f = F * (G.Vu.T @ (-G.w * (G.y - 2)) + G.Vv.T @ (G.w * (G.x - 2))); M = Model(G, 1.0, law_of(d), f=f, wrong=wrong)
    dp = []; v = np.zeros(M.nd); df, d2, it, ei, E, ms = [], [], [], [], [], []; sc = 0.0
    g0 = Model(G, 1.0, Newton(1.0), f=f).solve(v, v, dt)
    for k in range(steps):
        vn = v
        if k == steps // 2: M.f = 0 * f
        v = dual(M, g0 if k == 0 else vn, itmax, 1e-11, vn, dt) if how == 'dual' else M.solve(g0 if k == 0 else vn, vn, dt, how=how, itmax=itmax); T = M.ledger(v, vn, dt); sz = sum(abs(T[q]) for q in ('work', 'dKin', 'num_kin', 'heat_visc')); sc = max(sc, sz); dp.append(abs(T['defect']) * sz / sc); df.append(abs(T['defect'])); d2.append(abs(T['defect_two_phi'])); it.append(len(M.hist)); E.append(.5 * float(v @ (M.M @ v))); ms.append(M.hist[-1])
        if k % max(1, steps // 4) == 0: ei.append(M.sad.eigs(0)[0])
    a = np.array(df)
    return dict(case='march', N=N, F=F, dt=dt, seed=seed, wrong=wrong, how=how, **d, defmax=float(a.max()), defpeak=max(dp), defmin2=float(a[1:].min()), detect=float((a[1:] > 1e-6).mean()), twophi=[float(min(d2)), float(max(d2))], passes=it, lastmax=max(ms), eig=ei, E=E[::max(1, steps // 10)], Eend=E[-1])
