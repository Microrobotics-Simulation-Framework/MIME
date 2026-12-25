"""Spring with relaxation (Oldroyd-B): start-up of channel flow against the exact answer; a disc with exact circular flow;
a disc in a closed stirred box at rising elasticity."""
import json, sys, numpy as np, scipy.linalg as sl
from porous import *
from laws import *


def startup_exact(y, H, t, rho, mus, etap, lam, g, nm=4001):
    """rho u_t = g + mus u_yy + tau_y, tau + lam tau_t = etap u_y, at rest at t = 0; sine modes, closed 2x2"""
    k = np.arange(1, nm, 2) * np.pi / H; gk = 4 / (np.arange(1, nm, 2) * np.pi) * g
    a, b, c, d = -mus * k * k / rho, -k / rho, etap * k / lam, -1 / lam + 0 * k          # u' = a u + b s + gk/rho ; s' = c u + d s
    ui = gk / ((mus + etap) * k * k); si = etap * k * ui
    m = (a + d) / 2; q = np.sqrt(((a - d) / 2) ** 2 + b * c + 0j)
    ch = (np.exp((m + q) * t) + np.exp((m - q) * t)) / 2; sh = np.where(np.abs(q) > 1e-12, (np.exp((m + q) * t) - np.exp((m - q) * t)) / 2 / np.where(np.abs(q) > 1e-12, q, 1), t * np.exp(m * t))
    u = (ui + ch * -ui + sh * ((a - m) * -ui + b * -si)).real
    return np.sin(np.outer(np.atleast_1d(y), k)) @ u


def startup(ny, dt, E=1.0, beta=0.1, T=6.0, g=8.0, wrong=None, way='points'):
    """way: 'points' (values kept at the points, not carried), 'oned' (the same, the field held parallel), 'up' (a value a cell, carried)"""
    """H = 1 (h = 1/ny), total viscosity 1, rho = 1, lam = E; reports the worst error over time over the largest speed"""
    lam = E; etap = 1 - beta; G = Grid(2, ny, 1 / ny, perx=True)
    po = Poly(etap / lam, lam); M = Model(G, 1.0, Newton(beta), None, po, f=g * (G.Vu.T @ G.w), wrong=wrong)
    v = np.zeros(M.nd); c = np.stack([1 + 0 * G.x, 0 * G.x, 1 + 0 * G.x]); n = int(round(T / dt)); up = None
    if way == 'up': G.faces(); M = Model(G, 1.0, Newton(beta), None, po, f=M.f, wrong=wrong); up = Upwind(G)
    row = np.arange(G.nn) // G.Wx; out = []; vv = []; df = []; mn = []; ns = []; pos = []
    for k in range(1, n + 1):
        vn = v
        if up: c = up(c, vn, dt)[:, G.pid] if k > 1 else c
        v = M.solve(vn, vn, dt, c, tol=1e-9)
        if way == 'oned': v = np.r_[(np.bincount(row, v[:G.nf]) / G.Wx)[row], 0 * v[G.nf:]]
        c1 = stretch([l @ v for l in G.L], dt, c, lam)[2]; vv.append(float(np.abs(G.Vv @ v).max() / np.abs(G.Vu @ v).max()))
        L = M.ledger(v, vn, dt, c, c1); df.append(abs(L['defect'])); ns.append(L['num_spring'] / (abs(L['work']) + 1e-300)); pos.append(lamin(c1).min()); c = c1 if not up else up.mean(c1)
        if k % max(1, n // 60) == 0:
            q = float(G.w @ (G.Vu @ v)) / (2 / ny); y, w = g01(40); ex = float(w @ startup_exact(y, 1.0, k * dt, 1.0, beta, etap, lam, g))
            out.append((k * dt, q, ex))
    o = np.array(out); ey = lambda y: g * y * (1 - y) / 2
    gd = g * (.5 - G.y); tt = np.exp(-T / lam)
    return dict(case='startup', way=way, cross=vv[::max(1, n // 12)], ny=ny, dt=dt, E=E, wrong=wrong, err=float(np.abs(o[:, 1] - o[:, 2]).max() / o[:, 2].max()), over=float(o[:, 2].max() / (g / 12)),
                errend=float(o[-1, 1] / o[-1, 2] - 1), defmax=max(df), defmin2=min(df[1:]), detect=float(np.mean(np.array(df[1:]) > 1e-6)), nummin=min(ns), nummax=max(ns), lammin=min(pos),
                trmax=float(trc(c).max()), eig=M.sad.eigs())


def couette(N, mode, dt=0.05, Wi=1.0, beta=0.2, T=12.0, seed=0, R=1.0, L=4.0):
    """fixed disc, fluid turning round it: u_th = r - R^2/r (rate 2 R^2/r^2, at the wall 2). lam = Wi/2; torque 4 pi R^2 exactly"""
    h = L / N; cc = pose(seed, L, L / 12); lam = Wi / 2; etap = 1 - beta
    def ue(x, y):
        X, Y = x - cc[0], y - cc[1]; q = 1 - R * R / np.maximum(X * X + Y * Y, 1e-12); q = np.where(q > 0, q, 0); return -Y * q, X * q
    def ce(x, y):
        X, Y = x - cc[0], y - cc[1]; r2 = X * X + Y * Y; s = lam * 2 * R * R / r2; r = np.sqrt(r2); C, S = X / r, Y / r
        tt, rt = 1 + 2 * s * s, s                    # c_rr = 1, c_rt = s, c_tt
        return np.stack([C * C - 2 * C * S * rt + S * S * tt, C * S - C * S * tt + (C * C - S * S) * rt, S * S + 2 * C * S * rt + C * C * tt])
    G = Grid(N, N, h, Disc(cc, R), 'rigid'); plain_tables(G); G.faces()
    po = Poly(etap / lam, lam); M = Model(G, 0.0, Newton(beta), None, po); v = G.diri(ue)
    up = Upwind(G); lb = LogBack(G) if mode == 'log' else None
    cf = ce(np.clip(G.fmid[:, 0], 0, L), G.fmid[:, 1]) if len(G.fmid) else None
    I = np.stack([1 + 0 * G.x, 0 * G.x, 1 + 0 * G.x]); c = I if mode == 'log' else up.mean(I); mn = 9.0
    vn = v; n = int(round(T / dt)); hist = []
    for k in range(n):
        if mode == 'log':
            cs = lb(c, vn, dt, ce) if k else c
        else:
            c = up(c, vn, dt, cf) if k else c; cs = c[:, G.pid]
        v = M.solve(vn, vn, dt, cs, tol=1e-9); Lv = [l @ v for l in G.L]; c1 = stretch(Lv, dt, cs, lam)[2]; mn = min(mn, float(lamin(c1).min()))
        P, _, _ = stretch(Lv, dt, cs, lam); Ge = po.G / (1 + dt / lam); t = G.chi('r'); nn, nf = G.nn, G.nf; vx, vy = t[:nn], t[nf:nf + nn]
        gx = [G.Lp[0] @ vx, G.Lp[1] @ vx, G.Lp[0] @ vy, G.Lp[1] @ vy]; pol = sum(gx[i] * Ge * (P[i] - (1, 0, 0, 1)[i]) for i in range(4))
        tq = fluidforce(G, v, M.lam, 'r', beta) - float(G.w @ pol)
        hist.append(tq); vn = v; c = c1 if mode == 'log' else up.mean(c1)
    cq = c if mode == 'log' else c[:, G.pid]; ex = ce(G.x, G.y); D = lambda z: np.sqrt((G.w * (z[0] ** 2 + 2 * z[1] ** 2 + z[2] ** 2)).sum())
    return dict(case='couette', N=N, mode=mode, dt=dt, Wi=Wi, seed=seed, torque=tq, errT=tq / (4 * np.pi) - 1, drift=hist[-1] / hist[-max(2, n // 6)] - 1, errc=float(D(cq - ex) / D(ex - I)), L2=relL2(G, v, ue),
                lammin=mn, lammin_exact=float(lamin(ex).min()), errc2=float(D(up.mean(cq)[:, G.pid] - up.mean(ex)[:, G.pid]) / D(ex - I)))


def cavity(N, mode, lam, F=20.0, dt=0.02, T=6.0, beta=0.1, seed=0, off=0.5, wrong=None, L=4.0, R=0.7):
    """closed box, fixed disc off the centre, a turning body force from rest, off at off*T"""
    h = L / N; cc = pose(seed, L, L / 6) + .35; etap = 1 - beta
    G = Grid(N, N, h, Disc(cc, R), 'rigid'); G.faces(); po = Poly(etap / lam, lam)
    f = F * (G.Vu.T @ (-G.w * (G.y - 2)) + G.Vv.T @ (G.w * (G.x - 2)))
    M = Model(G, 1.0, Newton(beta), None, po, f=f, wrong=wrong); up = Upwind(G); lb = LogBack(G) if mode == 'log' else None
    I = np.stack([1 + 0 * G.x, 0 * G.x, 1 + 0 * G.x]); c = I if mode == 'log' else up.mean(I); v = np.zeros(M.nd); n = int(round(T / dt))
    W = lambda z: float(G.w @ po.W(z)); r = dict(d=[], ns=[], nt=[], na=[], mn=[], tr=[], E=[], cfl=[], eig=[], row=[], um=[], dp=[], et=[]); scale = 0; a_ = dt / lam
    for k in range(n):
        vn = v
        if k == int(off * n):
            M.f = 0 * f
        if mode == 'log':
            W0 = W(c); cs = lb(c, vn, dt) if k else c
        else:
            W0 = float(up.V @ po.W(c)); c = up(c, vn, dt) if k else c; cs = c[:, G.pid]; r['cfl'].append(up.cfl if k else 0); r['row'].append(up.rowdef if k else 0)
        nt = W0 - W(cs); v = M.solve(vn, vn, dt, cs, tol=1e-9); c1 = stretch([l @ v for l in G.L], dt, cs, lam)[2]; T_ = M.ledger(v, vn, dt, cs, c1)
        if mode == 'log': na = 0.0; c = c1; W1 = W(c)
        else: cn = up.mean(c1); na = W(c1) - float(up.V @ po.W(cn)); c = cn; W1 = float(up.V @ po.W(c))
        # whole step: work = dKin + num + heats + (W1 - W0) + num_spring + num_transport + num_mean
        size = T_['heat_visc'] + T_['heat_relax'] + abs(T_['work']) + abs(T_['dKin']) + abs(W1 - W0)
        de = (T_['work'] - T_['dKin'] - T_['num_kin'] - T_['heat_visc'] - T_['heat_relax'] - (W1 - W0) - T_['num_spring'] - nt - na) / size
        scale = max(scale, size); r['dp'].append(abs(de) * size / scale)
        ke = lambda z: .5 * float(G.w @ ((G.Vu @ z) ** 2 + (G.Vv @ z) ** 2)); tr = lambda z: po.G / 2 * float(G.w @ (trc(z) - 2))
        # shown on paper: speed energy + G/2 (tr c - 2) after the step <= speed energy + that of the carried c over (1 + dt/lam), without load
        r['et'].append((ke(v) + tr(c1) - ke(vn) - tr(cs) / (1 + a_) - dt * float(M.f @ v)) / (ke(vn) + tr(cs) + 1e-300) if k else -1.0)
        r['d'].append(abs(de)); r['ns'].append(T_['num_spring'] / size); r['nt'].append(nt / size); r['na'].append(na / size); r['mn'].append(float(lamin(c1).min())); r['tr'].append(float(trc(c1).max()))
        E = W1 + .5 * float(G.w @ ((G.Vu @ v) ** 2 + (G.Vv @ v) ** 2)); r['E'].append(E); r['um'].append(float(np.hypot(G.Vu @ v, G.Vv @ v).max()))
        if k % max(1, n // 4) == 0: r['eig'].append(M.sad.eigs(0)[0])
        if not np.isfinite(E) or E > 1e12: break
    k0 = int(off * n); E = np.array(r['E']); up_ = np.diff(E[k0 - 1:]) if len(E) > k0 else np.array([0.0]); a = lambda s: np.array(r[s])
    rate = float(M.rate(v)[1].max())
    return dict(case='cavity', N=N, mode=mode, lam=lam, F=F, dt=dt, seed=seed, wrong=wrong, steps=len(E), etmax=float(a('et').max()), defpeak=float(a('dp').max()), defmax=float(a('d').max()), defmin2=float(a('d')[1:].min()), detect=float((a('d')[1:] > 1e-6).mean()),
                numspring=[float(a('ns').min()), float(a('ns').max())], numtrans=[float(a('nt').min()), float(a('nt').max())], nummean=[float(a('na').min()), float(a('na').max())],
                lammin=float(a('mn').min()), trmax=float(a('tr').max()), Emax=float(E.max()), Eend=float(E[-1]), rise=float(up_.max() / E.max()), eig=r['eig'], cfl=float(max(r['cfl'] or [0])), row=float(max(r['row'] or [0])),
                umax=float(a('um').max()), Emid=float(E[k0 - 1]) if len(E) >= k0 else None, steady=float(E[k0 - 1] / E[int(k0 * .8)] - 1) if len(E) >= k0 else None)
