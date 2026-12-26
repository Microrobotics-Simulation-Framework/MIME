"""Fresh cases by family and seed. build(name) -> body, start rate, first step, end time, event (time, load) or None"""
import numpy as np
from px import *
def pose(L, t, nx, a, at, corner, ny=1):
    X, T = grid(L, t, nx, ny); X = X - np.array([0, corner*t/2]); c, s = np.cos(a), np.sin(a); R = np.array([[c, -s], [s, c]]); return X @ R.T + at, T, lambda k: R @ np.array([L, (k - corner)*t/2]) + at
def near(S, p): return int(np.argmin(((S.X - p)**2).sum(1)))
def crushv(X, v, r):
    c = X - X.mean(0); return v*np.stack([-c[:, 0]*(1 + r[0]*c[:, 1]), r[1]*c[:, 1] + r[2]*c[:, 0]**2], 1)
def build(name):
    fam, k = name[0], int(name[1:]); r = np.random.default_rng([777, ord(fam), k]); U = r.uniform; ev = None
    if fam in 'JK':          # three strips hinged at corners, first held at a point; K: alternate strips 1e4 times stiffer
        L, t = .5, [.1, .025][k % 2]; nx = 4 if t > .05 else 5; b = U(.3, .8, 3); A, Ta, e = pose(L, t, nx, -b[0]/2, np.zeros(2), 1); B, Tb, e2 = pose(L, t, nx, b[1]/2, e(1), 1); C, Tc, e3 = pose(L, t, nx, -b[2]/2, e2(-1), -1)
        X, T, tag = join([(A, Ta), (B, Tb), (C, Tc)]); G = np.where(tag == 1, 1e4 if fam == 'K' else 1., 1.); S = Body(X, T, G, 1.5*G, 1.); i = near(S, np.zeros(2)); S.fix[[2*i, 2*i+1]] = True; j = near(S, e3(1)); v = 0*S.X
        if k % 4 < 2: S.fix[[2*j, 2*j+1]] = True; V = U(.1, .5)*(1 if t > .05 else .4); S.ub[2*j] = -V; v[:, 0] = -V*S.X[:, 0]/S.X[j, 0]; h = .08*t/.1/V*U(1, 2); T_ = .5/V
        else: S.load[2*j] = -U(.02, .1)*t*(t/.1); h = U(.4, 1.2); T_ = 12*h
        return S, v, h, min(T_, 14*h), ev
    if fam == 'C':          # hinged strips: soft, 1e4 stiffer, and bulk/shear 1e3 at density 1e-3; driven
        L = .5; b = U(.3, .8, 3); A, Ta, e = pose(L, .1, 4, -b[0]/2, np.zeros(2), 1); B, Tb, e2 = pose(L, .05, 5, b[1]/2, e(1), 1); C, Tc, e3 = pose(L, .1, 4, -b[2]/2, e2(-1), -1); X, T, tag = join([(A, Ta), (B, Tb), (C, Tc)]); G = np.array([1., 1e4, 1.])[tag]; S = Body(X, T, G, G*np.array([1.5, 1.5, 1e3])[tag], np.array([1, 1, 1e-3])[tag]); i = near(S, np.zeros(2)); S.fix[[2*i, 2*i+1]] = True; j = near(S, e3(1)); S.fix[[2*j, 2*j+1]] = True; V = U(.1, .5); S.ub[2*j] = -V; v = 0*S.X; v[:, 0] = -V*S.X[:, 0]/S.X[j, 0]; h = .08/V*U(1, 2); return S, v, h, .5/V, ev
    if fam == 'Q':          # quiet strip, clamped, at rest under an end load below its buckling load; steps of 1 and 10 of its slowest wave
        t, R = [(.05, .5), (.05, .8), (.02, .5), (.02, .8), (.01, .5), (.01, .8), (.02, .3), (.01, .95)][k]; X, T = grid(1, t, 10, 1); S = Body(X, T, 1., 1.5, 1.); Ey = 4*2.5/3.5; Pc = np.pi**2*Ey*t**3/12/4; S.fix[np.flatnonzero(np.repeat(S.X[:, 0] < 1e-9, 2))] = True; e = S.X[:, 0] > 1-1e-9; S.load[0::2][e] = -R*Pc*np.where(np.flatnonzero(e) < S.nc, 1/6, 2/3); S.R = R; S.press = R*Pc/t/Ey
        S.wave = 2*np.pi/(3.516*np.sqrt(Ey*t*t/12)); return S, np.stack([0*S.X[:, 0], 1e-3*t*S.X[:, 0]**2], 1), S.wave, 6*S.wave, ev
    if fam == 'T':          # strip 1/20, clamped, end load over the buckling load
        X, T = grid(1, .05, 10, 1); S = Body(X, T, 1., 1.5, 1.); Ey = 4*2.5/3.5; Pc = np.pi**2*Ey*.05**3/12/4; R = [.5, .8, 3., 10., 30., 60., .3, 1.5][k % 8]; S.fix[np.flatnonzero(np.repeat(S.X[:, 0] < 1e-9, 2))] = True; e = S.X[:, 0] > 1-1e-9; S.load[0::2][e] = -R*Pc*np.where(np.flatnonzero(e) < S.nc, 1/6, 2/3); S.R = R
        v = np.stack([0*S.X[:, 0], 1e-3*S.X[:, 0]**2], 1); h = [20, 20, 6, 3, 2, 1.5, 40, 8][k % 8]*U(.7, 1.3); S.press = R*Pc/.05/Ey; return S, v, h, 14*h, ev
    X, T = grid(1, .5, 4, 2); c = X[T].mean(1); G = np.ones(len(T)); lam = 1.5*G; rho = np.ones(len(T)); drag = wall = 0.; h = U(.08, .3); v0 = U(1, 3.)
    if fam == 'M': m = c[:, 0] > .5 if k % 2 else c[:, 1] > 0; G = np.where(m, [1e2, 1e4, 1e6][k % 3], 1.); lam = 1.5*G
    if fam == 'I': lam = [1e2, 1e3, 1e4][k % 3]*G
    if fam == 'D': rho = rho*[1e-2, 1e-4][k % 2]; drag = 10**U(-.5, 1.)
    if fam == 'L': rho = np.where(c[:, 0] > .5, [1e-2, 1e-4, 1e-6, 1e-8][k % 4], 1.)
    if fam == 'W': wall = 10**U(-3, -1.5); X = X + [0, .25 + .1]
    S = Body(X, T, G, lam, rho, drag, wall); r3 = U(-.5, .5, 3)
    v = crushv(S.X, v0, r3)
    if fam == 'I': v = v0*.7*np.stack([-(S.X[:, 0]-.5), S.X[:, 1]], 1); v[:, 1] += U(-.5, .5)*(S.X[:, 0]-.5)
    if fam == 'W': a = U(-.4, .4); v = np.stack([-a*(S.X[:, 1]-.35), -v0 + a*(S.X[:, 0]-.5)], 1)
    if fam in 'SDL':
        S.fix[np.flatnonzero(np.repeat(S.X[:, 0] < 1e-9, 2))] = True; e = S.X[:, 0] > 1-1e-9; w = np.where(np.flatnonzero(e) < S.nc, 1/6, 2/3); w = w/w.sum(); ld = 0*S.load; ld[0::2][e] = -U(.2, 1.)*(1.5 if fam == 'S' else .5)*w; ld[1::2][e] = U(-.1, .1)*w; v = 0*v
        ev = (3*h if fam == 'S' else 0., ld)
        if fam == 'S': v = .05*np.stack([0*S.X[:, 0], S.X[:, 0]**2], 1)
        if k % 2 and fam == 'S': ld *= 3
    return S, v, h, 12*h, ev
FAM = dict(J=8, K=8, T=8, M=9, I=9, D=8, L=8, W=8, S=8, C=6, Q=8)
ALL = [f + str(i) for f, n in FAM.items() for i in range(n)]
