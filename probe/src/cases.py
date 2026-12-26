"""Cases by family and number, own draw. build(name) -> body, start rate, long step h0, number of long steps, (index of long step, load) or None, size used as unit of accuracy"""
import numpy as np
from px import *
EY = 4*2.5/3.5; SEED = 4242
def pose(L, t, nx, a, at, corner, ny=1):
    X, T = grid(L, t, nx, ny); X = X - np.array([0, corner*t/2]); c, s = np.cos(a), np.sin(a); R = np.array([[c, -s], [s, c]]); return X @ R.T + at, T, lambda k: R @ np.array([L, (k - corner)*t/2]) + at
def near(S, p): return int(np.argmin(((S.X - p)**2).sum(1)))
def ends(S, L): e = S.X[:, 0] > L-1e-9; w = np.where(np.flatnonzero(e) < S.nc, 1/6, 2/3); return e, w/w.sum()
def clamp(S): S.fix[np.flatnonzero(np.repeat(S.X[:, 0] < 1e-9, 2))] = True
def strip(t, nx=10, **k): X, T = grid(1, t, nx, 1); S = Body(X, T, 1., 1.5, 1., **k); clamp(S); return S
def build(name):
    fam, k = name[0], int(name[1:]); r = np.random.default_rng([SEED, ord(fam), k]); U = r.uniform; ev = None; n = 8
    if fam in 'JKC':        # three strips hinged at corners; K, C: middle one 1e2..1e6 times stiffer; C: last nearly volume keeping and light
        L, t = .5, [.1, .04][k % 2]; nx = 4; b = U(.2, .9, 3); A, Ta, e = pose(L, t, nx, -b[0]/2, np.zeros(2), 1); B, Tb, e2 = pose(L, t, nx, b[1]/2, e(1), 1); C, Tc, e3 = pose(L, t, nx, -b[2]/2, e2(-1), -1)
        X, T, tag = join([(A, Ta), (B, Tb), (C, Tc)]); G = np.where(tag == 1, 1. if fam == 'J' else 10**U(2, 6), 1.); lam = 1.5*G; rho = np.ones(len(T))
        if fam == 'C': lam = np.where(tag == 2, 1e3, lam); rho[tag == 2] = 1e-2
        S = Body(X, T, G, lam, rho); i = near(S, np.zeros(2)); S.fix[[2*i, 2*i+1]] = True; j = near(S, e3(1)); v = 0*S.X
        if k % 4 < 2: S.fix[[2*j, 2*j+1]] = True; V = U(.1, .6)*(1 if t > .05 else .5); S.ub[2*j] = -V; v[:, 0] = -V*S.X[:, 0]/S.X[j, 0]; h = .5/V/n*U(.6, 1.5)
        else: S.load[2*j] = -U(.02, .1)*t*(t/.1); h = U(.4, 2.)
        return S, v, h, n, ev, 1.5
    if fam in 'TNEQ':       # clamped strip under an end load: T over buckling, N within a tenth of it, E over it and at rest with a tiny flaw, Q quiet under it
        t = [.05, .02, .1][k % 3]; S = strip(t); Pc = np.pi**2*EY*t**3/12/4; w1 = 3.516*np.sqrt(EY*t*t/12)
        R = dict(T=10**U(.2, 1.7), N=U(.9, 1.1), E=10**U(.1, .8), Q=U(.3, .95))[fam]; e, w = ends(S, 1); S.load[0::2][e] = -R*Pc*w; S.press = R*Pc/t/EY; s = w1*np.sqrt(abs(R-1)); amp = dict(T=1e-2, N=1e-2, E=10**U(-7, -3), Q=1e-2)[fam]*t
        h = dict(T=U(1, 4)/s, N=U(.3, 3)*2*np.pi/w1, E=10**U(.7, 1.3)/s, Q=[1, 10, 100][k//3 % 3]*2*np.pi/w1)[fam]; S.info = dict(R=R, hs=h*s, amp=amp); return S, np.stack([0*S.X[:, 0], amp*w1*S.X[:, 0]**2], 1), h, dict(T=8, N=6, E=4, Q=5)[fam], ev, 1.
    if fam == 'H':          # strip 1/20 bent to an arc and let go from rest; long step .7 to 1.1 of its slowest wave
        S = strip(.05); w1 = 3.516*np.sqrt(EY*.05**2/12); a = [.1, .2, .4][k % 3]; f = .7 + .4*(k//3)/19; S.start = lambda X: np.stack([(1/a - X[:, 1])*np.sin(a*X[:, 0]), 1/a - (1/a - X[:, 1])*np.cos(a*X[:, 0])], 1); S.info = dict(bend=a, wave=f); return S, 0*S.X, f*2*np.pi/w1, 1, ev, 1.
    if fam == 'U':          # thin strips 1/50, 1/100 bent by a side load that arrives at once
        t = [.02, .01][k % 2]; S = strip(t); e, w = ends(S, 1); w1 = 3.516*np.sqrt(EY*t*t/12); ld = 0*S.load; ld[1::2][e] = U(.05, .6)*3*EY*t**3/12*w; S.info = {}; return S, 0*S.X, U(.05, .5)*2*np.pi/w1, n, (int(k % 3 == 0), ld), 1.
    if fam in 'AB':         # flat arch hinged at both ends, kicked towards its other shape, with drag; B: kick near the edge of snapping
        t, H = [(.03, .09), (.03, .13), (.05, .15), (.02, .07)][k % 4]; X, T = grid(1, t, 12, 1); X = X + np.stack([0*X[:, 0], H*np.sin(np.pi*X[:, 0])], 1); w0 = np.pi**2*np.sqrt(EY*t*t/12)
        S = Body(X, T, 1., 1.5, 1., U(.3, 2)*w0*.3)
        for p in ([0, 0], [1, 0]): i = near(S, np.array(p)); S.fix[[2*i, 2*i+1]] = True
        V = (U(.6, 2.) if fam == 'B' else U(1., 5.))*2.2*w0*H; v = np.stack([0*S.X[:, 0], -V*(np.sin(np.pi*S.X[:, 0]) + U(-.3, .3)*np.sin(2*np.pi*S.X[:, 0]))], 1); S.info = dict(V=V/w0/H); S.mid = near(S, np.array([.5, H])); return S, v, 10**U(-1, .6)*2/w0, 12, ev, 1.
    X, T = grid(1, .5, 4, 2); c = X[T].mean(1); G = np.ones(len(T)); lam = 1.5*G; rho = np.ones(len(T)); drag = wall = 0.; h = U(.06, .4); v0 = U(.6, 3.)
    if fam == 'M': m = [c[:, 1] > 0, c[:, 0] > .5, abs(c[:, 0] - .5) < .25][k % 3]; G = np.where(m, 10**U(1, 6), 1.); lam = 1.5*G
    if fam == 'I': lam = 10**U(2, 4)*G
    if fam == 'D': rho = rho*10**U(-3, -1); drag = 10**U(-.5, 1.)
    if fam == 'L': rho = np.where(c[:, 0] > .5, 10**U(-4, -1), 1.)
    if fam == 'W': wall = 10**U(-3, -1.5); X = X + [0, .25 + .1]
    S = Body(X, T, G, lam, rho, drag, wall); r3 = U(-.5, .5, 3); q = S.X - S.X.mean(0); v = v0*np.stack([-q[:, 0]*(1 + r3[0]*q[:, 1]), r3[1]*q[:, 1] + r3[2]*q[:, 0]**2], 1)
    if fam == 'I': v = v0*.7*np.stack([-(S.X[:, 0]-.5), S.X[:, 1]], 1); v[:, 1] += U(-.5, .5)*(S.X[:, 0]-.5)
    if fam == 'W': a = U(-.6, .6); v = np.stack([-a*(S.X[:, 1]-.35), -v0/2 + a*(S.X[:, 0]-.5)], 1)
    if fam in 'SDL': clamp(S); e, w = ends(S, 1); ld = 0*S.load; ld[0::2][e] = -U(.2, 1.5)*(1.5 if fam == 'S' else .5)*w; ld[1::2][e] = U(-.2, .2)*w; v = 0*v; ev = (2 if fam == 'S' and k % 2 else 0, ld)
    if fam == 'G':          # long free run: spinning, stretched block
        v = U(.2, .8)*np.stack([-q[:, 1]*3, q[:, 0]*3], 1) + U(.2, .6)*np.stack([q[:, 0], -q[:, 1]], 1); n = 150; h = U(.1, .5)
    return S, v, h, n, ev, 1.
FAM = dict(J=10, K=8, C=4, T=10, N=8, E=10, Q=9, U=6, M=9, I=8, D=5, L=6, W=10, S=10)
ALL = [f + str(i) for f, n in FAM.items() for i in range(n)]
