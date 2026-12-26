"""Cases, own draw. make(family, number) -> net, start places, start rates, long step, number of long steps"""
import numpy as np
from tr import *
SEED = 90417
def ladder(t, nb, L=1., E=1., rib=1.):
    x = np.linspace(0, L, nb+1); X = np.concatenate([np.stack([x, 0*x - t/2], 1), np.stack([x, 0*x + t/2], 1)]); n = nb+1; B = []; EA = []
    for i in range(nb): B += [[i, i+1], [n+i, n+i+1], [i, n+i+1], [n+i, i+1]]; EA += [E*t/2, E*t/2, rib*E*t/2, rib*E*t/2]
    for i in range(n): B.append([i, n+i]); EA.append(rib*E*t/2)
    m = np.full(2*n, t*L/nb/2); m[[0, nb, n, 2*nb+1]] /= 2; return X, B, np.array(EA), m
def cloud(r, n, d, k=3, reach=2):
    "braced lattice, places shaken"
    sh = [(4, 3), (5, 2), (3, 3)][k % 3] if d == 2 else [(3, 2, 2), (2, 2, 3), (4, 2, 2)][k % 3]; I = np.stack(np.meshgrid(*[np.arange(a) for a in sh], indexing='ij'), -1).reshape(-1, d); X = (I + r.uniform(-.15, .15, I.shape))/max(sh); B = [[i, j] for i in range(len(I)) for j in range(i+1, len(I)) if abs(I[i] - I[j]).max() == 1 and abs(I[i] - I[j]).sum() <= 2]; return X, B, I
def slow(S, x): l, V = S.waves(x); return l[l > 1e-4*l.max()].min(), l, V
def make(fam, k):
    r = np.random.default_rng([SEED, ord(fam), k]); U = r.uniform; N = 6; c = 0.; w = None; info = {}
    if fam == 'V':          # shallow domes and arches kicked towards their other shape
        kind = k % 4; H = U(.08, .3)
        if kind == 0: X = np.array([[-.5, 0], [0, H], [.5, 0]]); B = [[0, 1], [1, 2]]; fx = [1, 0, 1]
        elif kind == 1: a = 2*np.pi*np.arange(5)/5; X = np.r_[np.c_[np.cos(a), np.sin(a), 0*a]/2, [[0, 0, H]]]; B = [[i, 5] for i in range(5)]; fx = [1]*5 + [0]
        elif kind == 2: a = 2*np.pi*np.arange(6)/6; X = np.r_[np.c_[np.cos(a), np.sin(a), 0*a]/2, np.c_[np.cos(a+.52)*.25, np.sin(a+.52)*.25, 0*a+.72*H], [[0, 0, H]]]; B = [[i, 6+i] for i in range(6)] + [[(i+1) % 6, 6+i] for i in range(6)] + [[6+i, 6+(i+1) % 6] for i in range(6)] + [[6+i, 12] for i in range(6)]; fx = [1]*6 + [0]*7
        else: X, B, EA, m = ladder(.05, 10); X = X + np.stack([0*X[:, 0], H*np.sin(np.pi*X[:, 0])], 1); fx = [i in (0, 10, 11, 21) and i < 11 for i in range(22)]
        d = X.shape[1]
        if kind < 3: EA = np.full(len(B), 1.); m = np.full(len(X), .1)
        S = Net(X, B, EA, m, fx, c=0); w1, l, V = slow(S, S.X); S.c = U(0, .5)*w1; v = 0*S.X; v[:, -1] = -U(.5, 3)*w1*H*(X[:, -1]/X[:, -1].max()); v += .05*w1*H*r.standard_normal(X.shape); return S, S.X, v, 10**U(-.7, .6)*2*np.pi/w1, N, info
    if fam == 'Q':          # quiet thin strips at very long steps, a small shake in the slowest wave or in all of them
        t = [.05, .02, .01][k % 3]; X, B, EA, m = ladder(t, 8); S = Net(X, B, EA, m, X[:, 0] < 1e-9); w1, l, V = slow(S, S.X); a = r.standard_normal(len(l))*(np.arange(len(l)) < 1 if k // 9 % 2 == 0 else 1); q = V/abs(V).max(0) @ a; v = q.reshape(X.shape); v *= .01*t*w1/abs(v).max(); return S, S.X, v, [1, 10, 100][k // 3 % 3]*U(.7, 1.4)*2*np.pi/w1, 5, dict(t=t, all=k // 9 % 2)
    if fam in 'BU':
        t = [.05, .02, .01][k % 3] if fam == 'U' else [.1, .05, .02][k % 3]; nb = [8, 12][k // 3 % 2]; X, B, EA, m = ladder(t, nb); fx = X[:, 0] < 1e-9; n = nb+1; S = Net(X, B, EA, m, fx); w1, l, V = slow(S, S.X); e = [nb, n+nb]; ld = 0*S.X
        if fam == 'U': tip = np.zeros(X.size); tip[[2*nb+1, 2*(n+nb)+1]] = .5; K = S.KH(S.X)[1]; f = S.free; u = np.zeros(X.size); u[f] = np.linalg.solve(K[np.ix_(f, f)], tip[f]); ld[e, 1] = U(.05, .6)*.5/(tip @ u); S.load = ld.ravel(); info = dict(t=t); return S, S.X, 0*S.X, U(.05, .5)*2*np.pi/w1, N, info
        P = (np.pi/2)**2*t**3/4*10**U(.1, .8); ld[e, 0] = -P/2; S.load = ld.ravel(); x = S.rest(S.X, S.load); l, V = S.waves(x); j = l.argmin(); s = -l[j]; a = 10**U(-9, -3); q = V[:, j].reshape(X.shape); return S, x + a*t*q/abs(q).max(), 0*x, 10**U(.3, 1.4)/s, 4, dict(grow=s, flaw=a)
    if fam in 'XLYFCP':     # X mixed stiffness, L load comes at a later step, F free turning, C hard pressed, P short push inside a step, Y load on the stiff part only
        d = 2 + k % 2; X, B, I = cloud(r, 0, d, k); EA = np.full(len(B), 1.); q = X - X.mean(0)
        if fam in 'XY': half = I[:, 0] >= I[:, 0].max()/2; st = np.array([half[a] and half[b] for a, b in B]); EA = np.where(st, 10**(6*U()), 1.); info = dict(ratio=EA.max())
        m = np.full(len(X), 1/len(X)); fx = (I[:, 0] == 0) if fam != 'F' else np.zeros(len(X), bool); S = Net(X, B, EA, m, fx); w1, l, V = slow(S, S.X); info['spread'] = float(l.max()/w1); ld = 0*X; e = I[:, 0] == I[:, 0].max(); a = U(-1, 1, d); a /= np.linalg.norm(a); S.c = U(0, .3)*w1*(k % 3 > 0); h = U(.05, 1.)*2*np.pi/w1; v = 0*S.X
        if fam == 'F':
            om = U(.1, .6)*w1; W = np.zeros((d, d)); W[0, 1] = om; W[1, 0] = -om
            if d == 3: W[0, 2] = .4*om; W[2, 0] = -.4*om
            v = q @ W*1. + U(.1, .5)*w1*.3*q*np.array([1, -1, .5][:d]); S.c = 0.; return S, S.X, v, h, 12, info
        amp = dict(X=U(.02, .3), Y=U(.02, .3), L=U(.05, .4), C=U(.5, 3.), P=U(.05, .4))[fam]
        if fam == 'C': a = np.eye(d)[0]*-1. + .1*a
        ld[e] = amp*a/e.sum(); S.load = ld.ravel()
        if fam == 'L': h2 = 2*h; S.when = lambda t: 1.*(t >= h2*(1 - 1e-12))
        if fam == 'P': t0 = h*(U(.55, .7) + r.integers(0, 3)); wd = U(.02, .12)*h; S.load = S.load*min(20, h/wd); S.when = lambda t: 1.*((t >= t0) & (t < t0 + wd)); info.update(t0=t0/h, wd=wd/h)
        return S, S.X, v, h, N, info
    if fam in 'JZ':         # stiff links joined at corners without mass; J the load acts on the nodes with mass, Z on the corner itself
        n = 4; X = []; B = []; m = []; EA = []; y = U(-.12, .12, 5); g = 10**U(1, 5); at = np.array([0., 0.])
        X.append([0, 0]); m.append(0.)
        for i in range(n): b = len(X); X += [[(i+.5)/n, y[i]*.5 + .08], [(i+.5)/n, y[i]*.5 - .08], [(i+1)/n, y[i+1]*.4]]; m += [.1, .1, 0.]; B += [[b-1, b], [b-1, b+1], [b, b+1], [b, b+2], [b+1, b+2]]; EA += [g]*5
        for i in range(1, n): B.append([3*i-1, 3*i+1]) if i % 2 else B.append([3*i-2, 3*i+2]); EA.append(1.)      # soft ties across the corners
        m[-1] = .1; X = np.array(X, float); fx = [True] + [False]*(len(X)-1); fx[-1] = k % 4 < 2; S = Net(X, B, EA, m, fx); w1, l, V = slow(S, S.X); ld = 0*S.X; j = [i for i in range(len(X)) if (m[i] == 0) == (fam == 'Z') and not fx[i]]; ld[r.choice(j, 2, False)] = U(-.02, .02, (2, 2)); S.load = ld.ravel(); S.c = U(0, .5)*w1; return S, S.X, 0*S.X, U(.05, .8)*2*np.pi/w1, N, dict(g=g, spread=float(l.max()/w1))
    if fam in 'WR':         # wall below: W dropped, R at rest on it and then pushed sideways or lifted a little
        d = 2 + k % 2; X, B, I = cloud(r, 0, d, k); X[:, -1] += -X[:, -1].min(); w0 = 10**U(-6, -2); m = np.full(len(X), 1/len(X)); g = 10**U(-2, -.3); X[:, -1] += np.sqrt(w0*3/g) if fam == 'R' else U(.02, .3); S = Net(X, B, 1., m, np.zeros(len(X), bool), w=np.full(len(X), w0/len(X)))
        ld = 0*X; ld[:, -1] = -g/len(X); S.load = ld.ravel(); fr = Net(X, B, 1., m, np.zeros(len(X), bool)); w1, l, V = slow(fr, S.X); S.c = U(0, .3)*w1; h = U(.05, 1.)*2*np.pi/w1; x = S.X; v = 0*x
        if fam == 'W': v[:, -1] = -U(0, 1.)*np.sqrt(2*g*.3); v[:, 0] = U(-.2, .2)
        else:
            o = St(S, x, v, 0); y, u = x, v; S.c = 3*w1
            for i in range(12): ok, z, u = radau(y, u.ravel()*0, 8/w1, 40, S.B, S.il, S.K, S.w, S.m, S.c, np.broadcast_to(S.load, (40, 3, S.load.size)).copy(), S.free, RC, RI, RI2, S.size); y = z.reshape(x.shape)
            x = y; S.c = U(0, .3)*w1; ld = ld.copy(); ld[0, 0] += g*U(0, .5)*(k % 3 > 0); ld[-1, -1] += g*U(0, .3)*(k % 3 > 1); S.load = ld.ravel()
        l = S.waves(x)[0]; info = dict(w0=w0, g=g, spread=float(l.max()/w1)); return S, x, v, h, N, info
N_ = dict(V=32, B=24, U=18, X=24, Y=16, L=16, F=16, C=16, J=16, Z=12, W=20, R=20, P=16)
