"""Equilibrium of the disc's mesh alone (every node free) under a body force, on the closing-gap law: python ref.py OUT.json key=value ..."""
import numpy as np, scipy.sparse as sp, json, sys, time
import law as La, carry as Ca
from solve import Fac
DEF = dict(R=1., G=1., nu=.3, bR=.1, sig=.01, p0r=10., Hb=.02, grow=.15, Hmax=.12, half=1.6, g0=3., mode='law', nq=6, tie=1e-5)
def params(o):
    Es = 2 * o['G'] / (1 - o['nu']); b = o['bR'] * o['R']; P = np.pi * b * b * Es / (4 * o['R']); pm = 2 * P / (np.pi * b); dep = b * b / (2 * o['R']); s = o['sig'] * dep; p0 = o['p0r'] * pm; return b, P, pm, dep, s, p0
def body(o):
    b, P, pm, dep, s, p0 = params(o); X, T, loop, E = La.graded_disc(o['R'], o['Hb'] * b, o['half'] * b, o['grow'], o['Hmax'] * o['R']); lam = 2 * o['G'] * o['nu'] / (1 - 2 * o['nu']); B = Ca.Body(X, T, [loop], np.zeros(T.shape), o['G'], lam, 1., None, 0.); return B, E
class Solver:
    """scaled symmetric factorisation (indefinite kind: null directions of the space are met with a tiny shift, then refined)"""
    def __init__(s, shift=1e-12): s.shift = shift
    def __call__(s, A, r):
        d = 1 / np.sqrt(np.maximum(A.diagonal(), 1e-300)); D = sp.diags(d); K = (D @ A @ D).tocsr(); F = Fac(K + s.shift * sp.eye(K.shape[0], format='csr'), -2); r = d * r; y = F(r[:, None])[:, 0]; e = r - K @ y
        for _ in range(3):
            y2 = y + F(e[:, None])[:, 0]; e2 = r - K @ y2
            if not np.abs(e2).max() < .5 * np.abs(e).max(): break
            y, e = y2, e2
        s.res = float(np.abs(e).max() / max(np.abs(r).max(), 1e-300)); F.free(); return d * y
def elastic(B, x, hess=True):
    """gradient to (all x, all y) and rows R, Hessian (made positive) R'R"""
    f = B.F(x); g, R_ = B.deriv(f, hess); n = len(x); Z = sp.csr_matrix((len(f), n)); Q = [sp.hstack([B.D0[j], Z], format='csr') if i == 0 else sp.hstack([Z, B.D0[j]], format='csr') for i in (0, 1) for j in (0, 1)]; gr = sum(q.T @ (B.A0 * g[:, k]) for k, q in enumerate(Q))
    if not hess: return gr, None
    return gr, sp.vstack([sum(sp.diags(np.sqrt(B.A0) * R_[:, r, j]) @ Q[j] for j in range(4)) for r in range(4)]).tocsr()
def solve(o, x0=None, log=False):
    b, P, pm, dep, s, p0 = params(o); B, E = body(o); X = B.X; n = len(X); L = La.Law(X, E, [(np.zeros(2), np.array([0., 1.]))], p0, s, o['nq'], o['mode']); m = np.bincount(B.T.ravel(), np.repeat(B.A0 / 3, 3), n); f = np.r_[0 * m, -P * m / m.sum()]; x = X + [0, o['g0'] * s] if x0 is None else x0; S = Solver(); en = lambda x: B.energy(B.F(x)) + L.energy(x) - f @ x.T.ravel(); e = en(x); it = 0; hist = []
    eps = o['tie'] * o['G']; tie = eps * np.r_[m, 0 * m] / m.sum(); X0 = X.T.ravel()
    en = (lambda f_: lambda x: f_(x) + .5 * float((tie @ (x.T.ravel() - X0) ** 2)))(en); e = en(x)
    for it in range(60):
        ge, Re = elastic(B, x); gl, Rl = L.deriv(x); r = f - ge - gl - tie * (x.T.ravel() - X0); H = (Re.T @ Re).tocsr() + sp.diags(tie) + (0 if Rl is None else Rl.T @ Rl); d = S(H, r).reshape(2, -1).T; dec = float(r @ d.T.ravel()); st = L.reach(x, d); st0 = st
        while st > 1e-12:
            e1 = en(x + st * d)
            if e1 <= e - 1e-4 * st * dec + 1e-13 * abs(e) + 1e-16 * P * o['R']: break
            st /= 2
        x = x + st * d; e = e1; hist.append((dec / (P * dep), st))
        if log: print(it, 'dec %.2e st %.2e st0 %.2e gmin %.3f' % (dec / (P * dep), st, st0, min(g.min() for g in L.gaps(x)) / s), flush=True)
        if st > .99 and dec < 1e-11 * P * dep: break
        if st <= 1e-12: break
    return x, B, L, dict(La.stats(X, x, L, P, b, pm), its=it + 1, nodes=n, faces=len(E), dec=hist[-1][0], hist=hist, n6=next((k + 1 for k, h in enumerate(hist) if h[0] < 1e-6), -1))
def solve2(o):
    """the same equilibrium, pressure as a second unknown eliminated point by point: one symmetric positive definite solve a pass, no common step limit"""
    b, P, pm, dep, s, p0 = params(o); B, E = body(o); X = B.X; n = len(X); L = La.Law(X, E, [(np.zeros(2), np.array([0., 1.]))], p0, s, o['nq'], 'law'); m = np.bincount(B.T.ravel(), np.repeat(B.A0 / 3, 3), n); f = np.r_[0 * m, -P * m / m.sum()]; x = X + [0, o['g0'] * s]; S = Solver(); tie = o['tie'] * o['G'] * np.r_[m, 0 * m] / m.sum(); X0 = X.T.ravel(); p = [np.maximum(La.pressure(g / s), 1e-300) for g in L.gaps(x)]; hist = []
    for it in range(200):
        ge, Rm = elastic(B, x); gl, Rl, new = L.dual(x, p); H = (Rm.T @ Rm).tocsr() + sp.diags(tie) + Rl.T @ Rl; d = S(H, f - ge - gl - tie * (x.T.ravel() - X0)); st = 1.
        while not np.isfinite(B.energy(B.F(x + st * d.reshape(2, -1).T))): st /= 2
        x = x + st * d.reshape(2, -1).T; p = new(st * d); gm = min(g.min() for g in L.gaps(x)); r = f - elastic(B, x, False)[0] - tie * (x.T.ravel() - X0) - (L.deriv(x)[0] if gm > 0 else np.nan); e = float(np.abs(d).max() / s); hist.append((e, st, gm / s, float(np.abs(r).sum() / P)))
        if e < 1e-6 and gm > 0: break
    return x, dict(La.stats(X, x, L, P, b, pm) if gm > 0 else dict(gmin=gm / s), its=it + 1, nodes=n, n6=next((k + 1 for k, h in enumerate(hist) if h[0] < 1e-3 and h[2] > 0), -1), res=hist[-1][3], hist=hist)
def solve3(o, fs=.2, fp=.05):
    """the same equilibrium reached along a path of the law's two numbers (from s = depth and p0 = 10 peaks down to the given ones), a few guarded passes at each: a solver rule, the answer is the last law's own"""
    b, P, pm, dep, s, p0 = params(o); B, E = body(o); X = B.X; n = len(X); m = np.bincount(B.T.ravel(), np.repeat(B.A0 / 3, 3), n); f = np.r_[0 * m, -P * m / m.sum()]; x = X + [0, o['g0'] * s]; S = Solver(); tie = o['tie'] * o['G'] * np.r_[m, 0 * m] / m.sum(); X0 = X.T.ravel(); W = [(np.zeros(2), np.array([0., 1.]))]
    path = []; a, q = max(s, dep), max(p0, 10 * pm)
    while a > s: path.append((a, q)); a *= fs
    while q > p0: path.append((s, q)); q *= fp
    path.append((s, p0)); tot = 0; per = []
    for j, (a, q) in enumerate(path):
        L = La.Law(X, E, W, q, a, o['nq'], 'law'); en = lambda x: B.energy(B.F(x)) + L.energy(x) - f @ x.T.ravel() + .5 * float(tie @ (x.T.ravel() - X0) ** 2); e = en(x); last = j == len(path) - 1
        for it in range(60):
            ge, Rm = elastic(B, x); gl, Rl = L.deriv(x); r = f - ge - gl - tie * (x.T.ravel() - X0); d = S((Rm.T @ Rm).tocsr() + sp.diags(tie) + Rl.T @ Rl, r).reshape(2, -1).T; dec = float(r @ d.T.ravel()); st = L.reach(x, d)
            while st > 1e-12:
                e1 = en(x + st * d)
                if e1 <= e - 1e-4 * st * dec + 1e-13 * abs(e) + 1e-16 * P * o['R']: break
                st /= 2
            x = x + st * d; e = e1; tot += 1
            if dec < ((1e-5 if last else 1e-2) * a / dep) * P * dep: break
        per.append(it + 1)
    return x, dict(La.stats(X, x, L, P, b, pm), its=tot, stages=len(path), per=per, nodes=n)
def hard(o):
    """the same mesh on the exact inequality 'place of every edge node above the wall' (no law, s = 0): active set"""
    b, P, pm, dep, s, p0 = params(o); B, E = body(o); X = B.X; n = len(X); m = np.bincount(B.T.ravel(), np.repeat(B.A0 / 3, 3), n); f = np.r_[0 * m, -P * m / m.sum()]; S = Solver(); x = X.copy(); nb = len(E); act = np.zeros(2 * n, bool); act[n + np.flatnonzero(abs(X[:nb, 0]) < b)] = True; tr_ = np.hypot(*(X[E[:, 1]] - X[E[:, 0]]).T); tr_ = .5 * (tr_ + np.roll(tr_, 1)); it = 0; tie = 1e-5 * o['G'] * np.r_[m, 0 * m] / m.sum(); X0 = X.T.ravel()
    for out in range(60):
        for k in range(30):
            ge, Re = elastic(B, x); r = f - ge - tie * (x.T.ravel() - X0); H = (Re.T @ Re).tocsr() + sp.diags(tie); i = np.flatnonzero(~act); q = x.T.ravel(); d = np.zeros(2 * n); d[act] = -q[act]; r = r - H @ d; d[i] = S(H[i][:, i], r[i]); st = 1.; it += 1
            while not np.isfinite(B.energy(B.F(x + st * d.reshape(2, -1).T))): st /= 2
            x = x + st * d.reshape(2, -1).T
            if np.abs(d).max() < 1e-9 * dep: break
        lam = (elastic(B, x, False)[0] - f)[n:]; new = np.zeros(2 * n, bool); c = np.arange(nb); new[n + c] = np.where(act[n + c], lam[c] > 0, x[c, 1] < 0)
        if (new == act).all(): break
        act = new
    c = np.flatnonzero(act[n:]); w = lam[c]; F = w.sum(); xc = (w * x[c, 0]).sum() / F; z = x[c, 0] - xc; p = w / tr_[c]; k = abs(z) < .3 * b; pk = np.polyfit((z[k] / b) ** 2, p[k], 3)[-1]; o_ = np.argsort(z); z, p = z[o_], p[o_]; j = np.flatnonzero(p > .5 * pk); lin = lambda i, l: z[i] + (z[l] - z[i]) * (p[i] - .5 * pk) / (p[i] - p[l]); bh = .5 * (lin(j[-1], j[-1] + 1) - lin(j[0], j[0] - 1))
    return x, dict(load=F / P - 1, beff=2 * np.sqrt((lam[c] * (x[c, 0] - xc) ** 2).sum() / F) / b - 1, bhalf=bh / (np.sqrt(.75) * b) - 1, peak=pk / pm - 1, its=it, nodes=n, faces=nb, passes=out + 1)
def args(a, D):
    o = dict(D)
    for q in a: k, v = q.split('='); assert k in o, k; o[k] = type(o[k])(float(v)) if not isinstance(o[k], str) else v
    return o
if __name__ == '__main__':
    o = args(sys.argv[2:], DEF); t = time.time(); r = hard(o)[1] if o['mode'] == 'hard' else solve2(o)[1] if o['mode'] == 'dual' else solve(o, log=False)[3]; r['opt'] = o; r['secs'] = time.time() - t; json.dump(r, open(sys.argv[1], 'w'), default=float); print({k: v for k, v in r.items() if k not in ('hist', 'opt', 'g')})
