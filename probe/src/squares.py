"""squares.py: small overlapping squares over ALL grids at once (every unknown that lives in the square, whichever grid it belongs to) + a coarse room grid: no large block is factored but the coats' in the coarse functions' tails. python squares.py SCENE POINT level [gap]"""
import sys, time, numpy as np, scipy.sparse as sp
import step as st; from lab import *; from lab2 import coarse
def places(L):
    X = np.full((L.n, 2), np.nan); F = L.F; q = L.c['q']
    for b in range(F.nb):
        G = F.G[b]; c, s = np.cos(q[b, 2]), np.sin(q[b, 2]); Y = G.X@np.array([[c, s], [-s, c]])+q[b, :2]; P = np.concatenate([np.repeat(Y, 3, 0), Y[G.E].mean(1)]); k = L.num[b]; X[k[k >= 0]] = P[k >= 0]
    return X
def squares(L, h, r, R=None, only=False):
    """centres on spacing h, half width r x h"""
    X = places(L); W, H = L.F.K[0][2]; A = L.A; S = []; w = np.zeros(L.n)
    for x in np.linspace(0, W, int(round(W/h))+1):
        i0 = np.flatnonzero(abs(X[:, 0]-x) <= r*h+1e-9)
        for y in np.linspace(0, H, int(round(H/h))+1):
            i = i0[abs(X[i0, 1]-y) <= r*h+1e-9]
            if len(i): S.append(i)
    sets = [[i for i in S if (len(i) <= m) and (len(i) > m0)] for m0, m in ((0, 1e9),)][0]; inv = [np.linalg.inv(A[i][:, i].toarray()) for i in sets]
    rest = np.isnan(X[:, 0]); d = np.where(rest, 1/L.dia, 0.); f = None
    if R is not None: f = st.factor((R.T@A@R).tocsr(), True)
    def pre(r_):
        z = d*r_
        for i, v in zip(sets, inv): z[i] += v@r_[i]
        if f is not None: z += R@np.ravel(f(R.T@r_))
        return z
    return pre, dict(squares=len(sets), largest=max(map(len, sets)), mean=float(np.mean([len(i) for i in sets])), numbers=sum(len(i)**2 for i in sets), coarse=0 if R is None else R.shape[1])
if __name__ == '__main__':
    n, p, lev = sys.argv[1], sys.argv[2], float(sys.argv[3]); L = Lab(n, p, lev, gap=float(sys.argv[4]) if len(sys.argv) > 4 else None); print(n, p, lev, sys.argv[4:], 'n', L.n, flush=True)
    for h, r, c in ((.25*lev, 1.01, None), (.25*lev, 1.01, .5), (.25*lev, 1.01, .25), (.25*lev, 2.01, .5), (.5, 1., .5)):
        t = time.perf_counter(); R = None if c is None else coarse(L, c); pre, i = squares(L, h, r, R); m = time.perf_counter()-t; print('  squares %g x %g coarse %s' % (h, 2*r*h, c), {k: (v if not isinstance(v, tuple) else (v[0], '%.0e' % v[1], v[2])) for k, v in cg(L, pre, most=1500).items()}, i, 'made %.1f' % m, flush=True)
