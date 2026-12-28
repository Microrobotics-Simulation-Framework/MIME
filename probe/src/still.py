"""spreading alone: sharp step in still fluid, against a fine line solution with the same step of time. python still.py OUT"""
import sys, json, numpy as np, scipy.linalg as sl, field as Fd
def line(D, dt, n, cut, low, m=8000):
    h = 4/m; y = (np.arange(m)+.5)*h; c = low+(1-low)*np.clip((y+h/2-cut)/h, 0, 1); r = D*dt/h**2; ab = np.zeros((3, m)); ab[0, 1:] = ab[2, :-1] = -r; ab[1] = 1+2*r; ab[1, 0] = ab[1, -1] = 1+r
    for i in range(n): c = sl.solve_banded((1, 1), ab, c)
    return y, c
o = []; R = [np.array([[0, 0], [1, 0], [1, 4], [0, 4]], float)]
for D in (.1, .01, .001):
    for hc in (.25, .125):
        for low in (0., 1e-6, .01):
            y, c = line(D, .1, 8, 1.9, low); G = Fd.Field(R, hc, (0., 0.)); ex = np.interp(G.X[:, 1], y, c); c0 = low+(1-low)*(G.X[:, 1] > 1.9); tot = G.W@c0
            for law in ('quad', 'mix', 'share'):
                v = c0.copy(); its = 0; ps = 0
                for i in range(8): p, it, k, ch = G.step(law, v, .1, D); v = G.value(law, p)(G.X); its += it; ps = max(ps, k)
                r = dict(D=D, hc=hc, low=low, law=law, off=float(G.W@np.abs(v-ex)/4), start=float(G.W@np.abs(c0-ex)/4), total=float(G.W@v/tot-1), lo=float(v.min()), hi=float(v.max()), its=its/8, passes=ps, ch=ch); o.append(r); print({k: float('%.3g' % z) if isinstance(z, float) else z for k, z in r.items()}, flush=True); json.dump(o, open(sys.argv[1], 'w'))
