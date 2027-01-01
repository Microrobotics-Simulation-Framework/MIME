"""laws.py: one maker of grids for round and sharp bodies, all counts fixed, all sizes smooth in the radius, the sides, the layer of one step."""
import numpy as np, table as tb, grd
def smin(*a): return sum(1./np.asarray(x, float)**2 for x in a if x is not None and np.isfinite(x))**-.5
def round_columns(R, n): th = 2*np.pi*np.arange(n)/n; u = np.stack([np.cos(th), np.sin(th)], 1); return R*u, u
def sharp_columns(P, k, s, na):
    """k cells on each half face, the first (at the corner) s; na cells of angle round a corner"""
    b, u = [], []; n = len(P)
    for i in range(n):
        A, B, C = P[i-1], P[i], P[(i+1) % n]; e, f = B-A, C-B; t0, t1 = np.arctan2(-e[0], e[1]), np.arctan2(-f[0], f[1]); dt = (t1-t0) % (2*np.pi); l = np.hypot(*f); nrm = np.array([f[1], -f[0]])/l
        for j in range(na): th = t0+dt*j/na; b.append(B); u.append([np.cos(th), np.sin(th)])
        h = grd.spread(min(s, 1e9), k, l/2); t = np.r_[h, l-h[-2::-1]]
        for x in t: b.append(B+f*(x/l)); u.append(nrm)
        b.pop(); u.pop()                            # the next corner begins with this column
    return np.array(b), np.array(u)
def columns_grid(b, u, d):
    """corners b + d u; where neighbouring columns start at one corner their first cell is one triangle"""
    n, m = len(b), len(d); same = np.hypot(*(np.roll(b, -1, 0)-b).T) < 1e-12; head = np.arange(n)
    for j in range(1, n):
        if same[j-1]: head[j] = head[j-1]
    if same[-1]: head[head == head[-1]] = head[0]
    w, no = np.unique(head, return_inverse=True); n0 = len(w); X = np.concatenate([b[w]]+[b+x*u for x in d[1:]]); N = lambda i, j: no[j % n] if i == 0 else n0+(i-1)*n+j % n; T = []
    for i in range(m-1):
        for j in range(n):
            p, q, r, s = N(i, j), N(i+1, j), N(i+1, j+1), N(i, j+1)
            if p == s: T.append((p, q, r))
            else: T += [(p, q, r), (p, r, s)] if (i+j) % 2 else [(p, q, s), (q, r, s)]
    G = tb.Grid(X, T); G.skin, G.rim = np.arange(n0), np.arange(n)+n0+(m-2)*n; G.skin_side = np.array([k for k in G.open if (G.E[k] < n0).all()]); G.rim_side = np.setdiff1d(G.open, G.skin_side); G.hull = X[G.rim]; G.inside = np.zeros(len(T), bool); return G
def grid(b, R, P, layer, K, g):
    """the law. g(k, v): a number of it, by name"""
    L, B = g('L', 1.), g('B', .5); m = int(g('m', 12)); ring = g('ring', .5)
    if R is not None: s = smin(R*g('c', .1), layer*ring, None); d = grd.spread(s, m, L); return columns_grid(*round_columns(R, int(g('n', 48))), d), L, B
    size = np.hypot(*(np.roll(P, -1, 0)-P).T).min(); s = smin(size*g('cs', .0025), layer*ring); d = grd.spread(s, m, L); return columns_grid(*sharp_columns(P, int(g('k', 12)), s, int(g('na', 3))), d), L, B
