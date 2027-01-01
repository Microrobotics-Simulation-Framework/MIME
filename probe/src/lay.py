"""lay.py: ONE size law for the grid along every skin: round, sharp, walls, soft. Counts are given once and never ask the size or the point's name.
first cell   s = (1/(D*cd)^2 + 1/(layer*cl)^2)^(-1/2), D = the body's least width, layer = sqrt(viscosity x step / density), step = the smallest step the grid shall serve (key `lay`)
across       m layers, each one fixed factor thicker than the last, together the coat L
along        round: n sides; straight: from each corner k cells to the middle of the side, the first s, one fixed factor; na cells of angle round a corner."""
import numpy as np, grid as gr
LAW = dict(al=0., m=16, mw=16, n=48, k=16, na=3, cd=.0025, cl=.5)
def spread(s, m, L):                                # m cells, the first s, a fixed factor, together L: smooth in s and L, no counting. s too large: even cells
    if s*m >= L: return L*np.arange(m+1)/m
    a, b = 0., 6.
    for _ in range(200): c = (a+b)/2; a, b = (a, c) if s*np.expm1(m*c)/np.expm1(c) > L else (c, b)
    q = (a+b)/2; return L*np.expm1(q*np.arange(m+1))/np.expm1(q*m)
def first(D, layer, N): return ((N['cd']*D)**-2+(N['cl']*layer)**-2)**-.5
def count(x, k): return max(int(round(x/k)), 1)
def convex(P, k, s, na):
    """columns of a straight-sided convex skin, turned left: their feet and directions"""
    b, u = [], []; n = len(P)
    for i in range(n):
        A, B, C = P[i-1], P[i], P[(i+1) % n]; e, f = B-A, C-B; l = np.hypot(*f); t0 = np.arctan2(-e[0], e[1]); dt = (np.arctan2(-f[0], f[1])-t0) % (2*np.pi)
        for j in range(na): b.append(B); u.append([np.cos(t0+dt*j/na), np.sin(t0+dt*j/na)])
        h = spread(s, k, l/2)
        for x in np.r_[h, l-h[-2:0:-1]]: b.append(B+f*(x/l)); u.append(np.array([f[1], -f[0]])/l)
    return np.array(b), np.array(u)
def columns(b, u, d):
    """corners b + d u; columns that start at one corner share it: their first cell is one triangle"""
    n, m = len(b), len(d); key = np.round(b, 11)+0.; w, i0, no = np.unique(key, axis=0, return_index=True, return_inverse=True); no = no.ravel(); n0 = len(w); X = np.concatenate([b[i0]]+[b+x*u for x in d[1:]])
    i, j = [z.ravel() for z in np.meshgrid(np.arange(m-1), np.arange(n), indexing='ij')]; N = lambda i, j: np.where(i == 0, no[j % n], n0+(i-1)*n+j % n); p, q, r, s = N(i, j), N(i+1, j), N(i+1, j+1), N(i, j+1); one = p == s; c = (i+j) % 2 == 1; A = ~one & c; B = ~one & ~c
    return gr.Grid(X, np.concatenate([np.stack([p, q, r], 1)[one | A], np.stack([p, r, s], 1)[A], np.stack([p, q, s], 1)[B], np.stack([q, r, s], 1)[B]]))
def coat(b, N, k, L, layer):
    """the grid of a body's coat: round or straight-sided"""
    if 'R' in b: R = b['R']; d = spread(first(2*R, layer, N)*k, count(b.get('m', N['m']), k), L); n = count(b.get('n', N['n']), k); a = 2*np.pi*np.arange(n)/n; u = np.stack([np.cos(a), np.sin(a)], 1); return columns(R*u, u, d)
    w, h = b['box']; P = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])*np.array([w, h])/2; s = first(min(w, h), layer, N)*k; return columns(*convex(P, count(N['k'], k), N['al']*k or s, count(N['na'], k)), spread(s, count(N['m'], k), L))
def matter(b, N, k, L, layer):
    """a soft box: the same coat, and inside straight cells by the same size law from every side (they meet the coat's columns corner on corner)"""
    w, h = b['box']; s = first(min(w, h), layer, N)*k; G = coat(b, N, k, L, layer); e = lambda l: (lambda z: np.r_[z, l-z[-2::-1]]-l/2)(spread(s, count(N['k'], k), l/2)); x, y = e(w), e(h); Y = np.stack(np.meshgrid(x, y, indexing='ij'), -1).reshape(-1, 2); T = gr.lattice(len(x)-1, len(y)-1); A = np.concatenate([G.X, Y]); u, i, v = np.unique(np.round(A, 10)+0., axis=0, return_index=True, return_inverse=True); v = v.ravel()
    return gr.Grid(A[i], v[np.concatenate([G.T, T+len(G.X)])], np.r_[np.zeros(len(G.T), int), np.ones(len(T), int)])
def room(W, Hh, H, N, k, L, layer):
    """the walls are a skin like any: the same layers over the same coat; the rest of the room in even cells"""
    d = spread(first(min(W, Hh), layer, N)*k, count(N['mw'], k), L)
    def line(A): d1 = d*min(1, A/2/L); m = A-2*d1[-1]; n = max(int(round(m/H)), 1) if m > 1e-9 else 0; return np.concatenate([d1[:-1], d1[-1]+m*np.arange(n)/n if n else [], (A-d1)[::-1]])
    x, y = line(W), line(Hh); X = np.stack(np.meshgrid(x, y, indexing='ij'), -1).reshape(-1, 2); return gr.Grid(X, gr.lattice(len(x)-1, len(y)-1))
