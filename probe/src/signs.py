"""signs.py: for every outline, rigid and soft, at three sizes of the cells: corners of the grid whose distance has the wrong sign, by what the grid itself knows (matter inside, coat outside), with the test of inside as built and as mended"""
import numpy as np, form as fo, outline as ol, grid as gr
def built(S, X):
    X = np.atleast_2d(X); A = S[:, :2]; B = S[:, 2:4]; n = np.zeros(len(X), int)
    for a, b in zip(A, B): c = (a[1] > X[:, 1]) != (b[1] > X[:, 1]); xx = a[0]+(X[:, 1]-a[1])/(b[1]-a[1] if b[1] != a[1] else 1.)*(b[0]-a[0]); n += c & (X[:, 0] < xx)
    o = n % 2 == 1
    for s in S:
        if s[4]: m, h, T, N, R, c = ol.geom(s); cap = (np.hypot(*(X-c).T) < abs(R)) & (((X-m)@N)*np.sign(s[4]) > 0); o = np.where(cap, s[4] > 0, o)
    return o
mended = ol.inside; shapes = dict(disc=dict(R=.8), half=dict(shape='half', r=.8), bullet=dict(shape='bullet', r=.4, l=1.), rbox=dict(shape='rbox', wh=[2., 1.6], r=.2), box=dict(box=[2., 1.6]))
for name, b in shapes.items():
    S = ol.shape(b)
    for p in S[S[:, 4] > 0]:                                     # the line of points: along every arc's chord, just off it and on it
        u = np.linspace(.05, .95, 19)[:, None]; L = p[:2]+u*(p[2:4]-p[:2]); m, h, T, N, R, c = ol.geom(p); print('%-7s chord: inside as built %2d, mended %2d; a hair to the arc %2d, a hair back %2d of 19' % (name, built(S, L).sum(), mended(S, L).sum(), built(S, L+1e-9*N).sum(), built(S, L-1e-9*N).sum()))
    for soft in (0, 1):
        o = []
        for lev in (1, 1.41421, 2):
            z = dict(b, G=1000., rho=100.) if soft else dict(b); B = fo.Body(z, 100., 1., .025, lev); G = B.G; mat = np.zeros(len(G.X), bool); mat[G.T[G.tag == 1]] = True if soft else False; coat = ~mat; 
            for t in (built, mended): ol.inside = t; d, _ = ol.dist(S, G.X); o.append(int(((d > 1e-9) & mat & ~B.on).sum()+((d < -1e-9) & coat & ~B.on).sum()))
            ol.inside = mended
        print('%-7s %s corners with the wrong sign, as built / mended at cells 1, 1.41, 2: %s' % (name, 'soft ' if soft else 'rigid', o))
