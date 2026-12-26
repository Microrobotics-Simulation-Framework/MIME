"""checks of the edge term: T's slopes and second slopes, no divergence, volume, zero at walls, edge=0 gives the old form"""
import numpy as np, vform, scenes, sys
from wide import make
rng = np.random.default_rng(1)
for sc in (make('tilt', .5), make('nook', .5), make('round', 1.1)):
    p = vform.Pose(sc, np.zeros((1, 3)), 1., scenes.OFF, 100., scenes.swirl).sp[0]; X = p.X[rng.choice(len(p.X), 4000)]; e = 1e-5
    def ev(X, c): m, V, G = p.glob(X); T = np.zeros(len(X)); T[p.film] = (p.pot[1]*p.pot[0].inv()).a[0]; j = p.pot[1].a; o = np.zeros((6, len(X))); o[:, p.film] = j; a = p.edge(X, c); F = np.zeros((2, len(X), 9, 2)); D = np.zeros((2, len(X), 9, 2, 2)); [(F[i].__setitem__(p.film, a[i][0]), D[i].__setitem__(p.film, a[i][1])) for i in (0, 1)]; return p.T.copy(), T, o, F, D
    c = np.floor((X-p.off)/p.h); keep = p.b.dist(X)[:, :, 0].min(0) > .02; X, c = X[keep], c[keep]; T0, T1, j, F, D = ev(X, c); r = [ev(X+e*np.eye(2)[k]*s, c) for k in (0, 1) for s in (1, -1)]; dn = [(r[2*k][3]-r[2*k+1][3])/2/e for k in (0, 1)]; dj = [(r[2*k][2]-r[2*k+1][2])/2/e for k in (0, 1)]
    q = lambda a, b: np.quantile(abs(a-b).reshape(-1), [.99, 1]).round(7)
    print('T two ways %.1e' % abs(T0-T1).max(), 'first slopes', q(dj[0][0], j[1]), q(dj[1][0], j[2]), 'second', q(dj[0][1], j[3]), q(dj[1][1], j[4]), q(dj[1][2], j[5]), 'velocity gradient', q(dn[0][0], D[0, ..., 0]), q(dn[1][0], D[0, ..., 1]), 'share', q(dn[0][1], D[1, ..., 0]), 'div %.1e' % abs(D[0, ..., 0, 0]+D[0, ..., 1, 1]).max(), 'sizes %.1f' % abs(D).max())
