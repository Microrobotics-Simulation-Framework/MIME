"""slopes against differences, and the flow's divergence form: every column"""
import numpy as np, vform, geo
vform.OPT.update(mode='fr', phi=3, pw=3); sc = geo.make('two', .3); s = vform.Pose(sc, np.zeros((2, 3)), 1., np.array([.37, .21])).sp[0]; rng = np.random.default_rng(0); X = s.X[rng.integers(len(s.X), size=400)]; X = X[np.nan_to_num(s.b.dist(X)[:, :, 0]).min(0) > 5e-3]; c = np.floor((X-s.off)/s.h).astype(int)
def f(X): m, V, G = s.glob(X); t, *N = s.lat(X, c); a = s.fam(m, t, *N); p = s.phis(t); return a, V, G, p
a, V, G, p = f(X); e = 1e-6
for k in (0, 1):
    d = np.eye(2)[k]*e; A, B = f(X+d), f(X-d); print('lattice', abs((A[0][0]-B[0][0])/2/e-a[1+k]).max(), 'global', abs((A[1]-B[1])/2/e-G[..., k]).max()/abs(G).max(), 'edge', abs((A[3][0]-B[3][0])/2/e-p[1][..., k]).max(), abs(p[1]).max())
