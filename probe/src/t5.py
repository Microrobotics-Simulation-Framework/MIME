"""3-D: area of a dying face against the distance to its death."""
import numpy as np
from scipy.spatial import Voronoi
rng = np.random.default_rng(2); X = rng.uniform(0, 1, (400, 3))*7.4; D = rng.normal(size=X.shape)*.3; inn = (np.abs(X-3.7) < 1.8).all(1)
def faces(s):
    V = Voronoi(X+s*D); o = {}
    for (i, j), rv in zip(V.ridge_points, V.ridge_vertices):
        if inn[i] and inn[j] and -1 not in rv:
            P = V.vertices[rv]; c = P.mean(0); o[(min(i, j), max(i, j))] = np.linalg.norm(sum(np.cross(P[k]-c, P[(k+1) % len(P)]-c) for k in range(len(P))))/2
    return o
S = np.linspace(0, .5, 41); ex = []
F = [faces(s) for s in S]
for l0, r0, a, b in zip(S, S[1:], F, F[1:]):
    for key in list(set(a)-set(b))[:2]:
        l, r = l0, r0
        for _ in range(40):
            c = (l+r)/2
            if key in faces(c): l = c
            else: r = c
        A = [faces(l-d).get(key, np.nan) for d in (1e-2, 1e-3, 1e-4, 1e-5)]; ex.append(np.log10(np.array(A[:-1])/A[1:])); 
        if len(ex) >= 30: break
    if len(ex) >= 30: break
ex = np.array(ex); print('dying faces', len(ex), 'exponent, 1e-2..1e-5: median', np.nanmedian(ex, 0), 'min', np.nanmin(ex, 0), 'max', np.nanmax(ex, 0))
