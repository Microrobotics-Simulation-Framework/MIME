"""second code applied from its gathered matrix alone, no triangles: rows, corrections and forces"""
import numpy as np, zpot_space as p, zpot
from zpot import *
def gather(A):
    m = A.T[0].shape[1]; G = np.zeros((A.n, m)); Q = np.zeros((m, m))
    for R, T, ix in zip(A.R, A.T, A.ix): G[ix] += R.T@T; Q += T.T@T
    return G, Q
def rest(sc, h=1., off=(0., 0.), t=0., pts=None):
    nb, ne = nbody(sc), nend(sc); m = 3*nb+ne; S = placed(sc, pose(sc, t)); R = np.zeros((m, m)); u = np.zeros((m, len(pts), 2)); C = []
    for bit, _ in alive_bits(sc):
        sp = Space(sc, bit, S, h, off); A = sp.level(); G, Q = gather(A); A.R = A.T = A.ix = None; U = np.hstack([np.eye(3*nb), np.zeros((3*nb, ne))]); b = np.zeros((A.n, m)); g = sp.G
        for e in range(ne): b[A.nc*A.nt:, 3*nb+e] = g.Qz[e]/A.dz
        A.factor(); X = np.zeros((A.n, m))
        for _ in range(4): X = X+A.solve(b-A.S@X-G@U)
        z = X[A.nc*A.nt:]/A.dz[:, None]; r = np.vstack([G.T@X+Q@U, g.Qz@z]); D = X.T@(A.S@X)+X.T@G@U+U.T@G.T@X+U.T@Q@U; r[:3*nb, :3*nb] = D[:3*nb, :3*nb]; r[3*nb:, 3*nb:] = D[3*nb:, 3*nb:]; R += r; C.append(held(A.S)+G.size)
        i = np.flatnonzero(kn.where(pts, g.seg, g.circ)); f = Field(sp, A, X, U)(pts[i]); u[:, i] = np.moveaxis(f[:, :2], 1, 2)
    return dict(R=R, u=u, vol=np.zeros((m, 1)), warn=False, marks=dict(held=sum(C)))
