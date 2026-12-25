"""Inf-sup constant of the row sets through the two events, N 8, dense."""
import sys, json
import numpy as np
import scipy.linalg as sl
from geo4 import wall_rig


def beta(R):
    K, B, _, Z = R.assemble()
    nf = 2 * (R.nU + R.nE)
    K = K[:nf, :nf].toarray(); B = B[:, :nf].toarray()
    d = K.diagonal().copy(); d[d == 0] = 1.0
    D = 1 / np.sqrt(d)
    Ks = K * D[:, None] * D[None, :] + 1e-13 * np.eye(nf)
    G = np.zeros((R.nR, R.nR))
    for r in range(len(R.rects)):
        x, y, W = R.quad(r)
        L = R.psis(r, x, y)
        id_ = np.array([q[0] for q in L]); P = np.array([q[1] for q in L])
        G[np.ix_(id_, id_)] += (P * W) @ P.T
    C = sl.cho_factor(Ks)
    Bs = B * D[None, :]
    S = Bs @ sl.cho_solve(C, Bs.T)
    g = 1 / np.sqrt(G.diagonal())
    e = sl.eigh(S * g[:, None] * g[None, :], G * g[:, None] * g[None, :], eigvals_only=True)
    return np.sqrt(np.maximum(e[:R.nch + 2], 0)), R.nch


h = 1 / 8
for var in sys.argv[1].split(','):
    for ev in ('end', 'left', 'right'):
        for d in (0.3, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5):
            for sg in (1, -1):
                off, yt = (.37, 5 * h + sg * d * h) if ev == 'end' else ((sg * d if ev == 'left' else .7 + sg * d), 5.45 * h)
                if d == .3 and sg < 0 and ev != 'end':
                    pass
                b, nc = beta(wall_rig(8, var, .3, off, yt, n=6))
                print(json.dumps(dict(var=var, ev=ev, d=sg * d, beta=float(b[nc]), low=[float(v) for v in b])), flush=True)
    b, nc = beta(wall_rig(8, var, .3, .37, 0.0, n=6)); print(json.dumps(dict(var=var, ev='sealed', beta=float(b[nc]), low=[float(v) for v in b])), flush=True)
