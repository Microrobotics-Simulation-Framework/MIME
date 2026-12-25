import numpy as np, fd
from core import gauss
src = open(fd.__file__).read()
a = src.index('@njit(parallel=True, cache=False)\ndef asm(')
b = src.index('def strain_root')
s = src[a:b].replace('def asm(', 'def asm_tw(').replace('dv = 0.0\n', 'vq = np.empty(3); rq = P[q] - C[0]; vq[0] = V[0] + V[4] * rq[2] - V[5] * rq[1]; vq[1] = V[1] + V[5] * rq[0] - V[3] * rq[2]; vq[2] = V[2] + V[3] * rq[1] - V[4] * rq[0]; dv = 0.0\n')
s = s.replace('dv += V[i] * gs[i]', 'dv += vq[i] * gs[i]').replace('sw * (V[i] * gs[j] + V[j] * gs[i])', 'sw * (vq[i] * gs[j] + vq[j] * gs[i])').replace('        _, Rx = np.linalg.qr(X)                                             # X padded with zero rows to at least nd: Rx is nd x nd\n        Re[c] = Rx\n', '')
g = dict(fd.__dict__)
exec(s, g)
asm_tw = g['asm_tw']

def data(S, Lf, V, ng=4):
    gx, gw = gauss(ng)
    fx, fw = gauss(4)
    lv = Lf.lv
    X = np.array([x for K, x in S.leaf], np.int64)
    nl = len(lv)
    fe = np.zeros((nl, 81))
    ge = np.zeros((nl, 4))
    e0 = 0.0
    for K in range(S.L + 1):
        q = np.flatnonzero(lv == K)
        nc = len(q)
        if nc == 0:
            continue
        o = [np.empty((nc, 81, 81)), np.empty((nc, 4, 81)), np.empty((nc, 81)), np.empty((nc, 4)), np.empty((nc, 4)), np.empty(nc), np.empty(nc, np.int64), np.empty((nc, 3))]
        asm_tw(X[q], 0, S.h0 / 2 ** K, S.org, S.C, S.R, np.asarray(V, float), np.array([S.lk[0]]), gx, gw, fx, fw, np.ones((nc, 1, 27)), 0, *o)
        fe[q] = o[2]
        ge[q] = o[3]
        e0 += o[5].sum()
    return (Lf.gather.T @ fe.ravel(), S.proj(ge.ravel()), float(e0))

def six(S, Lf, ng=4):
    I = np.eye(6)
    I[3:] /= S.R[0]
    F, G, D0 = ([], [], np.zeros((6, 6)))
    for i in range(6):
        f, g_, e = data(S, Lf, I[i], ng)
        F.append(f)
        G.append(g_)
        D0[i, i] = e
    for i in range(6):
        for j in range(i):
            e = data(S, Lf, I[i] + I[j], ng)[2]
            D0[i, j] = D0[j, i] = (e - D0[i, i] - D0[j, j]) / 2
    return (np.array(F).T, np.array(G).T, D0)
