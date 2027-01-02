"""jump.py: is a random field of the split tetrahedra on the fan mesh smooth across every cell face? largest jump of value and slope, over the field's own size. Plus: cubic kept"""
import numpy as np, sys
from collections import defaultdict
from wf import *
import fanmesh, form
rng = np.random.default_rng(0)
for na in (0, 2, 4):
    lat, dep = [.03, .12, .45], [.01, .04, .15, .5]
    P, T, l = fanmesh.mesh([1, 1, 1], .5, lat, dep, na) if na else form.coatmesh([1, 1, 1], [8]*3, 4, .5, lat=lat, dep=dep)
    k = (P[T].mean(1) > 0).all(1); T = T[k]; u, inv = np.unique(T, return_inverse=True); P, T = P[u], inv.reshape(T.shape)     # an eighth
    w = WF(P, T); c = rng.normal(size=w.ndof); nv = len(P)
    h = np.full(nv, 9.); [np.minimum.at(h, w.T[:, i], np.linalg.norm(P[w.T[:, i]]-P[w.T[:, j]], axis=1)) for i in range(4) for j in range(4) if i != j]; c[0:4*nv:4] *= h
    D = defaultdict(list)
    for t in range(len(w.T)):
        for a, S in enumerate(SUB):
            X = w.X[t][list(S)]
            for i in range(4): f = np.delete(X, i, 0); D[tuple(np.round(np.sort(f@np.array([1, 1.37, 2.91])), 9))].append((t, a, f))
    L = [v for v in D.values() if len(v) == 2]; one = [v for v in D.values() if len(v) == 1]; q = np.array([.2, .5, .3]); E = []
    for s in (0, 1): t = np.array([v[s][0] for v in L]); a = np.array([v[s][1] for v in L]); x = np.array([q@v[0][2] for v in L]); N, dN, _ = w.eval(t, a, x); C = c[w.dof[t]]; E.append(np.concatenate([(N*C).sum(1)[:, None], np.einsum('nk,nkd->nd', C, dN)], 1))
    J = abs(E[0]-E[1]); S = np.maximum(abs(E[0]), abs(E[1])); sl = J[:, 1:].max(1)/np.maximum(S[:, 1:].max(1), 1); i = sl.argmax(); print('fan', na, 'cells', len(T), 'faces', len(L), 'free', len(one), 'jump of slope %.1e, 99.9 %%: %.1e, value %.1e' % (sl.max(), np.quantile(sl, .999), (J[:, 0]/np.maximum(S[:, 0], 1)).max()), 'worst at', (q@L[i][0][2]).round(4))
