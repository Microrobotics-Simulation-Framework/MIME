"""one unit flux through each wet part of a face, by the functions its two leaves share, least diagonal cost; moments taken out by the leaves' own functions"""
import numpy as np
import scipy.sparse as sp
from flowf import Forest


def make(Y, out=True):
    F, inc = Y.F.tocsr(), [[] for _ in range(Y.nl)]
    nf = Y.n // 3
    cols = [np.unique(np.asarray(c) // 3) for c in Y.slots]
    of = [[] for _ in range(nf)]
    for i, c in enumerate(cols):
        for j in c.tolist():
            of[j].append(i)
    supp = [frozenset(a) for a in of]
    for p, (i, j) in enumerate(Y.pi):
        inc[i].append(p), inc[j].append(p)
    r, c, v = [], [], []
    for p, (i, j) in enumerate(Y.pi):
        js = [g for g in cols[i].tolist() if j in supp[g]]
        L = set().union(*(supp[g] for g in js))
        js = sorted({g for x in L for g in cols[x].tolist() if len(supp[g]) > 1 and supp[g] <= L})
        J = (3 * np.array(js)[:, None] + np.arange(3)).ravel()
        lv = sorted(L)
        at = {x: q for q, x in enumerate(lv)}
        ps = sorted({q for x in lv for q in inc[x] if Y.pi[q][0] in at and Y.pi[q][1] in at}, key=lambda q: (q != p, q))
        f2 = Forest(len(lv), np.array([[at[x] for x in Y.pi[q]] for q in ps]), Y.sg[np.array(ps)], -np.arange(len(ps)).astype(float))
        dc = 1 / np.sqrt(Y.kd[J])
        W = (f2.Z @ (F[ps][:, J] @ sp.diags(dc))).toarray().T
        cw = np.linalg.norm(W, axis=0)
        q, R = np.linalg.qr(W / cw)
        e = np.zeros(len(cw))
        e[f2.pos[0]] = 1 / cw[f2.pos[0]]
        x = dc * (q @ np.linalg.solve(R.T, e))
        r.append(J), c.append(np.full(len(J), p)), v.append(x)
    C = sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), (Y.n, len(Y.pi)))
    for _ in range(2 if out else 0):
        C = C - Y.Q @ (Y.Bm @ C)
    return C.tocsr()
