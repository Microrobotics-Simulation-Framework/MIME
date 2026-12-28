"""Solver made from an older or cheaper matrix, residual from the true one. python stale.py OUT.json SCENE al [by]"""
import json
import os
import sys
import time
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import scipy.linalg                                            # noqa
import scipy.sparse as sp

import quick
import solver
from lean import Box, Room, least, lengths, rot

out, name, al = sys.argv[1], sys.argv[2], float(sys.argv[3])
by = sys.argv[4] if len(sys.argv) > 4 else "place"
March, h = quick.March, 1.0
if name == "box":
    room, c, half = Room((0, 0, 0), (8, 6, 6)), np.array((2.4, 3.07, 2.9)), (1., .8, .6)
else:
    room, c, half = Room((0, 0, 0), (4, 4, 4)), np.array((1.93, 2.07, 1.9)), (.8, .6, .5)


def matrix(q, ang, n=4):
    b = Box(c + q * np.array((.8, .5, .33)), half, rot((0, 0, 1), ang) if ang else None)
    m = March(room, b, h, rho=0., n=n, ntet=4, reach=1.5, tensor=2, gs=2, inward=True, workers=4, layers=lengths(1.0, al, h, least=least(b, h)))
    S = m.space
    t = time.time()
    K, M = m.assemble(S)[:2]
    A = (K + al * M).tocsr()
    nf = S.nf
    d = A.diagonal()[:nf]
    kind = np.zeros(nf)
    e = sorted(S.start.values()) + [nf]
    for u, v in zip(e[:-1], e[1:]):
        kind[u:v] = d[u:v].max(initial=0)
    use = np.nonzero(d > m.least * kind)[0]
    s = 1 / np.sqrt(d[use])
    Q = sp.diags(s) @ A[use][:, use] @ sp.diags(s)
    Q = sp.csr_matrix(Q + m.ridge * sp.diags(np.maximum(1, kind[use] / d[use])))
    Q.sort_indices()
    B = -np.asarray(A[:nf][:, nf:].todense())[use]
    KK = A[nf:][:, nf:].toarray()
    return dict(S=S, K=solver.whole(Q), Q=Q, use=use, s=s, B=s[:, None] * B, KK=np.diag(KK), nf=nf, d=d, t=time.time() - t, m=m)


class Old:
    """solver of another matrix, handed over number by number; numbers it does not know: their own diagonal."""

    def __init__(self, V, a, b):
        self.V, self.K = V, b["K"]
        pa = np.full(a["nf"], -1)
        pa[a["use"]] = np.arange(len(a["use"]))
        self.i = pa[b["use"]]
        self.k = self.i >= 0
        self.sa, self.sb, self.na = a["s"], b["s"], len(a["use"])

    def __call__(self, B):
        R = np.zeros((self.na, B.shape[1]))
        i, k = self.i[self.k], self.k
        # x = s_b y_b = s_a y_a ; residual in the plain numbers r = R_b / s_b
        R[i] = B[k] / self.sb[k, None] * self.sa[i, None]
        Y = self.V(R)
        X = B.copy()
        X[k] = Y[i] * self.sa[i, None] / self.sb[k, None]
        return X


solver.threads(4)
base = matrix(0, 0)
rows = []


def fresh(a, **k):
    return solver.Fast(a["S"], a["K"], a["use"], a["s"], by=by, **k)


def run(tag, V, b, truth=None):
    scale = lambda X: np.maximum(b["KK"] - (b["B"] * X).sum(0), 1e-300)
    t = time.time()
    X, done, H = solver.cg(V, b["B"], scale, 1e-8, 90)
    H = np.array(H)[:, 0]
    six = [int(np.argmax(H[:, j] < 1e-6)) if (H[:, j] < 1e-6).any() else -1 for j in range(6)]
    F = scale(X)
    rows.append(dict(tag=tag, to6=six, to8=done.tolist(), F=F.tolist(), new=int((~V.k).sum()) if isinstance(V, Old) else 0, t=time.time() - t))
    print(name, al, by, tag, "steps to 1e-6", six, "1e-8", done.tolist(), "unknown to it", rows[-1]["new"], "force", np.round(F, 4), "%.0f s" % (time.time() - t), flush=True)
    json.dump(rows, open(out, "w"))
    return F


V0 = fresh(base)
print("unknowns", len(base["use"]), "build", base["t"], V0.info, flush=True)
run("same", V0, base)
for q, ang in ((.05, 0), (.1, 0), (.2, 0), (.5, 0), (0, .1), (0, .3)):
    b = matrix(q, ang)
    run("moved %g turned %g old" % (q, ang), Old(V0, base, b), b)
    if (q, ang) in ((.2, 0), (0, .3)):
        V = fresh(b)
        run("moved %g turned %g fresh" % (q, ang), V, b)
        V.close()
for n in (3, 2):
    a = matrix(0, 0, n)
    V = fresh(a)
    run("made with %d points" % n, Old(V, a, base), base)
    V.close()
y = base["m"].direct(base["Q"], base["K"], np.asfortranarray(base["B"]))
print("direct force", np.round(np.maximum(base["KK"] - (base["B"] * y).sum(0), 0), 6), flush=True)
