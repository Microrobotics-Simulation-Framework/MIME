"""Diagnostic: where the first non-definite block is, and how far the diagonal has grown before it."""
import sys, json
import numpy as np
import model

n = int(sys.argv[1]); lam = float(sys.argv[2]); gap = float(sys.argv[3])
sigma = 3.5e4
two = len(sys.argv) > 4 and sys.argv[4] == "two"
geo = model.Geo(n, lam, gap, two=two, side=two)
Amat, rhs, info = model.build(geo, sigma=sigma)
blocks = model.nested_order(info)
perm = np.concatenate([b for b, s in blocks])
A = Amat[np.ix_(perm, perm)].copy()
d0 = np.abs(np.diag(A)).copy()
N = len(perm); pos = 0
nv = info["nv"]
# conditioning of the whole scaled velocity block (the form's own)
K = Amat[:nv, :nv]; sc = np.sqrt(np.diag(K)); ev = np.linalg.eigvalsh(K / np.outer(sc, sc))
print(json.dumps(dict(what="scaled K eigen", lo=ev[:5].tolist(), hi=float(ev[-1]))))
def desc(g):
    if g < nv:
        d = info["dofs"][g]; return dict(kind=d[0], key=list(map(int, d[1])), comp=d[2], cells=[list(c) for c in d[3]], areas=[info["areas"][c] for c in d[3]])
    c, k = info["rows"][g - nv]; return dict(kind="row", cell=list(c), k=k, area=info["areas"][c])
worst = []
for bi, (b, s) in enumerate(blocks):
    m = len(b); e = pos + m
    D = s * A[pos:e, pos:e]
    dg = np.sqrt(np.abs(np.diag(D)))
    Ds = D / np.outer(dg, dg)
    w, V = np.linalg.eigh(Ds)
    growth = np.diag(D) / np.where(d0[pos:e] > 0, d0[pos:e], 1.0)
    worst.append((float(w[0]), bi, int(s), m, float(growth.max()) if s > 0 else 0.0))
    if w[0] <= 1e-9:
        k = np.argsort(-np.abs(V[:, 0]))[:6]
        print(json.dumps(dict(what="weak block", block=bi, pos=pos, sign=int(s), size=m, eig_lo=w[:3].tolist(), growth_max=float(growth.max()),
                              vec=[(float(V[j, 0]), float(growth[j]), desc(int(b[j]))) for j in k])))
    if w[0] <= 0:
        break
    Lc = np.linalg.cholesky(Ds) * dg[:, None]
    if e < N:
        nz = e + np.flatnonzero(np.any(A[pos:e, e:] != 0, axis=0))
        Y = np.linalg.solve(Lc, A[pos:e, nz])
        A[np.ix_(nz, nz)] -= s * (Y.T @ Y)
    pos = e
worst.sort()
print(json.dumps(dict(what="five weakest blocks (eig, block, sign, size, growth)", worst=worst[:5])))
gv = [g for (_, _, s, _, g) in worst if s > 0]
print(json.dumps(dict(what="largest diagonal growth over velocity blocks", g=float(max(gv)))))
