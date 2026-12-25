"""python cnt1.py POSE ECC L OUT: in the first code's own levels, is an unmerged cell's energy block the same on the next level, and what the compact form would hold there (counted, not built)."""
import json
import runpy
import sys
import numpy as np
import direct, mg, mot, sysb, twist  # what run3.py needs

p, ecc, L, out = sys.argv[1:5]
ES = []
bx0 = mg.MG.boxed


def boxed(s, l, E, Mc, kids):
    Q = bx0(s, l, E, Mc, kids)
    ES.append(Q.nnz)
    return Q


mg.MG.boxed = boxed
sys.argv = ['run3.py', p, L, '--h', '1', '--m', '3', '--ecc', ecc, '--do', 'none', '--ref', '2', '--out', out.replace('.json', '_first.json')]
g = runpy.run_path('run3.py', run_name='__main__')
M = g['M']
lv = M.lev
same = other = 0
worst = 0.
tri = lambda m, n: m * n - m * (m - 1) // 2 if m <= n else n * (n + 1) // 2
roots = rows = 0
for i, l in enumerate(lv):
    D = l.D.tocsr()
    G = l.G.tocsr()
    prev = locals().get('keep')
    keep = {}
    start = np.searchsorted(l.drow, np.arange(l.M.nc + 1))
    if i:
        f = lv[i - 1]
        Pt = f.P.tocsr()
    for e in range(l.M.nc):
        A = D[start[e]:start[e + 1]]
        q = np.unique(A.indices)
        A = A[:, q].toarray()
        keep[e] = (q, A)
        k = f.kids[e] if i else ()
        if i and len(k) == 1 and f.M.k[k[0]] == l.M.k[e]:
            qf, Af = prev[k[0]]
            sub = Pt[qf]
            one = sub.nnz == len(qf) and (np.diff(sub.indptr) == 1).all() and (sub.data == 1).all()
            if one and len(q) == len(qf):
                o = np.searchsorted(q, sub.indices)
                B = A[:, o]
                worst = max(worst, float(np.linalg.norm(B.T @ B - Af.T @ Af) / np.linalg.norm(Af.T @ Af)))
                same += 1
                continue
        other += 1
        roots += tri(min(A.shape), A.shape[1])
        rows += len(l.byc[e]) * A.shape[1]
Y = trap = 0
for l in lv:
    for n, k in zip(np.diff(l.pack[0]), l.pack[8]):
        Y += int(n * k)
        trap += int(tri(k, n))
Tt = sum(l.Tt.nnz for l in lv[:-1])
rec = dict(pose=int(p), ecc=float(ecc), L=int(L), unmerged_same=same, own=other, worst_block_difference=worst, roots=8 * roots, rows=8 * rows, patch=8 * Y, patch_trapezoid=8 * trap, transfers=12 * sum(l.P.nnz for l in lv[:-1]), plain_transfers=4 * sum(ES), restoring=8 * Tt)
rec['compact'] = rec['roots'] + rec['rows'] + rec['patch_trapezoid'] + rec['plain_transfers'] + rec['restoring']
print(rec)
json.dump(rec, open(out, 'w'), default=lambda o: o.item())
