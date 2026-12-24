"""coarse.py POSE ECC OUT: the coarse rig h = 4, one level, region half-width m = 1: all eigenvalues of the cycle on the kernel of the rows.
Read 1: run.dense_eigs as it stands. Read 2 (record only): the same operator D C D' on the orthonormal basis of D N, without the triangular solve."""
import json, sys, time, resource
import numpy as np
from geom import Rig, pose
from disc import Disc
from levels import Solver
from loop import Sys
from run import dense_eigs, write

p, ecc, out = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
h, L, m = 4.0, 1, 1.0
t0 = time.time()
rig = Rig(*pose(p), ecc, h, L, m)
dc = Disc(rig)
dc.assemble()
lv = dc.leaves
rec = dict(pose=p, ecc=ecc, gap=round(4 - ecc, 6), h=h, L=L, m=m, regions=[[list(map(int, o)), int(n)] for o, n in zip(rig.o, rig.n)], unknowns=dc.n, rows=4 * len(lv),
           pieces=len(lv), pieces_by_level=[sum(l.k == k for l in lv) for k in range(L + 1)], cells_without_points=dc.drywet, joined_pairs=len(dc.edges))
sv = Solver(dc, lambda *a: None)
S = Sys(sv)
rec['levels'], rec['last_level'] = sv.stats, sv.last
rec['solver_levels'] = [dict(level=l.K, cells=len(l.cells), unknowns=l.n, rows=l.G.shape[0], patches=len(q), patch_functions=sum(Y.shape[1] for _, Y, _ in q)) for l, q in zip(sv.lv, sv.patch)]
print({k: rec[k] for k in ('unknowns', 'rows', 'pieces_by_level', 'joined_pairs')}, rec['solver_levels'], flush=True)
rec['read1'] = dense_eigs(S)
d = 1 / np.sqrt(dc.diag)
s, Vt = np.linalg.svd(S.B.toarray() * d)[1:]
rk = int((s > 1e-11 * s[0]).sum())
N = d[:, None] * Vt[rk:].T
Q, R = np.linalg.qr(S.l.Dx(N))
Yk = np.linalg.solve(R.T, N.T).T
G = S.l.Dx(Yk)
r = np.linalg.svd(R, compute_uv=False)
rec['row_values'] = dict(least_kept=float(s[rk - 1] / s[0]), largest_dropped=float(s[rk] / s[0]) if rk < len(s) else None)
rec['basis'] = dict(condition=float(r[0] / r[-1]), not_orthonormal=float(abs(G.T @ G - np.eye(G.shape[1])).max()), image_defect=float(abs(G - Q).max()))
del G, Yk, N, R
DQ = S.l.Dty(Q)
M = DQ.T @ sv.cycle(DQ)
e = np.linalg.eigvalsh(0.5 * (M + M.T))
rec['read2'] = dict(least=float(e[0]), top=float(e[-1]), top_minus_1=float(e[-1] - 1), asym=float(abs(M - M.T).max()), next_least=e[:5].tolist())
rec['read1']['top_minus_1'] = rec['read1']['top'] - 1
rec['seconds'], rec['peak_bytes'] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
write(rec, out)
print({k: rec[k] for k in ('read1', 'read2', 'basis', 'row_values', 'seconds', 'peak_bytes')})
