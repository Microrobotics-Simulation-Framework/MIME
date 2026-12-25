"""fill3d.py k nr [nq]: the size of ONE direct factor of the mixed rim problem on a uniform k x k x k lattice of leaves in 3-D, pattern and counts only (random numbers, no physics).
Per leaf: nq response unknowns (77 = 81 - 4), nr rim forces, each felt by the 27 leaves around. Compared with K held by rows (9000 entries a leaf) and with the squared (normal) form."""
import sys, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
k, nr = int(sys.argv[1]), int(sys.argv[2]); nq = int(sys.argv[3]) if len(sys.argv) > 3 else 77; N = k ** 3; r = np.random.default_rng(1); I, J, V = [], [], []
idx = np.arange(N).reshape(k, k, k)
for a in range(-1, 2):
    for b in range(-1, 2):
        for c in range(-1, 2):
            s = idx[max(0, a):k + min(0, a), max(0, b):k + min(0, b), max(0, c):k + min(0, c)].ravel(); t = idx[max(0, -a):k + min(0, -a), max(0, -b):k + min(0, -b), max(0, -c):k + min(0, -c)].ravel()      # leaf s feels the forces of leaf t
            for i in range(nq):
                for j in range(nr): I.append(s * nq + i); J.append(t * nr + j)
I = np.concatenate(I); J = np.concatenate(J); A = sp.csr_matrix((r.standard_normal(len(I)), (I, J)), (N * nq, N * nr)); s2 = 10 ** r.uniform(-16, 0, N * nq)
t0 = time.time(); lu = spl.splu(sp.bmat([[sp.diags(s2), -A], [-A.T, None]]).tocsc()); mixed = lu.L.nnz + lu.U.nnz; t1 = time.time() - t0
G = (A.T @ A).tocsc(); G = G + sp.identity(N * nr) * 1e-6; lu2 = spl.splu(G, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0., options=dict(SymmetricMode=True)); sq = lu2.L.nnz
print(dict(k=k, leaves=N, nr=nr, nq=nq, K_entries=9000 * N, A_entries=A.nnz, mixed_factor_entries=mixed, mixed_over_K=mixed / (9000 * N), squared_one_triangle=sq, squared_over_K=sq / (9000 * N), factor_sec=round(t1, 1)), flush=True)
