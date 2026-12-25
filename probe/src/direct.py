import numpy as np, scipy.sparse as sp, time

def lu(S, Lf, F, G, shift=1e-07):
    from pypardiso import PyPardisoSolver
    t = time.time()
    B = Lf.B
    K = (Lf.D.T @ Lf.D).tocsr()
    sc = 1 / np.sqrt(Lf.kdiag)
    Bs = (B @ sp.diags(sc)).tocsr()
    nr = np.sqrt(np.asarray(Bs.multiply(Bs).sum(1)).ravel())
    li = nr > 0
    ri = np.where(li, 1 / np.where(li, nr, 1), 0)
    Bs = (sp.diags(ri) @ Bs).tocsr()
    o = ri * S.one
    o /= np.linalg.norm(o)
    dead = sp.diags((~li).astype(float))
    n, m = (Lf.n, B.shape[0])
    K = (sp.diags(sc) @ K @ sp.diags(sc)).tocsr()
    M = sp.bmat([[K, Bs.T], [Bs, dead - shift * sp.identity(m)]]).tocsr()
    M.sort_indices()
    ps = PyPardisoSolver(mtype=11)
    ps.factorize(M)
    npiv = int(ps.get_iparm(14))
    P = lambda v: v - np.outer(o, o @ v)
    q = np.vstack([sc[:, None] * (F + Lf.r * (B.T @ G)), P(ri[:, None] * G)])
    y = np.zeros_like(q)
    h = []
    for _ in range(25):
        p = P(y[n:])
        e = np.vstack([q[:n] - sc[:, None] * (Lf.Dt @ (Lf.D @ (sc[:, None] * y[:n]))) - Bs.T @ p, q[n:] - P(Bs @ y[:n] + dead @ p)])
        h.append(float((np.linalg.norm(e, axis=0) / np.linalg.norm(q, axis=0)).max()))
        if h[-1] < 1e-14 or (len(h) > 6 and h[-1] > 0.5 * h[-4]):
            break
        y = y + ps.solve(M, np.asfortranarray(e))
    nz = int(ps.get_iparm(18))
    ps.free_memory(everything=True)
    return ((sc[:, None] * y[:n], ri[:, None] * P(y[n:])), dict(res=h[-1], first=h[1] if len(h) > 1 else None, its=len(h), nnz=nz, perturbed=npiv, t=time.time() - t))
