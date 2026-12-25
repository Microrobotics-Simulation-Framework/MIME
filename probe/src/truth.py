"""truth.py: the answer of the stored system by a direct factor, refined with residuals in double-double. cut: rows are the forest's cut sums (for narrow channels); else leaf sums."""
import numpy as np, scipy.sparse as sp
from dd import DD, mv
nr = np.linalg.norm
def solve(Y, P, f, y, m, cut=True, rounds=14):
    from pypardiso import PyPardisoSolver
    F, Bm = Y.F.tocsr(), Y.Bm.tocsr(); fo = P.fo; Z = fo.Z.tocsr() if cut else Y.Inc[np.setdiff1d(np.arange(Y.nl), [i for i in range(Y.nl) if fo.par[i] < 0])].tocsr(); G = (Z @ F).tocsr(); C = sp.vstack([G, Bm]).tocsr(); sc = 1 / np.sqrt(Y.kd); C = C @ sp.diags(sc); q = 1 / np.sqrt(np.asarray(C.multiply(C).sum(1)).ravel()); C = (sp.diags(q) @ C).tocsr(); Ds = (Y.D @ sp.diags(sc)).tocsr(); K = (Ds.T @ Ds).tocsr(); n, k = Y.n, C.shape[0]; Dt = Y.D.T.tocsr(); Ft, Bt, Zt = F.T.tocsr(), Bm.T.tocsr(), Z.T.tocsr(); nz = Z.shape[0]
    A = sp.bmat([[K + 100 * (C.T @ C), C.T], [C, -1e-10 * sp.identity(k)]]).tocsr(); A.sort_indices(); ps = PyPardisoSolver(mtype=11); ps.factorize(A); U = DD(np.zeros_like(f)); L = DD(np.zeros((k, f.shape[1]))); h = []
    sq, sm = q[:nz, None], q[nz:, None]
    for it in range(rounds):
        r = DD(f) - mv(Dt, mv(Y.D, U)) - mv(Ft, mv(Zt, DD(L.h[:nz], L.l[:nz]))) - mv(Bt, DD(L.h[nz:], L.l[nz:])); g = (mv(Z, DD(y) - mv(F, U))).f(); w = (DD(m) - mv(Bm, U)).f(); b = np.vstack([sc[:, None] * r.f(), sq * g, sm * w]); b[:n] += 100 * (C.T @ b[n:]); x = ps.solve(A, np.asfortranarray(b)); du = sc[:, None] * x[:n]; e = nr(Y.D @ (U.f() + du), axis=0); h.append(float((nr(Y.D @ du, axis=0) / np.maximum(e, 1e-300)).max())); U = U + du; L = L + np.vstack([sq * x[n:n + nz], sm * x[n + nz:]])
        if h[-1] < 1e-24 or (it > 5 and h[-1] > .3 * h[-3]): break
    ps.free_memory(everything=True); return U.f(), h
