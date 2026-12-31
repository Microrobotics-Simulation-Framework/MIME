"""the fade's condition: patch numbers weakly seen near the rim left out at several lines (own energy against the median of the same kind); condition after scaling whole blocks (12 a corner, 6 an edge)"""
import sys, numpy as np
from fade import *
n = int(sys.argv[1]); drops = [float(v) for v in sys.argv[2].split(',')]; am = .15; g0 = [float(v) for v in (sys.argv[3] if len(sys.argv) > 3 else '0').split(',')]
def lanc(Ks, F):
    op = sla.LinearOperator(Ks.shape, matvec=F, dtype=float); lo = 1 / sla.eigsh(op, k=1, which='LM', tol=1e-3, return_eigenvectors=False)[0]; return sla.eigsh(Ks, k=1, which='LM', tol=1e-3, return_eigenvectors=False)[0] / lo
for g in g0:
    import os; os.environ['GAM'] = str(g)
    S, x, f, o, K, told = run(n, am, its=False, cond=False); M = S.M; d = K.diagonal(); nv = M.nv
    X, T, h = patch(n, 1.1, am); off = S.off; F0 = np.array([1., .5, -.7]); fl = Stokeslet(F0, off + [.1, .05, -.08]); sk = M.skin(lambda P: abs(abs(P - off).max(-1) - .5) < 1e-9)
    xx = x.copy()
    kind = np.r_[np.tile([0, 1, 1, 1], 3 * nv), np.full(6 * M.ne, 2)]; rel = np.ones(S.n)
    for k in range(3): i = np.flatnonzero(kind == k); rel[i] = d[i] / np.median(d[i])
    rel[M.ndof():] = d[M.ndof():] / np.median(d[M.ndof():]); print("own energy against the median, patch: tenths of the list", np.array2string(np.quantile(rel[:M.ndof()], np.linspace(0, 1, 11)), precision=1), "room", np.array2string(np.quantile(rel[M.ndof():], np.linspace(0, 1, 6)), precision=1), flush=True)
    for dr in drops:
        weak = np.flatnonzero(rel < dr); out = np.unique(np.r_[told, weak]); t = np.setdiff1d(told, weak) if 0 else told
        y = np.zeros(S.n); y[told] = xx[told]; hid = np.setdiff1d(weak, told); y[hid] = 0; y, o = solve(K, out, y, nv=nv, its=True, block=False); r = K @ y
        fr = np.setdiff1d(np.arange(S.n), out); Kf = K[fr][:, fr].tocsr()
        # blocks: patch nodes; room numbers: 3 a node
        lab = np.where(fr < 12 * nv, fr // 12, np.where(fr < M.ndof(), nv + (fr - 12 * nv) // 6, nv + M.ne + (fr - M.ndof()) // 3)); st = np.flatnonzero(np.r_[True, lab[1:] != lab[:-1]]); en = np.r_[st[1:], len(fr)]
        I, J, V = [], [], []
        for a, b in zip(st, en):
            B = np.linalg.inv(np.linalg.cholesky(Kf[a:b, a:b].toarray())); i = np.arange(a, b); I.append(np.repeat(i, b - a)); J.append(np.tile(i, b - a)); V.append(B.ravel())
        Li = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=Kf.shape); Kb = (Li @ Kf @ Li.T).tocsr(); Fb = Fac(Kb); cb = lanc(Kb, Fb); Fb.free(); _, ib = cg(Kb, Li @ (-(K @ np.where(np.isin(np.arange(S.n), out), y, 0)))[fr], lambda v: v)
        fo = np.array([r[sk] @ M.interp(*rigid(np.eye(3)[i]))[sk] for i in range(3)]); fe = np.linalg.norm(fo - F0) / np.linalg.norm(F0); e, dv = S.errors(y, fl, 3)
        print(f"n {n} gauge {g} left out below {dr:.0e}: {len(hid)} more; force err {fe:.3e} speed {e[0]/e[2]:.3e} strain {e[1]/e[3]:.3e} cond unit-diagonal {o['cond']:.2e} steps {o['it']}; blocks cond {cb:.2e} steps {ib}", flush=True)
import resource; print("peak GiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20)
