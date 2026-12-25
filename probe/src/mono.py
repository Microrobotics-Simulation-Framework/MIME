"""Inner steps of the whole coupled system of one pass (lattice velocities, pressures, shape rates, twist): MINRES, velocity block either solved with fluid and solid together or fluid and solid apart; pressure block from the diagonal of the velocity block.
python mono.py OUT.json key=value ... : keys of fcase.py"""
import sys, json, numpy as np, scipy.linalg as sl, scipy.sparse as sp, fcase
def count(K, b, W, tol=1e-8, nmax=400):
    "full-memory minimal residuals on W' K W (W W' the preconditioner), residual in its own norm"
    r = W.T @ b; be = np.linalg.norm(r); V = [r / be]; H = np.zeros((nmax + 1, nmax))
    for k in range(nmax):
        w = W.T @ (K @ (W @ V[k]))
        for _ in (0, 1):
            for i, v in enumerate(V): a = v @ w; H[i, k] += a; w = w - a * v
        H[k + 1, k] = np.linalg.norm(w); V.append(w / H[k + 1, k]); e = np.zeros(k + 2); e[0] = be; y = np.linalg.lstsq(H[:k + 2, :k + 1], e, rcond=None)[0]; q = np.linalg.norm(e - H[:k + 2, :k + 1] @ y) / be
        if q < tol: return k + 1, float(q)
    return -nmax, float(q)
if __name__ == '__main__':
    x = {}; out = []
    for a in sys.argv[2:]: k, v = a.split('='); x[k] = v if k in ('case', 'vol', 'file') else float(v)
    for e in (1., 1e-1, 1e-2, 1e-3, 1e-4, 1e-6, 1e-8, 1e-10, 0.):
        try:
            r = fcase.build(dict(fcase.D, **dict(x, soft=e)))[0]; [r.step() for _ in range(3)]
        except RuntimeError as ex: print(e, repr(ex)[:80], flush=True); continue
        q, X, st = r.last; f = r.f; P = q['P']; n = P.shape[1]; k = 3 * len(r.B); T = (st['T'] @ sp.block_diag([P, sp.identity(k)])).toarray(); F = sp.csr_matrix(f.F); A = sp.bmat([[q['M'], q['KbU']], [q['KbU'].T, q['KUU']]]).toarray() - T.T @ f.F @ T
        G = P.T @ q['G']; g = np.sqrt((G ** 2).sum(0)); j = g > 1e-12 * max(g.max(), 1e-300); E = sl.null_space((G[:, j] / g[j]).T) if j.any() else np.eye(n); Z = sl.block_diag(E, np.eye(k)); A = Z.T @ A @ Z; T = T @ Z; sc = 1 / np.sqrt(np.diag(A + T.T @ f.ALL @ T)); S = sp.diags(f.sc)
        Aff = (S @ f.Aaa @ S).tocsr(); Afs = f.sc[:, None] * (f.AaL @ T) * sc; Ass = (A + T.T @ f.ALL @ T) * sc[:, None] * sc; Bf = (sp.diags(f.sr) @ f.Ba[f.k] @ S).toarray(); Bs = f.sr[:, None] * (f.BLf[f.k] @ T) * sc; na, ns, np_ = Aff.shape[0], len(sc), len(f.k); Av = np.block([[Aff.toarray(), Afs], [Afs.T, Ass]]); B = np.c_[Bf, Bs]; Sc = B @ B.T + 1e-12 * np.eye(np_); N = na + ns; lam, Us = np.linalg.eigh(Sc); keep = lam > 1e-9 * lam[-1]; B = Us[:, keep].T @ B; np_ = int(keep.sum()); WS = np.diag(lam[keep] ** -.5); K = np.block([[Av, B.T], [B, np.zeros((np_, np_))]]); inv = lambda M: sl.solve_triangular(sl.cholesky(.5 * (M + M.T) + 1e-14 * np.eye(len(M)), lower=True), np.eye(len(M)), lower=True).T; joint = sl.block_diag(inv(Av), WS); apart = sl.block_diag(inv(Aff.toarray()), inv(Ass), WS); b = np.r_[np.random.default_rng(1).normal(size=N), np.zeros(np_)]
        a1, a2 = count(K, b, joint), count(K, b, apart); o = dict(x, soft=e, n=len(b), joint=a1[0], jres=a1[1], apart=a2[0], ares=a2[1], passes=r.log[-1]['it']); out.append(o); print(' '.join('%s=%s' % (k, v if isinstance(v, (int, str)) else '%.3g' % v) for k, v in o.items()), flush=True); json.dump(out, open(sys.argv[1], 'w'))
