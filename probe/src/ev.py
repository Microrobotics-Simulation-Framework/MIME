"""ev.py (S3E, step 1): the least eigenvalues of the leaf system, unit-diagonal H = K + r B'B (and K alone beside it, as a root-form quotient).
python ev.py POSE LEVELS [--doff ..] [--k 8] [--out ..]
Shift-and-invert Lanczos with a sparse LU factor (SuperLU, symmetric mode) of H_s + shift (shift 1e-13: it only makes the factor safe; the values come from Lanczos), then, because a factor
cannot resolve a value under about 1e-14, the ROOT-FORM Rayleigh quotient |D_s v|^2 / |v|^2 of the lowest vectors, improved by inverse iteration: an UPPER bound of
the least eigenvalue that is good far below rounding of the Gram matrix. Where the weakest mode lives: its strain energy by leaf."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, json, time, argparse, lf
def main():
    ap = argparse.ArgumentParser(); A = ap.add_argument; A('pose', type=int); A('lev', type=int); A('--doff', default='0,0,0'); A('--k', type=int, default=8); A('--shift', type=float, default=1e-13); A('--out', default=''); a = ap.parse_args()
    t0 = time.time(); S, _, d = lf.build(a.pose, a.lev, doff=[float(v) for v in a.doff.split(',')], two=False); Lf = lf.Leaf(S, d); n = Lf.n
    sc = sp.diags(1 / np.sqrt(Lf.diag)); Ds = (Lf.D @ sc).tocsc(); Hs = (Ds.T @ Ds).tocsr(); nk = Lf.nk; Ks = Ds[:nk]
    lu = spl.splu((Hs + a.shift * sp.identity(n)).tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0., options=dict(SymmetricMode=True)); solve = lambda q: lu.solve(np.ascontiguousarray(q, float))
    w, V = spl.eigsh(spl.LinearOperator((n, n), matvec=lambda x: Hs @ x), k=a.k, sigma=-a.shift, OPinv=spl.LinearOperator((n, n), matvec=solve), which='LM'); o = np.argsort(w); w, V = w[o], V[:, o]
    top = spl.eigsh(Hs, k=1, which='LA', return_eigenvectors=False)[0]
    rq = lambda v: float(np.sum((Ds @ v)**2) / (v @ v))
    rq0 = [rq(V[:, i]) for i in range(a.k)]
    DV = Ds @ V; G = DV.T @ DV; g, U = np.linalg.eigh(G); v = V @ U[:, 0]; hist = [rq(v)]                    # Rayleigh-Ritz in root form on the lowest space, then inverse iteration on its lowest vector
    for it in range(6):
        v = solve(v); v /= np.linalg.norm(v); hist.append(rq(v))
    lam = hist[-1]; e = (Ds @ v)**2; el = e[:nk].reshape(-1, 81).sum(1) + lf.np.asarray(e[nk:].reshape(-1, 4).sum(1)); el /= el.sum(); order = np.argsort(-el)[:4]
    lv = Lf.lv; rel = Lf.vol / (S.h0 / 2.**lv)**3; loc = np.array([np.array(x) - S.o[K] for K, x in S.leaf]); nK = np.array([S.n[K] for K in lv]); edge = (lv > 0) & (np.minimum(loc.min(1), (nK[:, None] - 1 - loc).min(1)) == 0)
    c2 = (v**2).reshape(-1) ; big = np.argsort(-c2)[:6]
    res = dict(pose=a.pose, lev=a.lev, doff=a.doff, n_leaf=n, nu_rig=S.nu, lanczos=[float(x) for x in w], top=float(top), rq_lanczos=rq0, rq_iter=hist, least_upper=lam, cond_upper=float(top / lam),
               k_only=float(np.sum((Ks @ v)**2) / (v @ v)), piece_min_rel=float(rel.min()), n_small=[int((rel < t).sum()) for t in (1e-3, 1e-6, 1e-9)],
               mode=[dict(share=float(el[i]), level=int(lv[i]), piece=float(rel[i]), edge=bool(edge[i])) for i in order], leaves_for_90=int(np.searchsorted(np.cumsum(np.sort(el)[::-1]), .9) + 1),
               coef_for_90=int(np.searchsorted(np.cumsum(np.sort(c2)[::-1]), .9 * c2.sum()) + 1), colnorm_of_top=[float(np.sqrt(Lf.diag[i] / np.median(Lf.diag))) for i in big], wall=time.time() - t0)
    json.dump(res, open(a.out or 'out/ev_p%d_L%d.json' % (a.pose, a.lev), 'w'), indent=0); print(res)
if __name__ == '__main__': main()
