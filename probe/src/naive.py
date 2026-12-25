"""naive.py out.jsonl case pose [d=..]: control. Smooth weights on overlapping patches, each weighted piece put back in the rows
of its patch by the patch's own least-norm map. Does the sum of the pieces give the field back?"""
import sys, json, time, numpy as np, scipy.sparse as sp, scipy.linalg as sl
import rigsys
from rows import chunks, Gap

def ramp(x, a, b, d, lo, hi):
    w = np.ones_like(x)
    if a > lo: w = np.minimum(w, np.clip((x - (a - d)) / (2 * d), 0, 1))
    if b < hi: w = np.minimum(w, np.clip(((b + d) - x) / (2 * d), 0, 1))
    return w
def go(out, cid, pose, Hc=6, d=1., rt=1e-10, nv=60):
    t0 = time.time(); p = rigsys.make(cid, pose, 0, 1e-4, 10, 'none'); q = rigsys.RigSys(p); n = q.n; B = q.B.tocsr(); nrm = np.sqrt(np.asarray(B.multiply(B).sum(1)).ravel()); B = (sp.diags(1 / nrm) @ B).tocsr()
    ij = np.array([l['ij'] for l in q.lf]); lo = ij.min(0); hi = ij.max(0) + 1; cx = chunks(lo[0], hi[0], Hc); cy = chunks(lo[1], hi[1], Hc); x = np.array(q.pos, float) / 2
    W = [ramp(x[:, 0], a, b, d, lo[0], hi[0]) * ramp(x[:, 1], c, e, d, lo[1], hi[1]) for a, b in cx for c, e in cy]; tot = sum(W); assert tot.min() > 0; W = [w / tot for w in W if w.max() > 0]
    g = Gap(rt); _, _, Vt, r = g.svd(B.toarray()); Q = Vt[r:].T; del Vt; m = Q.shape[1]; A = Q.T @ (q.K @ Q); A = (A + A.T) / 2
    S = np.zeros((m, m)); gp = Gap(rt); lof = q.leaves_of
    for w in W:
        Si = np.flatnonzero(w > 0); lv = sorted({c for u in Si for c in lof[u]}); rows = np.concatenate([[3 * c, 3 * c + 1, 3 * c + 2] for c in lv]); _, _, Vt, r = gp.svd(B[rows][:, Si].toarray()); Y = Vt[r:].T      # in-rows fields of the patch
        S += (Q[Si].T @ Y) @ (Y.T @ (w[Si, None] * Q[Si]))                 # Q' E (1 - T_i B) chi_i Q
    Z = np.eye(m) - S; rng = np.random.default_rng(0); V = rng.standard_normal((m, int(nv))); DZ = Z @ V; en = lambda X: np.sqrt(np.einsum('ij,ij->j', X, A @ X))
    sv = np.linalg.svd(DZ, compute_uv=False); L = np.linalg.cholesky(A); Sa = sl.solve_triangular(L, (A @ S), lower=True); Sa = sl.solve_triangular(L, Sa.T, lower=True).T    # L^-1 A S L^-T
    wS = np.linalg.eigvalsh((Sa + Sa.T) / 2); zs = np.linalg.svd(np.eye(m) - Sa, compute_uv=False)
    o = dict(case=cid, pose=pose, Hc=int(Hc), d=d, n=n, m=m, npatch=len(W), rows_piece=float(abs(B @ (Q @ (S @ V[:, :3]))).max()), defect_energy=[float(v) for v in np.quantile(en(DZ) / en(V), [0, .5, 1])], defect_rank_of=int(nv), defect_sv_ratio=float(sv[-1] / sv[0]),
             defect_dim_over_1e6=int((zs > 1e-6 * zs[0]).sum()), defect_dim_over_1e2=int((zs > 1e-2 * zs[0]).sum()), defect_norm=float(zs[0]), sym_lo=float(wS[0]), sym_hi=float(wS[-1]), sec=round(time.time() - t0))
    print(o, flush=True); open(out, 'a').write(json.dumps(o) + '\n')
if __name__ == '__main__':
    kw = {k: float(v) for k, v in (a.split('=') for a in sys.argv[4:])}; go(sys.argv[1], sys.argv[2], sys.argv[3], **kw)
