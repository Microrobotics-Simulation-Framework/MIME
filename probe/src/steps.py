"""Inner steps: conjugate gradients on the coupled system of one pass (shape rates and twist; fluid condensed) against softness, preconditioned by the solid alone and by the solid with the fluid within `near` cells of the face.
python steps.py OUT.json near=1 key=value ... : keys of fcase.py"""
import sys, json, numpy as np, scipy.linalg as sl, scipy.sparse as sp, fcase, flu
def pcg(A, b, L, tol=1e-8, nmax=3000):
    P = lambda r: sl.cho_solve((L, True), r); x = np.zeros_like(b); r = b.copy(); n0 = np.linalg.norm(b); z = P(r); p = z; rz = r @ z
    for k in range(1, nmax + 1):
        q = A @ p; al = rz / (p @ q); x = x + al * p; r = r - al * q
        if np.linalg.norm(r) <= tol * n0: return k
        z = P(r); r2 = r @ z; p = z + r2 / rz * p; rz = r2
    return -nmax
def far(m, faces):
    q = (m.cell + .5) * m.h; d = np.full(len(q), np.inf)
    for Z in faces: e = np.roll(Z, -1, 0) - Z; t = np.clip(np.einsum('nkj,kj->nk', q[:, None] - Z[None], e) / (e ** 2).sum(1), 0, 1); d = np.minimum(d, np.hypot(*np.moveaxis(q[:, None] - Z[None] - t[..., None] * e[None], 2, 0)).min(1))
    return d
if __name__ == '__main__':
    x = {}
    for a in sys.argv[2:]: k, v = a.split('='); x[k] = v if k in ('case', 'vol') else float(v)
    near = x.pop('near', 1.); out = []
    for e in (1., 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8, 1e-10, 0.):
        try:
            r = fcase.build(dict(fcase.D, **dict(x, soft=e)))[0]
            for _ in range(3): m = r.m; faces = [b.x()[b.S.bnd] for b in r.B]; r.step()
        except RuntimeError as ex: print(e, repr(ex)[:80], flush=True); continue
        q, X, st = r.last; nf = flu.Fluid(m, r.rho, r.mu, r.tie, keep=(far(m, faces) < near * r.h).astype(float)).setup(r.dt); P = q['P']; n = P.shape[1]; k = 3 * len(r.B); T = st['T']; full = T.T @ sp.csr_matrix(r.f.F) @ T; nr = T.T @ sp.csr_matrix(nf.F) @ T; BP = sp.block_diag([P, sp.identity(k)]).tocsr(); A = sp.bmat([[q['M'], q['KbU']], [q['KbU'].T, q['KUU']]]).toarray(); base = A - (BP.T @ full @ BP).toarray(); An = base + (BP.T @ nr @ BP).toarray()
        G = P.T @ q['G']; g = np.sqrt((G ** 2).sum(0)); G = G[:, g > 1e-12 * max(g.max(), 1e-300)] / g[g > 1e-12 * max(g.max(), 1e-300)]; E = sl.null_space(G.T) if G.shape[1] else np.eye(n); Z = sl.block_diag(E, np.eye(k)); A, An, As = [Z.T @ a @ Z for a in (A, An, base)]; sc = 1 / np.sqrt(np.diag(A)); A, An, As = [.5 * (a + a.T) * sc[:, None] * sc for a in (A, An, As)]; b = sc * (Z.T @ (BP.T @ (T.T @ np.random.default_rng(1).normal(size=T.shape[0])))); w = np.linalg.eigvalsh(A); c = lambda M: sl.cholesky(M + 1e-15 * np.eye(len(M)), lower=True)
        ev = sl.eigvalsh(A, An); o = dict(x, soft=e, near=near, n=len(b), solid=pcg(A, b, c(As)), coupled=pcg(A, b, c(An)), cond=float(w[-1] / w[0]), spread=float(ev[-1] / ev[0]), passes=r.log[-1]['it']); out.append(o); print(' '.join('%s=%s' % (k, v if isinstance(v, (int, str)) else '%.3g' % v) for k, v in o.items()), flush=True); json.dump(out, open(sys.argv[1], 'w'))
