"""Inner steps: conjugate gradients on the coupled system (deformation, twist; fluid condensed) against softness, for two preconditioners: the solid alone; the solid with the fluid cells within `near` of the face.
python steps.py OUT.json H nu rho_s near dt"""
import sys, json, numpy as np, scipy.linalg as sl, scipy.sparse as sp, one2, cases
def pcg(A, b, L, tol=1e-10, nmax=2000):
    P = lambda r: sl.cho_solve((L, True), r); x = np.zeros_like(b); r = b.copy(); n0 = np.linalg.norm(b); z = P(r); p = z; rz = r @ z
    for k in range(1, nmax + 1):
        q = A @ p; al = rz / (p @ q); x = x + al * p; r = r - al * q
        if np.linalg.norm(r) <= tol * n0: return k
        z = P(r); r2 = r @ z; p = z + r2 / rz * p; rz = r2
    return -nmax
if __name__ == '__main__':
    H, nu, rho, near, dt = map(float, sys.argv[2:7]); out = []; xt = dict((k, v if k == 'law' else float(v)) for k, v in (a.split('=') for a in sys.argv[7:]))
    for e in (1., 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8, 1e-10, 1e-12, 0.):
        r = cases.build(dict(cases.D, H=H, nu=nu, rho_s=rho, soft=e, dt=dt, **xt))[0]
        for _ in range(3): r.step()
        S = r.S; m = r.m; N = S.N; dt_ = r.dt; Z = m.Z; q = (m.cell + .5) * m.h; e_ = np.roll(Z, -1, 0) - Z; t = np.clip(np.einsum('nkj,kj->nk', q[:, None] - Z[None], e_) / (e_ ** 2).sum(1), 0, 1); d = np.hypot(*np.moveaxis(q[:, None] - Z[None] - t[..., None] * e_[None], 2, 0)).min(1); near_f = one2.Fluid(m, r.rho, r.mu, (d < near).astype(float)); near_f.setup(dt_); full = one2.Fluid(m, r.rho, r.mu).setup(dt_)
        fx = full.flux; Q = r.Q(); R = S.rigid(r.x() - r.c); q2 = np.kron(np.eye(N), Q); fd = S.fd; xb = q2[fd].T @ fx; G = np.c_[S.gauge, xb]; G = G / np.sqrt((G ** 2).sum(0)); E = sl.null_space(G.T); B = np.c_[S.s * q2 @ E, R]; K = S.force(r.y, r.y)[1].toarray(); n = E.shape[1]; Ke = np.zeros((n + 3, n + 3)); Ke[:n, :n] = dt_ ** 2 * E.T @ K @ E; Ms = B.T @ (S.M @ B) + Ke
        A = Ms + B[fd].T @ full.F @ B[fd]; Pn = Ms + B[fd].T @ near_f.F @ B[fd]; sc = 1 / np.sqrt(np.diag(A)); A, Pn, Ps = [.5 * (z + z.T) * sc[:, None] * sc for z in (A, Pn, Ms)]; rng = np.random.default_rng(1); b = sc * (B.T @ (S.M @ r.v) + np.r_[E.T @ (S.gauge[:, 0] * S.X.ravel()), 1., 1., 1.]); w = np.linalg.eigvalsh(A)
        o = dict(H=H, nu=nu, rho=rho, near=near, dt=dt_, soft=e, solid=pcg(A, b, np.linalg.cholesky(Ps)), coupled=pcg(A, b, np.linalg.cholesky(Pn)), cond=float(w[-1] / w[0]), least=float(w[0]), nonlinear=r.log[-1]['it'], unknowns=len(b)); out.append(o); print(' '.join('%s=%s' % (k, v if isinstance(v, int) else '%.3g' % v) for k, v in o.items()), xt, flush=True); json.dump(out, open(sys.argv[1], 'w'))
