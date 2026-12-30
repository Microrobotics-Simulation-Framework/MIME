import numpy as np, rm, scn, time
g = rm.Geo(scn.rect(8, 6), [scn.box(2, 1)+[3, 3]], lay=.1); t = time.time(); M = rm.Tri(*rm.mesh(g), 1, None); print('mesh', M.ns, len(M.free), time.time()-t); g2 = rm.Geo(scn.rect(8, 6), [scn.box(2, 1)+[3, 3]], lay=.07); N = rm.Tri(*rm.mesh(g2), 1, None)
X, Y = M.small(), N.small(); _, A = rm.bary(X); _, B = rm.bary(Y); print('area', A.sum(), B.sum(), A.min(), B.min()); f = lambda x: np.stack([x[..., 0]**2-x[..., 1]*x[..., 0], 1+x[..., 1]**2], -1); P = lambda Z: f(np.einsum('ni,eid->end', rm.NOD, Z)); t = time.time(); F = P(X); Q, miss, pr = rm.project(X, F, Y); print('quadratic kept', abs(Q-P(Y)).max(), 'cover', miss, pr, time.time()-t)
rng = np.random.default_rng(0); F = rng.normal(size=F.shape); e = lambda F, A: np.einsum('e,eic,ij,ejc', A, F, rm.MH, F)
for pl in (0, 1): Q, m, _ = rm.project(X, F, Y, pl); print('random field energy', e(F, A), '->', e(Q, B), 'plain' if pl else 'best')
Q, _, _ = rm.project(X, F, Y); R, _, _ = rm.project(Y, Q, X); print('symmetry: |Q|^2 =', e(Q, B), '(F, back Q) =', np.einsum('e,eic,ij,ejc', A, F, rm.MH, R))
