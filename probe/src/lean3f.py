"""lean3f.py: yardstick in space: round 7's lean form (lean.py, unchanged, with the settings of its run.py) behind the round's 3-D entry: ONE single step, one rigid box or ball. The old flow is the scene's own, read at the points."""
import time, numpy as np, lean, quick
lean.Space = quick.Space                        # as run.py does: the same sums in another order
def solve(S, cell=1., lift=1., **k):
    t = time.time(); d = S.bodies[0]; assert len(S.bodies) == 1 and d.rigid, 'one rigid body only'
    room = lean.Room((0., 0., 0.), tuple(S.room)); b = lean.Ball(d.c, d.R) if d.shape == 'ball' else lean.Box(d.c, d.half, d.Q); al = S.al; old = 'old' in S.names
    m = quick.March(room, b, cell, mu=1., rho=al, extra=0., fields='ap', ntet=2, n=3, reach=1.5, off=(0., 0., 0.), gs=2, tensor=2, inward=True, rise=4, ends=True, nang=60, layers=lean.lengths(1., al, cell, 4., lean.least(b, cell)), sub=1, workers=4, ridge=1e-13*lift, carry='way')
    new = quick.Space(room, b, **m.arg); m.dt = 1.; m.source = lambda Y: (S.old(Y), np.zeros((len(Y), 1)))
    K, M, r, MB, _, sq = m.assemble(new, m.space if old else None, m.x if old else None); nf = new.nf; A = (K+al*M).tocsr(); r = al*np.asarray(r)
    KR = A[:nf][:, nf:].toarray(); Z = A[nf:][:, nf:].toarray(); Z = Z+np.triu(Z, 1).T; t1 = time.time(); Y = m.solve(new, A, np.concatenate([r[:nf, None], -KR], 1)); W = Z+KR.T@Y[:, 1:]+d.rho*MB; W = (W+W.T)/2
    n = len(S.names); F = np.zeros((6, n)); e = np.zeros((n, n))
    for j, q in enumerate(S.names):
        F[:, j] = S.resultant(j, 0)
        if q == 'old': F[:, j] += r[nf:]-KR.T@Y[:, 0]; e[j, j] = r[:nf]@Y[:, 0]
    return dict(P=F.T@np.linalg.solve(W, F)+e, n=m.info['unknowns']+6, pts=m.info['points'], steps=None, stored=m.info['nnz'], t_setup=t1-t, t_solve=time.time()-t1, warn=[])
