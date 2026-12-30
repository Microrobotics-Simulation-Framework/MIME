"""leanf.py: yardstick for scenes with rigid bodies only: round 7's frozen lean form (lean_yardstick.py, unchanged; settings of lean8.py) behind the round's entry. at0=1: lattice from the room's corner, else shifted (.37, .21)"""
import time, numpy as np, lean_yardstick as L
from scene8 import area
def net(S, i, j):                                  # force and torque of load j on body i about its reference place
    import triangle as tr
    b = S.bodies[i]; n = len(b.outline); d = tr.triangulate(dict(vertices=b.outline, segments=np.stack([np.arange(n), (np.arange(n)+1) % n], 1)), 'pqa.01'); T = d['vertices'][d['triangles']]; g, w = np.polynomial.legendre.leggauss(4); g, w = (g+1)/2, w/2
    p, q = np.meshgrid(g, g, indexing='ij'); W = np.outer(w, w)*(1-p); e, f = T[:, 1]-T[:, 0], T[:, 2]-T[:, 0]; J = abs(e[:, 0]*f[:, 1]-e[:, 1]*f[:, 0]); x = (T[:, None, None, 0]+p[None, :, :, None]*e[:, None, None]+(q*(1-p))[None, :, :, None]*f[:, None, None]).reshape(-1, 2); W = (J[:, None, None]*W).ravel()
    v = S.force(j, x, np.full(len(x), i))*W[:, None]; r = x-b.pose.c; return np.r_[v.sum(0), (r[:, 0]*v[:, 1]-r[:, 1]*v[:, 0]).sum()]
def solve(S, cell=1., own=1., lift=1., at0=0., **k):
    assert all(b.rigid for b in S.bodies), 'rigid bodies only'
    t = time.time(); R = np.array([[0, 0], [S.room[0], 0], S.room, [0, S.room[1]]], float); n = 3*len(S.bodies); old = 'old' in S.names
    T = L.Space([R]+[b.outline for b in S.bodies], [b.pose.c for b in S.bodies], (0., 0.) if at0 else (.37, .21), cell, S.rho0, w=S.old if old else None, nk=3, gs=1, **({} if lift == 1 else dict(ridge=1e-13*lift))); t1 = time.time()
    A = T.solve(np.eye(n))[1]; A = (A+A.T)/2
    for i, b in enumerate(S.bodies):
        if b.rho: a, c, J = area(b.outline); A[3*i:3*i+3, 3*i:3*i+3] += b.rho*np.diag([a, a, J])
    F = np.zeros((n, len(S.names)))
    for j, m in enumerate(S.names):
        if m == 'old': F[:, j] = -T.solve(np.zeros((n, 1)), 1.)[1][:, 0]
        else: F[:, j] = np.concatenate([net(S, i, j) for i in range(len(S.bodies))])
    return dict(P=F.T@np.linalg.solve(A, F), n=T.n+n, pts=T.npt, steps=None, stored=T.nnz, t_setup=t1-t, t_solve=time.time()-t1, warn=[])
