"""leanf.py: round 7's frozen lean form (lean_yardstick.py, unchanged) behind the round's judge; rigid bodies only. Settings as in the test seat's lean8.py"""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lean_yardstick as L
def solve(S, cell=1., own=1., lift=1.):
    if not all(b.rigid for b in S.bodies): raise ValueError('lean: rigid bodies only')
    t = time.time(); n = len(S.bodies); R = np.array([[0, 0], [S.room[0], 0], S.room, [0, S.room[1]]], float); kw = dict(w=S.old) if S.old else {}
    T = L.Space([R]+[b.outline for b in S.bodies], [b.mid for b in S.bodies], (.37, .21), cell, S.rho0, nk=3, gs=1, ridge=1e-13*lift, **kw)
    s = np.concatenate([[1, 1, b.J/b.area] for b in S.bodies]); Rl = T.solve(np.eye(3*n))[1]; A = np.linalg.inv((Rl+Rl.T)/2)*np.outer(s, s); m = len(S.names); P = np.full((m, m), 0.); q = [S.names.index('%d%s' % (i, c)) for i in range(n) for c in 'xyt']; P[np.ix_(q, q)] = A
    if S.hold:
        V = np.array(S.hold['V'], float); F = T.solve(V[:, None], 1.)[1][:, 0]; o = S.names.index('old'); f = F/s; i = q; P[i, o] = P[o, i] = V*s-A@f; P[o, o] = 1.
    return dict(P=P, n=T.n, pts=T.npt, steps=None, stored=T.n**2//2, t_setup=time.time()-t, t_solve=0., warn=[])
