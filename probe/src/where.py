"""where.py [drift.py's options]: one or two steps of the disc, then the speed out through the skin against the angle, and the grid's counts: one bad place or everywhere?"""
import sys, io, contextlib, numpy as np
sys.argv = ['drift.py', 'out/w.json']+sys.argv[1:]; exec(open('drift.py').read())
g = F.B[1].G; X = M.rest; on = np.unique(g.edge.nonzero()[0]) if 0 else None; sk = np.flatnonzero(k); p = m.X[1][sk]-c0; an = np.degrees(np.arctan2(p[:, 1], p[:, 0])); i = np.argsort(an); er = (u[sk]*p/np.hypot(*p.T)[:, None]).sum(1); et = (u[sk, 1]*p[:, 0]-u[sk, 0]*p[:, 1])/np.hypot(*p.T)
print('skin places', len(sk), 'angles between', np.ptp(np.diff(an[i]))); print(np.c_[an[i], er[i], et[i]][:70])
T = g.T; c = g.X[T].mean(1); a_ = np.degrees(np.arctan2(c[:, 1], c[:, 0]))%360; print('triangles by quarter, coat', np.histogram(a_[g.tag == 0], 4, (0, 360))[0], 'inside', np.histogram(a_[g.tag == 1], 4, (0, 360))[0]); print('load by quarter', [(M.products(M.area)@C(.05, Yr))[(np.degrees(np.arctan2(*Yr.T[::-1]))%360)//90 == q_].__abs__().sum().round(3) for q_ in range(4)])
