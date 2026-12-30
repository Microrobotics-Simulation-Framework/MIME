"""python points8.py SCENE.. nq=8,11 : the same step (body's speed told, old flow given) on the same functions with another number of points a way: force moved by, %. sheet:RHO:THICK:DY or a name."""
import sys, os, time, numpy as np
import lost8 as w
L = w.L
def force(S, nq, h=1.):
    b = S.bodies[0]; R = np.array([[0, 0], [S.room[0], 0], S.room, [0, S.room[1]]], float); T = L.Space([R, b.outline], [b.pose.c], (.37, .21), h, S.rho0, w=S.old, nq=nq); k = b.J/b.area; V = np.array(S.hold['V'], float); C, F = T.solve(V[:, None], 1.); return F[:, 0]*np.r_[1, 1, 1/np.sqrt(k)], T.npt
if __name__ == '__main__':
    K = dict(z.split('=') for z in sys.argv[1:] if '=' in z); os.chdir(w.P8)
    for n in (z for z in sys.argv[1:] if '=' not in z):
        S = w.sheet(*[float(v) for v in n.split(':')[1:]]) if n[:5] == 'sheet' else w.Scene('scenes/%s.json' % n); t = time.time(); f = [(q, *force(S, int(q))) for q in K.get('nq', '8,11').split(',')]; g = f[-1][1]
        print(n, ' '.join('nq %s (%d points): %.3f %% from the last;' % (q, p, 100*np.linalg.norm(F-g)/np.linalg.norm(g)) for q, F, p in f), 'force', np.round(g, 3), '%ds' % (time.time()-t), flush=True)
