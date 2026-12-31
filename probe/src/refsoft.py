"""refsoft.py: fitted reference for a body whose skin moves as told. python refsoft.py SHAPE,GAP,A,SET ... ; SHAPE disc|egg; SET rigid|soft -> power matrix for unit motions"""
import sys, json, time, math, numpy as np
import scene9, fem8
from scene8 import Scene
R = .8; PI = math.pi; EGG = (.92, .8/1.15); C = np.array([4.03, 0.])
def fields(st, r):                                 # speeds (3, n, 2) at places r about the middle
    x, y = r.T/R; z = x+1j*y; o = np.ones_like(x)
    if st == 'rigid': return [(o, 0*o), (0*o, o), (-r[:, 1], r[:, 0])]
    d2, d6 = z, z**5                               # d/dz of z^2/2, z^6/6; Im: psi_x = Im g, psi_y = Re g; Re: psi_x = Re g, psi_y = -Im g
    return [(d2.real, -d2.imag), (-d6.imag, -d6.real), (d6.real, -d6.imag)]
class F(fem8.Fem):
    def solve(s, F_):
        m = len(s.mot)*3; b = np.zeros((s.n1+len(s.d2), m)); b[s.n1-m:s.n1] = np.diag(s.d1[s.n1-m:s.n1]); z = s.fs(b); old = 9e9
        for s.it in range(1, 40):
            dz = s.fs(b-s.A0@z); z = z+dz; s.last = float((abs(dz[:s.n1]).max(0)/abs(z[:s.n1]).max(0)).max())
            if s.last < 1e-10 or (s.it > 5 and s.last > .5*old): break
            old = s.last
        q = s.d1[:, None]*z[:s.n1]; s.res = np.linalg.inv(q[-m:]); return s.R@np.repeat(q[:, :1], F_.shape[1], 1)
def outline(sh, gap):
    a, b = (R, R) if sh == 'disc' else EGG; d = .001 if gap < .03 else .004; m = .55; t = np.r_[-PI/2-m+2*m*np.arange(int(round(2*m/d))+1)/int(round(2*m/d))]; k = 700; t = np.r_[t, -PI/2+m+(2*PI-2*m)*np.arange(1, k)/k]; return np.c_[a*np.cos(t), b*np.sin(t)], b
if __name__ == '__main__':
    for s in sys.argv[1:]:
        sh, g, a, st = s.split(','); g, a = float(g), float(a); P, b = outline(sh, g); fem8.MOT = lambda r: fields(st, r); S = Scene(dict(name=s, kind='film', room=[8., 6.], mu=1., rho=a, bodies=[scene9.body(P, (C[0], b+g*R))], loads=[]))
        S.loads = [dict(name='z', parts=[])]
        for f in (1.45, 1.):
            t = time.time(); M = fem8.mesh([q.outline for q in S.bodies], S.room, 3. if f == 1 else 2., 1. if f == 1 else f/1.45*1.4, a**-.5 if a else None)
            for fem8.DEL in (1e-7, 1e-6, 1e-5):
                X = F(S, M)
                if np.isfinite(X.res).all() and X.last < 1e-6: break
            print(json.dumps(dict(shape=sh, gap=g, a=a, set=st, f=f, tri=X.nt, last=X.last, M=X.res.tolist(), sec=round(time.time()-t))), flush=True)
