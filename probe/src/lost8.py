"""python lost8.py POOL : loss 1, loss 2 of the lean form on R8HLD's scenes: what the functions cannot hold of a given old flow. No truth used."""
import sys, os, json, time, numpy as np, scipy.linalg as sl
H = P8 = os.path.dirname(os.path.abspath(__file__))
import lean_yardstick as L
from scene8 import Scene
full = L.shapes
def bare(X, seg, cur, nc, nk, Ls, D, gs, ct):
    H, Q = full(X, seg, cur, nc, nk, Ls, D, gs, ct); Q[:, :nk] = 0; Q[:, nc*nk:nc*nk+nk*len(Ls)] = 0; return H, Q      # no functions of the room's walls
def lost(S, h=1., nq=8, nk=3):
    b = S.bodies[0]; R = np.array([[0, 0], [S.room[0], 0], S.room, [0, S.room[1]]], float); keep = {}
    cho = sl.cho_factor; T = L.Space([R, b.outline], [b.pose.c], (.37, .21), h, S.rho0, w=S.old, nq=nq, nk=nk); i = T.i; al = S.rho0
    A = T.M[np.ix_(i, i)]; d = A.diagonal().copy(); k = d > 1e-14*d.max(); i = i[k]; q = 1/np.sqrt(d[k]); A = A[np.ix_(k, k)]*q*q[:, None]+1e-11*np.eye(len(i)); C = np.zeros(T.N); C[i] = q*sl.cho_solve(sl.cho_factor(A), q*T.r[i])
    m1 = 1-.5*float(T.r@C)/T.c0; E1 = 2*T.c0/al; o = [m1]
    for sh in ((.5, .5), (.23, .71)):
        X, W, I = L.quad([R, b.outline], np.array([.37, .21])+h*np.array(sh), h, T.Ls.min(), nq, .05, 1.); y = S.old(X); f = np.zeros_like(y); c = C
        J = np.floor((X-T.off)/T.h).astype(int)
        f = T.vel(X, C); e = float((W[:, None]*y**2).sum()); o += [float((W[:, None]*(y-f)**2).sum())/e, e/E1]
    return o, T.n, T.npt
def sheet(rho, t, dy=0.): d = json.load(open(P8+'/sheet.json')); d['rho'] = rho; d['sheet']['thick'] = t; d['sheet']['c'][1] += dy; d['old'] = None; s = Scene(d); return s
if __name__ == '__main__':
    os.chdir(P8)
    K = dict(z.split('=') for z in sys.argv[1:] if '=' in z); L.shapes = bare if K.get('bare') else full
    for n in (z for z in sys.argv[1:] if '=' not in z):
        t0 = time.time(); S = sheet(*[float(v) for v in n.split(':')[1:]]) if n[:5] == 'sheet' else Scene('scenes/%s.json' % n); o, m, p = lost(S, h=float(K.get('h', 1)), nk=int(K.get('nk', 3)))
        print(K, '%-16s loss 1 %.2f %% | second points %.2f %%, energy read %.3f | third points %.2f %%, %.3f | unknowns %d points %d %ds' % (n, 100*o[0], 100*o[1], o[2], 100*o[3], o[4], m, p, time.time()-t0), flush=True)
