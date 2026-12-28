"""Second method for the box with carrying: the fitted mesh of fem.py (R6REF, unchanged), first-order implicit steps, old speed read at the place the fluid came from (one middle-point look back through the old flow; a solid's points hold the solid's speed).
python femc.py OUT.npz SCENE START RHO DT T nt nr"""
import sys, time, numpy as np, fem
from fem import *
from scenes3 import scene3, HALF, ROOM
out, name, start = sys.argv[1:4]; rho, dt, T = map(float, sys.argv[4:7]); nt, nr = map(int, sys.argv[7:9]); Z = scene3(name, start, rho); fem.pose = lambda s, t: Z['pose'](t); fem.rate = lambda s, t: Z['rate'](t) if t > 0 else (np.zeros(3), np.zeros(3))
sc = dict(room=dict(kind='box', lo=(0, 0, 0), hi=ROOM), body=dict(kind='box', half=HALF), start='still', rho=rho, dt=dt); al = rho/dt; M = mesh(sc, nt, nr, al); fac = (Chol(), Chol(), Chol()); G = Geo(sc, 0.); U = np.zeros((M.N, 3)); p = None; t0 = time.time(); rows = []; hi = np.array(ROOM)-1e-9
def look(G, U, X):
    X = np.clip(X, 1e-9, hi); o = G.rigid(X); i = ~G.inside(X); o[i] = M.field(U, *G.find(X[i])); return o
for k in range(1, int(round(T/dt))+1):
    H = Geo(sc, k*dt); S = Step(M, H, al, fac); X = S.X; uo = np.zeros_like(X)
    if k > 1: a = look(G, U, X); a = look(G, U, X-dt/2*a); uo = look(G, U, X-dt*a)
    L = al*S.load(uo); U, p, n = S.solve(H.rigid(S.Xb), L, p, 1e-7); F, Tq = S.force(U, p, L); G = H; rows.append(np.r_[k*dt, F, Tq]); np.savez(out, rows=np.array(rows)); print(k, np.round(F, 4), np.round(Tq, 4), n, 'sec %.0f' % (time.time()-t0), flush=True)
