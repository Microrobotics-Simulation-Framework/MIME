"""form.py: the frozen form (complete rule + stage linear in time + near-empty functions out) for one or two discs in a box at rest. See IFACE.md.
one_step(discs, poses, a)   -> symmetric 3K x 3K matrix: force and torque ON THE FLUID (0x, 0y, 0t, 1x, ...) by unit speed or rate, one step from rest; a = density/step (0 = slow flow)
march(discs, pose, rate, rho, dt, n) -> array, one row a step: t, forces (3K), energy, work, viscous loss, step loss, stage loss, books' leftover, functions alive"""
import numpy as np, scipy.sparse as sp
import g2
from g2 import Prob, Disc, solver, usolve
TAU = 1e-4
def make(discs, box=(8., 6.), h=None, nt=48, ne=8, thick=1.5, qr=4, ql=12, sub=8):   # discs: radii. Cells follow the radii: ring 1.5 R thick, 48 x 8 cells; room cell .625 of the smallest radius unless told
    h = h or .625*min(discs); h = box[0]/round(box[0]/h); assert abs(box[1]/h-round(box[1]/h)) < 1e-9, 'box sides must be whole numbers of cells'
    ring = lambda R: Disc(R, thick*R, nt, ne, b0=.2, grow=1.14); P = Prob([ring(R) for R in discs], h, box=box, form='F3s' if len(discs) == 2 else 'F2', qr=qr, ql=ql, sub=sub); ref = np.zeros(P.N)
    for k, R in enumerate(discs):       # mass of every ring function, and of a plain room function, with nothing in its way
        Q = Prob([ring(R)], h, box=(2*np.ceil(3*R/h+2)*h,)*2, qr=qr, ql=ql, sub=sub); e = Q.mats([(Q.box[0]/2, Q.box[1]/2, 0.)])[1].diagonal(); ref[P.off[k]:P.off[k]+Q.oc-Q.off[0]] = e[Q.off[0]:Q.oc]
    e = P.farmat(np.ones((P.nx, P.ny), bool))[1].diagonal()[:P.nr].reshape(P.X.nf, P.Y.nf); ref[:P.nr] = np.median(e[4:-4, 4:-4]); P.alive = lambda M: (M.diagonal() > TAU*ref) & P.ok; P.g = np.arange(P.og, P.N); return P
def one_step(discs, poses, a=0., P=None, **kw):
    P = P or make(discs, **kw); K, M = P.mats(poses); A = (K+a*M).tocsr(); l = P.alive(M); l[P.g] = False; l = np.flatnonzero(l); f = solver(A[l][:, l]); Z = np.zeros((P.N, len(P.g))); Z[P.g, np.arange(len(P.g))] = 1; Z[l] = -f(A[l][:, P.g].toarray()); f.free(); X = Z.T@(A@Z); return (X+X.T)/2
def march(discs, pose, rate, rho, dt, n, P=None, say=False, **kw):
    P = P or make(discs, **kw); g = P.g; at = lambda t: np.asarray(pose(t), float).reshape(-1, 3); K0, M0 = P.mats([tuple(p) for p in at(0.)]); L0 = P.alive(M0); z = np.zeros(P.N); E0 = 0.; out = []
    for i in range(n):
        p0, p1 = at(i*dt), at((i+1)*dt); K1, M1 = P.mats([tuple(p) for p in p1]); L1 = P.alive(M1); zp = np.zeros(P.N); jump = 0.
        if np.any(z):
            r = [tuple(v) for v in (p1-p0)/dt]; Q = (.5-.5/3**.5, .5+.5/3**.5); MM = [P.mats([tuple(p) for p in p0+q*(p1-p0)], r, z) for q in Q]; l = L0 | L1
            for m in MM: l = l | P.alive(m[1])
            l = np.flatnonzero(l); B = [[0, 0], [0, 0]]
            for q, m in zip(Q, MM):
                f, d = (1-q, q), (-1., 1.); Mq, Wq = m[1][l][:, l], m[2][l][:, l]
                for a in (0, 1):
                    for b in (0, 1): B[a][b] = B[a][b]+.5*((f[a]*d[b]-d[a]*f[b])/2*Mq+dt*f[a]*f[b]*Wq)
            D = 1e-12*sp.diags((M0+M1+MM[0][1]+MM[1][1]).diagonal()[l]); B[0][0] = B[0][0]+M0[l][:, l]/2+D; B[1][1] = B[1][1]+M1[l][:, l]/2+D; y = usolve(sp.bmat(B, format='csr'), np.r_[(M0@z)[l], 0*l]); x0 = np.zeros(P.N); x0[l] = y[:len(l)]; zp[l] = y[len(l):]; jump = E0-rho/2*(zp@(M1@zp))
        A = (rho/dt*M1+K1).tocsr(); b = rho/dt*(M1@zp); l = L1.copy(); l[g] = False; l = np.flatnonzero(l); z1 = np.zeros(P.N); z1[g] = np.asarray(rate((i+1)*dt), float).ravel(); f = solver(A[l][:, l]); z1[l] = f(b[l]-A[l]@z1); f.free(); F = A[g]@z1-b[g]; s = z1-zp; loss = rho/2*(s@(M1@s)); E1 = rho/2*(z1@(M1@z1)); W = dt*(F@z1[g]); V = dt*(z1@(K1@z1))
        out.append(np.r_[(i+1)*dt, F, E1, W, V, loss, jump, E1-E0-W+V+loss+jump, len(l)]); print(' '.join('%.6g' % v for v in out[-1]), flush=True) if say else None; z1[~L1] = 0; z, M0, L0, E0 = z1, M1, L1, E1
    return np.array(out)
