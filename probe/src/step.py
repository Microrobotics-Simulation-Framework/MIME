"""python step.py OUT.npz SCENE LOADFACTOR DT NSTEPS CELL PASSES : march of a soft bar with own momentum and stretch, R7SE2.
One solve a step; pose, stretch pull and reading at the MIDDLE of the step (straight line), speed at the end. Rubber G/2 (|F|^2 - 2 det F): no pull at rest.
The pose is a cubic spline map of the rest block; stretch = its slope, refitted each step (its miss is printed)."""
import sys, json, time, numpy as np
sys.stdout.reconfigure(line_buffering=True)
from scipy.spatial import cKDTree
from tri import mesh, points, inpoly
from form import Form, Body, bs, ten, chain, jxy
from scenes import rect
class Pose:                                        # rest -> room, spline map
    aff = False
    def __init__(s, a, b, h=.125):
        s.lo = np.array([-a/2, -b/2]); s.ne = np.maximum(np.round(np.array([a, b])/h).astype(int), 2); s.h = np.array([a, b])/s.ne
        gx, gy = [np.linspace(-l/2, l/2, 2*n+1) for l, n in zip((a, b), s.ne)]; s.X = np.stack(np.meshgrid(gx, gy, indexing='ij'), -1).reshape(-1, 2); s.c = np.linalg.lstsq(s.B(s.X)[0], s.X, rcond=None)[0]; s.tree = None
        B = s.B(s.X); s.fitA = np.concatenate([B[0], .1*B[1], .1*B[2]]); s.pin = np.linalg.pinv(s.fitA)
    def B(s, X): return ten(bs(s.lo[0], s.h[0], s.ne[0], X[:, 0]), bs(s.lo[1], s.h[1], s.ne[1], X[:, 1]))
    def fwd(s, X): return s.B(X)[0]@s.c
    def F(s, X): B = s.B(X); return np.stack([B[1]@s.c, B[2]@s.c], 2)          # F[i, A]
    def moved(s, dv, dF):                          # new pose = this + (dv at s.X, dF there): least squares
        q = object.__new__(Pose); q.__dict__ = dict(s.__dict__); q.tree = None; r = np.concatenate([dv, .1*dF[:, :, 0], .1*dF[:, :, 1]]); d = s.pin@r; q.c = s.c+d; q.miss = float(abs(s.fitA@d-r).max()); return q
    def find(s, x):
        if s.tree is None: s.tree = cKDTree(s.fwd(s.X))
        X = s.X[s.tree.query(x)[1]].copy()
        for _ in range(8): r = x-s.fwd(X); X += np.clip(np.linalg.solve(s.F(X), r[..., None])[..., 0], -.1, .1)
        s.res = abs(x-s.fwd(X)).max(); return X
    def jets(s, X):                                # X as jets of the room place, at rest places X
        B = s.B(X); d = [q@s.c for q in B]; F = np.stack([d[1], d[2]], 2); I = np.linalg.inv(F); H = np.stack([np.stack([d[3], d[4]], 2), np.stack([d[4], d[5]], 2)], 3); S = -np.einsum('nak,nkbc,nbi,ncj->naij', I, H, I, I)
        return [np.stack([X[:, a], I[:, a, 0], I[:, a, 1], S[:, a, 0, 0], S[:, a, 0, 1], S[:, a, 1, 1]]) for a in (0, 1)]
    def inv(s, x, y): return s.jets(s.find(np.stack([x[0], y[0]], 1)))
def gauss2(a, b, n1, n2, q=4):
    x, w = np.polynomial.legendre.leggauss(q); f = lambda l, n: ((np.arange(n)[:, None]+(x+1)/2)*l/n-l/2).ravel(); g = lambda l, n: np.tile(w*l/n/2, n); X = np.stack(np.meshgrid(f(a, n1), f(b, n2), indexing='ij'), -1).reshape(-1, 2); return X, np.outer(g(a, n1), g(b, n2)).ravel()
def case(name, fac):
    c = dict(blocksoft=((2.6, 2.1), 1.4, .9, 300.), blockstiff=((2.6, 2.1), 1.4, .9, 3000.), barsoft=((3.1, 1.9), 2.4, .3, 3000.), barstiff=((3.1, 1.9), 2.4, .3, 30000.))[name]
    f = (lambda X: np.stack([220+330*X[:, 1], 40+60*X[:, 0]], 1)) if name[1] == 'l' else (lambda X: np.stack([0*X[:, 0], 30-600*np.cos(np.pi*X[:, 0]/1.2)], 1))
    return c, (lambda X, t: fac*f(X)*(np.sin(np.pi*t/.6)**2 if 0 < t < .6 else 0.))
def lsq(rows, rhs, cut=1e-10):                     # least squares by pieces; rhs beside
    T = np.linalg.qr(np.concatenate([np.concatenate(rows), np.concatenate(rhs)[:, None]], 1), 'r'); return T
def march(out, name, fac, dt, N, cell=1., passes=3, room=(6., 4.), rho=100., mu=1., q=4):
    (c, a, b, G), load = case(name, fac); P = Pose(a, b); P.c = P.c+0; P = P.moved(np.tile(c, (len(P.X), 1)), np.zeros((len(P.X), 2, 2))); R = rect(a, b); Xb, wb = gauss2(a, b, int(round(a/.05)), int(round(b/.05))); old = None; rows = []; t0 = time.time(); r_ = rho/dt; lost = work = 0.; E0 = 0.
    def body(pose): return Body(R, pose, 0., hb=.5*cell, nfine=3, seg=.08, other=False)
    def uat(o, x):                                 # speed of the old field at room places of ITS pose (middle of the old step)
        lab = np.where(inpoly(x, o['b'].poly), 0, -1); u = np.zeros((len(x), 2))
        for i in range(0, len(x), 3000): A = o['F'].rows(x[i:i+3000], lab[i:i+3000]); u[i:i+3000] = np.stack([A[2]@o['c'], -(A[1]@o['c'])], 1)
        return u
    ub = np.zeros_like(Xb); uX = np.zeros_like(P.X); dU = np.zeros((len(P.X), 2, 2)); Kf = Kb = Es = 0.
    for n in range(N):
        t = (n+1)*dt; now = None
        if n: u0, d0 = uX, dU
        for k in range(passes):
            mid = P.moved(dt/2*uX, dt/2*dU); B = body(mid); F = Form([B], room, h=cell, rho=r_, near=(.1, .5)); M = mesh([B.poly], room, 1.6, layer=r_**-.5); x, w, lab = points(M, q); k_ = lab < 0; x, w = x[k_], w[k_]
            if old is None: uo = np.zeros_like(x)
            else:                                  # carried: the particle at x (middle) was at y at the step's start, and at m in the old middle
                v = uat(now or old, x) if now else uat(old, x); y = np.clip(x-dt/2*v, 1e-9, np.array(room)-1e-9); m = y.copy()
                for _ in range(3): m = np.clip(y-dt/2*uat(old, m), 1e-9, np.array(room)-1e-9)
                uo = uat(old, m)
            T = None; buf = []
            def push(Rw, h):
                nonlocal T, buf
                buf.append(np.concatenate([Rw, h[:, None]], 1))
                if sum(map(len, buf)) > 8000: T = np.linalg.qr(np.concatenate(buf+([T] if T is not None else [])), 'r'); buf = []
            for i in range(0, len(x), 2000):
                A = F.rows(x[i:i+2000], np.full(len(x[i:i+2000]), -1)); s = np.sqrt(w[i:i+2000]*mu)[:, None]; r = np.sqrt(w[i:i+2000]*r_)[:, None]; z = np.zeros(len(s)); push(np.concatenate([2*s*A[4], s*(A[5]-A[3]), r*A[2], -r*A[1]]), np.concatenate([z, z, r[:, 0]*uo[i:i+2000, 0], r[:, 0]*uo[i:i+2000, 1]]))
            xb = mid.fwd(Xb); Xj = mid.jets(Xb); x1, x2 = jxy(xb); A = np.zeros((6, len(xb), F.N)); A[:, :, F.of[0]:F.of[1]] = B.basis(*Xj, x1, x2, F.ext(0, xb)); Fm, Fn = mid.F(Xb), P.F(Xb); gu = [[A[4], A[5]], [-A[3], -A[4]]]; D = [[sum(gu[p][j]*Fm[:, j, e][:, None] for j in (0, 1)) for e in (0, 1)] for p in (0, 1)]      # d u_p / d X_e
            s = np.sqrt(wb*G*dt); r = np.sqrt(wb*r_); f = load(Xb, t-dt/2); uf = ub+f/r_      # force put with the old speed
            push(np.concatenate([s[:, None]*(D[0][0]-D[1][1]), s[:, None]*(D[0][1]+D[1][0]), r[:, None]*A[2], -r[:, None]*A[1]]), np.concatenate([-s/dt*(Fn[:, 0, 0]-Fn[:, 1, 1]), -s/dt*(Fn[:, 0, 1]+Fn[:, 1, 0]), r*uf[:, 0], r*uf[:, 1]]))
            T = np.linalg.qr(np.concatenate(buf+([T] if T is not None else [])), 'r'); H, h = T[:-1, :-1], T[:-1, -1]; sc = np.sqrt((H*H).sum(0)); sc[sc < 1e-12*sc.max()] = np.inf; U, sv, vt = np.linalg.svd(H/sc, full_matrices=False); j = sv > 1e-10*sv[0]; co = (vt[j].T@((U[:, j].T@h)/sv[j]))/sc
            Aq = np.zeros((6, len(P.X), F.N)); xq = mid.fwd(P.X); Aq[:, :, F.of[0]:F.of[1]] = B.basis(*mid.jets(P.X), *jxy(xq), F.ext(0, xq)); FM = mid.F(P.X); uX_ = np.stack([Aq[2]@co, -(Aq[1]@co)], 1); g = np.stack([np.stack([Aq[4]@co, Aq[5]@co], 1), np.stack([-(Aq[3]@co), -(Aq[4]@co)], 1)], 1); dU_ = g@FM; ch = abs(uX_-uX).max(); uX, dU = uX_, dU_; now = dict(F=F, b=B, c=co)
        # books
        ub1 = np.stack([A[2]@co, -(A[1]@co)], 1); ex = np.zeros((6, 0)); uw = []; di = 0.
        for i in range(0, len(x), 2000): A_ = F.rows(x[i:i+2000], np.full(len(x[i:i+2000]), -1)); uw.append(np.stack([A_[2]@co, -(A_[1]@co)], 1)); di += (w[i:i+2000]*(4*(A_[4]@co)**2+((A_[5]-A_[3])@co)**2)).sum()*mu
        uw = np.concatenate(uw); W_ = dt*(wb[:, None]*f*ub1).sum(); lost += dt*di; work += W_; Kf0, Kb0, Es0 = Kf, Kb, Es; Kf = rho/2*(w[:, None]*uw**2).sum(); Kb = rho/2*(wb[:, None]*ub1**2).sum(); carried = rho/2*(w[:, None]*uo**2).sum()
        P = P.moved(dt*uX, dt*dU); FF = P.F(Xb); det = FF[:, 0, 0]*FF[:, 1, 1]-FF[:, 0, 1]*FF[:, 1, 0]; Es = G/2*(wb*((FF**2).sum((1, 2))-2)).sum(); ub = ub1; old = now; ed = P.fwd(np.array([[-a/2, 0], [-a/2+.01, 0], [a/2-.01, 0], [a/2, 0], [0, -b/2], [0, b/2]])); v1, v2 = ed[1]-ed[0], ed[3]-ed[2]; turn = float(np.arctan2(v1[0]*v2[1]-v1[1]*v2[0], v1@v2)); pp = P.fwd(R)
        rows.append([t, *(wb@P.fwd(Xb)/wb.sum()), *(wb@ub/wb.sum()), *(np.einsum('n,nij->ij', wb, FF)/wb.sum()).ravel(), Kf, Kb, Es, lost, work, *pp.ravel(), *ed[4], *ed[5], abs(det-1).max(), (wb*(det-1)).sum()/wb.sum()])
        print(json.dumps(dict(t=round(t, 3), turn=round(turn, 3), area=float('%.2g' % (100*rows[-1][-1])), areaworst=float('%.2g' % (100*rows[-1][-2])), gain=float('%.3g' % ((Kf+Kb+Es)-(Kf0+Kb0+Es0)-W_+dt*di)), carrygain=float('%.3g' % (carried-Kf0)), K=round(Kf+Kb, 3), Es=round(Es, 3), lost=round(lost, 3), work=round(work, 3), change=float('%.2g' % ch), fit=float('%.2g' % P.miss), N=F.N, pts=len(x), sec=round(time.time()-t0)))); np.savez(out, rows=np.array(rows))
if __name__ == '__main__': o = sys.argv; march(o[1], o[2], float(o[3]), float(o[4]), int(o[5]), float(o[6]), int(o[7]))
