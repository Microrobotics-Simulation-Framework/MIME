"""Dense march of a soft bar: carried grid against triangles. python march.py OUT case steps dt cell|tri size"""
import sys, json, time, os
from pts import *
from core import _inpoint
from scipy.spatial import cKDTree
import os; WAY = int(os.environ.get('WAY', 3))
MH = float(os.environ.get('MH', .25)); RHO, DRHO, G, A, H = 10., 2., float(os.environ.get('SG', 200.)), 2., .5
SY = int(os.environ.get('SY', 1))                # rubber's energy less G(det F - 1) in marches at the middle (seat R7ATE); 0 = plain
MID = int(os.environ.get('MID', 0))              # passes a step with pose and stretch taken at the MIDDLE of the step; 0 = pose at the start, stretch at the end
def force(X, t, amp):                              # told force per area at matter points
    s = X[:, 0]/A; q = math.sin(2*math.pi*t/.6+.4); return amp*np.stack([30+20*q+0*s, 25*math.cos(2*math.pi*t/.6)+0*s+60*q*s+90*(6*s*s-.5)], 1)
class SplineMap:
    """x(X) = cubic splines on a plain grid that reaches past the coat; the increment is fitted on the body and continued smoothly (least third slopes)"""
    def __init__(s, base, half, reach=1.7, h=.5):
        s.L = np.array(half)+reach; n = [max(4, round(2*l/h)) for l in s.L]; s.ks = [knots(np.linspace(-l, l, m+1), 3) for l, m in zip(s.L, n)]; g = [np.linspace(-l, l, 3*m+1) for l, m in zip(s.L, n)]; s.S = np.stack(np.meshgrid(*g, indexing='ij'), -1).reshape(-1, 2); s.half = np.array(half)
        g = [gauss(np.unique(k), 4) for k in s.ks]; Q = np.stack(np.meshgrid(g[0][0], g[1][0], indexing='ij'), -1).reshape(-1, 2); w = np.outer(g[0][1], g[1][1]).ravel(); s.m = (len(s.ks[0])-4)*(len(s.ks[1])-4); D = s.mat(Q); e = 1e-3
        dd = [(s.mat(Q+np.eye(2)[k]*e)[j]-s.mat(Q-np.eye(2)[k]*e)[j])/(2*e) for j in (3, 4, 5) for k in (0, 1)] if WAY == 3 else [D[3], 2**.5*D[4], D[5]] if WAY == 2 else [D[1], D[2]]; s.R = sum(v.T@sp.diags(w)@v for v in dd)+1e-6*sum(D[j].T@sp.diags(w)@D[j] for j in (3, 4, 5)); s.R4 = sum(D[j].T@sp.diags(w)@D[j] for j in (1, 2))+4*D[0].T@sp.diags(w)@D[0]; s.c = s.fit(Q, base.fwd(Q), w)
    def mat(s, X):
        I, T = tens(s.ks, (3, 3), X[:, 0], X[:, 1]); r = np.repeat(np.arange(len(X)), I.shape[1]); return [sp.csr_matrix((T[k].ravel(), (r, I.ravel())), (len(X), s.m)) for k in range(6)]
    def coarse(s, X): a, b = X[:, 0], X[:, 1]; return np.stack([a**i*b**j for i in range(4) for j in range(2)], 1)
    def fit(s, X, v, w, lam=float(os.environ.get('LAM', 1e-11))):
        M = s.mat(X)[0]
        if WAY == 4:
            C = s.coarse(X); c = np.linalg.solve((C.T*w)@C, (C.T*w)@v)
            if not hasattr(s, 'Cp'): g = s.S; Mg = s.mat(g)[0]; s.Cp = sla.spsolve((Mg.T@Mg+1e-13*sp.eye(s.m)).tocsc(), Mg.T@s.coarse(g))   # the coarse part as splines, exact
            return s.Cp@c+sla.spsolve((M.T@sp.diags(w)@M+1e-7*s.R4+1e-15*sp.eye(s.m)).tocsc(), M.T@(w[:, None]*(v-C@c)))
        return sla.spsolve((M.T@sp.diags(w)@M+lam*s.R+1e-15*sp.eye(s.m)).tocsc(), M.T@(w[:, None]*v))
    def copy(s): o = object.__new__(type(s)); o.__dict__ = dict(s.__dict__); return o
    def fwd(s, X): return s.mat(X)[0]@s.c
    def jets(s, X): return [m@s.c for m in s.mat(X)]
    def F(s, X): j = s.jets(X); return np.stack([j[1], j[2]], 2)
    def inv(s, x):
        P = s.fwd(s.S); d, i = cKDTree(P).query(x); X = s.S[i].copy(); far = d > .6; X[far] = 99.; q = np.flatnonzero(~far)
        for _ in range(9): j = s.jets(np.clip(X[q], -s.L, s.L)); J = np.stack([j[1], j[2]], 2); X[q] += np.clip(np.linalg.solve(J, (x[q]-j[0])[..., None])[..., 0], -.3, .3); X[q] = np.clip(X[q], -s.L, s.L)
        bad = np.hypot(*(s.fwd(X[q])-x[q]).T) > 1e-8; X[q[bad]] = 99.; a, b = np.zeros((6, len(x))), np.zeros((6, len(x))); a[0], b[0] = X[:, 0], X[:, 1]; a[1] = b[2] = 1.; q = q[~bad]; j = s.jets(X[q]); J = np.linalg.inv(np.stack([j[1], j[2]], 2)); M = np.stack([np.stack([j[3], j[4]], 2), np.stack([j[4], j[5]], 2)], 3)  # J[X_a, x_i]; M[x_i, X_a, X_b]
        N = -np.einsum('nai,nibc,nbj,nck->najk', J, M, J, J)
        for o, k in ((a, 0), (b, 1)): o[1, q] = J[:, k, 0]; o[2, q] = J[:, k, 1]; o[3, q] = N[:, k, 0, 0]; o[4, q] = N[:, k, 0, 1]; o[5, q] = N[:, k, 1, 1]
        return a, b
PR = np.array([[0., 0.], [1., 0.], [-1., 0.], [0., .25], [0., -.25]])   # read at: middle, tips, top and bottom of the middle
def readout(v): return [*v[0], (v[1, 1]-v[2, 1])/2, (v[1, 1]+v[2, 1])/2-v[0, 1]]         # speed of the middle (2), tips' turning, tips' bending speed
def coat(steps, dt, f, amp, ng, th=.2, rec=None, off=(.37, .21)):
    base = Rigid((3.9, 3.05), th); mp = SplineMap(base, (A/2, H/2), h=MH); sh = boxshape(A, H); ub = None; old = None; o = []; W = 0.; E0 = None
    for n in range(steps):
        b = Body(sh, mp, 1., hb=.5*f, p=(4, 3), near=(.15, .05, .0167), rho=DRHO/dt); sc = Scene([b], h=f, rho=RHO/dt, off=off); X, w0, ins = rest(b, ng, 1.6, .3)
        x, w, lab = fixedpts(sc, ng, wo=1.6); nb = len(x); i = np.flatnonzero(lab == 1); Xb = X[ins]; F = np.zeros((len(x), 2, 2)); Fb = mp.F(Xb); F[i] = Fb; wb = w[i]     # body points come first in the order of the rest list
        w[i] = w0[ins]*1.0; w[i] *= np.linalg.det(Fb); wb = w[i]; uo = np.zeros((len(x), 2))
        if old is not None: k = lab == 0; uo[k] = old.vel(x[k])[:, :, -1]; uo[i] = ub
        fb = force(Xb, (n+1)*dt, amp); sc.assemble(x, w, lab, [], uold=lambda q: uo[q], el=dict(F=F, G=G, Gdt=G*dt))
        g = sc.rows(x[i]); sc.F[:, -1] += g[1].T@(wb*fb[:, 0])-g[0].T@(wb*fb[:, 1]); sc.solve(); c = sc.c[:, -1]; ub = np.stack([g[1]@c, -(g[0]@c)], 1); v = sc.vel(mp.fwd(PR))[:, :, -1]
        new = mp.copy(); new.c = mp.c+dt*mp.fit(Xb, ub, w0[ins]); P = new.fwd(PR); o.append(dict(v=readout(v), x=P[0].tolist(), bend=float((P[1]+P[2]-2*P[0])@np.array([-(P[1]-P[2])[1], (P[1]-P[2])[0]])/np.hypot(*(P[1]-P[2]))/2), area=float((w0[ins]*np.linalg.det(new.F(Xb))).sum()/(A*H)), fitgap=float(abs(new.fwd(Xb)-mp.fwd(Xb)-dt*ub).max()), n=sc.nlive, res=sc.res))
        # energy: kinetic of all, stretch, loss, work
        u = np.zeros((len(x), 2)); gx, gy, xx, xy, yy, _ = sc.rows(x); u = np.stack([gy@c, -(gx@c)], 1); m = np.where(lab == 1, RHO+DRHO, RHO); ke = .5*(w*m)@(u**2).sum(1); ko = .5*(w*m)@(uo**2).sum(1); Fn = new.F(Xb); se = .5*G*(w0[ins]@((Fn**2).sum((1, 2))-2)); so = .5*G*(w0[ins]@((Fb**2).sum((1, 2))-2)); loss = dt*(w@(4*(xy@c)**2+((yy-xx)@c)**2)); wk = dt*(wb@(fb*ub).sum(1)); o[-1]['made'] = float((ke-ko+se-so+loss-wk)); o[-1]['ke'] = float(ke); old = sc; mp = new
    return o
def tri(steps, dt, q, amp, th=.2):
    import triangle as tr
    base = Rigid((3.9, 3.05), th); sh = boxshape(A, H); room = (8., 6.); hs = .06*q; P = cap(sh.poly, hs); V0, T0, _ = _bodymesh(P, hs, tr); nb = len(P); D = V0.copy(); x = base.fwd(V0); r, w = trirule(4); L = FEM.p2(r)[2]; Xq = np.einsum('ql,tla->tqa', L, V0[T0]); F = np.broadcast_to(np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]), (len(T0), len(w), 2, 2)).copy(); ub = np.zeros((len(T0), len(w), 2)); old = None; o = []
    from truth import at
    from types import SimpleNamespace as NS
    sc = NS(b=[NS(mu=1., rho=DRHO/dt)], room=room, mu=1., rho=RHO/dt); pr = [int(np.hypot(*(V0-p).T).argmin()) for p in PR]
    U = np.zeros((len(x), 2)); gX = f0 = None; ar = lambda x: float(((x[T0[:, 1], 0]-x[T0[:, 0], 0])*(x[T0[:, 2], 1]-x[T0[:, 0], 1])-(x[T0[:, 1], 1]-x[T0[:, 0], 1])*(x[T0[:, 2], 0]-x[T0[:, 0], 0])).sum()/2); a0 = ar(x); gm = np.zeros((len(T0), len(w), 2, 2)); I2 = np.eye(2)
    for n in range(steps):
        x0, F0, u0 = x, F, ub
        for ps in range(max(MID, 1)):              # pose of the solve: x0 + dt/2 U, U from the pass before (first: from the step before)
            h = dt/2 if MID else 0.; xm = x0+h*U; Fm = np.linalg.solve(I2-h*gm, F0) if MID and ps else F0+h*np.einsum('tqab,tqbc->tqac', gm, F0); Ul = U
            Vf, Tf = _fluidmesh(xm[:nb], room, hs, q, tr); k = cKDTree(Vf).query(xm[:nb]); assert k[0].max() < 1e-9; mp = np.full(len(Vf), -1); mp[k[1]] = np.arange(nb); new = mp < 0; mp[new] = len(xm)+np.arange(new.sum()); V = np.r_[xm, Vf[new]]; T = np.r_[T0, mp[Tf]]; lab = np.r_[np.ones(len(T0), int), np.zeros(len(Tf), int)]
            ne = len(T0); xq = np.einsum('ql,tla->tqa', L, V[T]); uo = np.zeros((len(T), len(w), 2)); uo[:ne] = u0
            if old is not None: uo[ne:] = np.nan_to_num(at(old, xq[ne:].reshape(-1, 2))[:, :, 0]).reshape(-1, len(w), 2)
            fb = force(Xq.reshape(-1, 2), (n+1)*dt, amp).reshape(ne, -1, 2); mm = np.r_[np.full(ne, (RHO+DRHO)/dt), np.full(len(Tf), RHO/dt)]; uu = uo.copy(); uu[:ne] += fb/mm[:ne, None, None]    # told force enters like an old speed
            f = FEM(sc, (V, T, lab), [], uold=lambda x_, l_: uu.reshape(-1, 2), el=dict(t=np.arange(ne), B=np.einsum('tqab,tqcb->tqac', Fm, Fm), S=np.einsum('tqab,tqcb->tqac', F0, Fm), G=G, Gdt=G*(h or dt), **(dict(Fm=Fm, F0=F0) if SY and MID else {}))); z = f.z[:, 0]; Ua = np.stack([z[:f.N], z[f.N:2*f.N]], 1); ub = np.einsum('qi,tia->tqa', f.B, Ua[f.G[:ne]]); gm = np.einsum('tqib,tia->tqab', f.g[:ne], Ua[f.G[:ne]]); U = Ua[:len(x0)]
        F = F0+dt*np.einsum('tqab,tqbc->tqac', gm, Fm); v = U[pr]; x = x0+dt*U; p = x[pr]; o.append(dict(v=readout(v), x=p[0].tolist(), bend=float((p[1]+p[2]-2*p[0])@np.array([-(p[1]-p[2])[1], (p[1]-p[2])[0]])/np.hypot(*(p[1]-p[2]))/2), n=f.n, area=ar(x)/a0, miss=float(dt/2*abs(U-Ul).max()))); old = f
    return o
def _bodymesh(P, hs, tr):
    n = len(P); pt = np.r_[P, PR[[0]]]; t = tr.triangulate(dict(vertices=pt, segments=np.stack([np.arange(n), (np.arange(n)+1) % n], 1)), 'pq30YYa%g' % (.5*hs**2)); return t['vertices'], t['triangles'], None
def _fluidmesh(B, room, hs, q, tr):
    n = len(B); c = cap(np.array([[0, 0], [room[0], 0], [room[0], room[1]], [0, room[1]]], float), .4*q); m = len(c); d = dict(vertices=np.r_[c, B], segments=np.r_[np.stack([np.arange(m), (np.arange(m)+1) % m], 1), np.stack([np.arange(n), (np.arange(n)+1) % n], 1)+m], holes=[_inpoint(B).tolist()]); t = tr.triangulate(d, 'pq28YY'); T = cKDTree(B)
    for _ in range(14):
        v, e = t['vertices'], t['triangles']; k = v[e]; ar = abs((k[:, 1, 0]-k[:, 0, 0])*(k[:, 2, 1]-k[:, 0, 1])-(k[:, 1, 1]-k[:, 0, 1])*(k[:, 2, 0]-k[:, 0, 0]))/2; want = .45*np.minimum(.4*q, hs*.8+.3*T.query(k.mean(1))[0])**2; bad = ar > want
        if not bad.any(): break
        d = dict(vertices=v, triangles=e, segments=t['segments'], holes=d['holes'], triangle_max_area=np.where(bad, want, -1.)[:, None]); t = tr.triangulate(d, 'rpq28YYa')
    return t['vertices'], t['triangles']
if __name__ == '__main__':
    out = open(sys.argv[1], 'a')
    for t in sys.argv[2:]:
        who, n, dt, z, amp, *r = t.split(':'); s = time.time(); o = coat(int(n), float(dt), float(z), float(amp), int(r[0]) if r else 6) if who == 'coat' else tri(int(n), float(dt), float(z), float(amp)); d = dict(task=t, sec=round(time.time()-s), steps=o); out.write(json.dumps(d)+'\n'); out.flush(); print(t, d['sec'], 's', {k: np.round(v, 5).tolist() for k, v in o[-1].items()}, flush=True)
