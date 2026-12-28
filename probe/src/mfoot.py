"""Dense march of a soft bar in form foot (own momentum and stretch), same case and read-outs as march.py (seat R7ACO's; its triangles are the truth).
python mfoot.py OUT steps:dt:cell:amp:ng ..."""
import sys, json, time
from march import *
from look import *
class BMap(SplineMap):
    """x(X) as splines on the body and a thin margin only; nothing is continued into the water"""
    def __init__(s, base, half): super().__init__(base, half, reach=float(os.environ.get('MR', .3)), h=float(os.environ.get('MHB', .25)))
    def inv(s, x):                                 # searched on the body itself only (the margin beyond it is never asked for)
        b = s.half+.02; k = (abs(s.S) <= s.half+1e-9).all(1) if not hasattr(s, 'S2') else None
        if k is not None: g = [np.linspace(-h, h, max(3, round(2*h/.06)+1)) for h in s.half]; s.S2 = np.stack(np.meshgrid(*g, indexing='ij'), -1).reshape(-1, 2)
        X = s.S2[cKDTree(s.fwd(s.S2)).query(x)[1]].copy()
        for _ in range(12): j = s.jets(X); J = np.stack([j[1], j[2]], 2); X = np.clip(X+np.clip(np.linalg.solve(J, (x-j[0])[..., None])[..., 0], -.05, .05), -b, b)
        r = np.hypot(*(s.fwd(X)-x).T).max() if len(x) else 0.
        if r > 1e-6: raise ValueError('map not inverted: %.1e' % r)
        return s.back(X)
    def back(s, X):                                # jets of the rest place at known rest places
        j = s.jets(X); J = np.linalg.inv(np.stack([j[1], j[2]], 2)); M = np.stack([np.stack([j[3], j[4]], 2), np.stack([j[4], j[5]], 2)], 3); N = -np.einsum('nai,nibc,nbj,nck->najk', J, M, J, J); o = np.ones(len(X)); return [np.stack([X[:, k], J[:, k, 0], J[:, k, 1], N[:, k, 0, 0], N[:, k, 0, 1], N[:, k, 1, 1]]) for k in (0, 1)]
def inside(P, x): return Shape(P).inside(x[:, 0], x[:, 1])
def run(o, steps, dt, f, amp, ng, th=.2, off=eval(os.environ.get('OFF', '(.37, .21)'))):
    base = Rigid((3.9, 3.05), th); mp = BMap(base, (A/2, H/2)); sh = boxshape(A, H); g = [gauss(np.linspace(-a/2, a/2, max(2, round(a/(.25*f)))+1), ng) for a in (A, H)]; X = np.stack(np.meshgrid(g[0][0], g[1][0], indexing='ij'), -1).reshape(-1, 2); w0 = np.outer(g[0][1], g[1][1]).ravel(); nb = len(X); ub = np.zeros((nb, 2)); old = None; Fc = mp.F(X); ga = np.zeros((nb, 2, 2)); I2 = np.eye(2); CF = int(os.environ.get('CF', 1))   # CF: stretch carried at the body's points (as the truth does); 0: read from the fitted map
    for n in range(steps):
      u0, ul = ub, ub
      for ps in range(max(MID, 1)):                # MID passes: pose and stretch at the middle of the step (r7car's place); 0: pose at the start, stretch at the end
        h = dt/2 if MID else 0.; mm_ = mp.copy(); mm_.c = mp.c+h*mp.fit(X, ub, w0) if MID else mp.c; ul = ub
        b = Foot(sh, mm_, 1., hb=.5*f, seg=.05, rho=DRHO/dt, loc=f, cuts=eval(os.environ.get('CUTS', '()'))); sc = FScene([b], h=f, rho=RHO/dt, off=off); W = [b.world()]; x, w, lab = mpts(msh(sc, W, .45, .08, .35*min(1, 1.4*f), .004, .8, 2.5), ng); k = lab == 0; F0, F = (Fc, np.linalg.solve(I2-h*ga, Fc)) if CF else (mp.F(X), mm_.F(X)); wb = w0*np.linalg.det(F); xb, wf, xf = mm_.fwd(X), w[k], x[k]
        x = np.r_[xb, xf]; w = np.r_[wb, wf]; wm = np.r_[w0, wf]; lab = np.r_[np.ones(nb, int), np.zeros(len(xf), int)]; uo = np.zeros((len(x), 2)); uo[:nb] = u0          # wm: matter counted in the rest shape
        if old is not None: uo[nb:] = old.vel(xf)
        fb = force(X, (n+1)*dt, amp); K, R = 0, np.zeros((sc.N, 1)); hold = []; Gdt = G*(h or dt)
        for q in np.array_split(np.arange(len(x)), max(1, len(x)//6000)):
            t = np.flatnonzero(lab[q] == 1); r = sc.rows(x[q], lab[q], X[q[t]]); gx, gy, xx, xy, yy, _ = r; m = np.where(lab[q] == 1, RHO+DRHO, RHO)/dt; a = np.sqrt(w[q]); d_ = np.sqrt(wm[q]*m); rows = [sp.diags(2*a)@xy, sp.diags(a)@(yy-xx), sp.diags(d_)@gx, sp.diags(d_)@gy]
            if len(t) and MID and SY: f_, e_ = F[q[t]], F0[q[t]]; a_ = np.sqrt(w0[q[t]]*Gdt); dg = lambda v: sp.diags(v); Xx, Y, Z = xx[t], xy[t], yy[t]; E1 = dg(f_[:, 0, 0]+f_[:, 1, 1])@Y+dg(f_[:, 1, 0])@Z+dg(f_[:, 0, 1])@Xx; E2 = dg(f_[:, 0, 1]-f_[:, 1, 0])@Y+dg(f_[:, 1, 1])@Z-dg(f_[:, 0, 0])@Xx; rows += [dg(a_)@E1, dg(a_)@E2]; R[:, 0] -= E1.T@(G*w0[q[t]]*(e_[:, 0, 0]-e_[:, 1, 1]))+E2.T@(G*w0[q[t]]*(e_[:, 0, 1]+e_[:, 1, 0])); R[:, 0] += gy[t].T@(w0[q[t]]*fb[q[t], 0])-gx[t].T@(w0[q[t]]*fb[q[t], 1])
            elif len(t): f_ = F[q[t]]; a_ = np.sqrt(w0[q[t]]*Gdt); dg = lambda v: sp.diags(v); Xx, Y, Z = xx[t], xy[t], yy[t]; rows += [dg(a_)@(dg(f_[:, 0, k])@Y+dg(f_[:, 1, k])@Z) for k in (0, 1)]+[-dg(a_)@(dg(f_[:, 0, k])@Xx+dg(f_[:, 1, k])@Y) for k in (0, 1)]; B_ = np.einsum('nab,ncb->nac', F0[q[t]], f_); g_ = -G*w0[q[t]]; R[:, 0] += Y.T@(g_*(B_[:, 0, 0]-B_[:, 1, 1]))+Z.T@(g_*B_[:, 0, 1])-Xx.T@(g_*B_[:, 1, 0]); R[:, 0] += gy[t].T@(w0[q[t]]*fb[q[t], 0])-gx[t].T@(w0[q[t]]*fb[q[t], 1])
            v = uo[q]*(wm[q]*m)[:, None]; R[:, 0] += gy.T@v[:, 0]-gx.T@v[:, 1]; M = sp.vstack(rows).tocsr(); K = K+(M.T@M).toarray(); hold.append(r)
        sc.K, sc.F = K, R; sc.solve(); c = sc.c[:, 0]; u = np.concatenate([np.stack([r[1]@c, -(r[0]@c)], 1) for r in hold]); s2 = np.concatenate([4*(r[3]@c)**2+((r[4]-r[2])@c)**2 for r in hold]); ub = u[:nb]; xx, xy, yy = [np.concatenate([r[k_]@c for r in hold])[:nb] for k_ in (2, 3, 4)]; ga = np.stack([np.stack([xy, yy], 1), np.stack([-xx, -xy], 1)], 1)
      new = mp.copy(); new.c = mp.c+dt*mp.fit(X, ub, w0); P = new.fwd(PR); pv = sc.rows(mm_.fwd(PR), np.ones(len(PR), int), PR); v = np.stack([pv[1]@c, -(pv[0]@c)], 1); Fn = Fc+dt*np.einsum('nab,nbc->nac', ga, F) if CF else new.F(X); Fc = Fn
      m = np.where(lab == 1, RHO+DRHO, RHO); ke, ko = [.5*(wm*m)@(z**2).sum(1) for z in (u, uo)]; se, so = [.5*G*(w0@((z**2).sum((1, 2))-2)) for z in (Fn, F0)]
      o.append(dict(v=readout(v), x=P[0].tolist(), bend=float((P[1]+P[2]-2*P[0])@np.array([-(P[1]-P[2])[1], (P[1]-P[2])[0]])/np.hypot(*(P[1]-P[2]))/2), area=float((w0*np.linalg.det(new.F(X))).sum()/(A*H)), detmin=float(np.linalg.det(Fn).min()), fitgap=float(abs(new.fwd(X)-mp.fwd(X)-dt*ub).max()), miss=float(dt/2*abs(ub-ul).max()), made=float(ke-ko+se-so+dt*(w@s2)-dt*(w0@(fb*ub).sum(1))), ke=float(ke), se=float(se), n=sc.nlive, res=sc.res, pts=len(x))); old = Old(sc, c, b, mm_); mp = new
      if '-v' in sys.argv: print(n, {k: np.round(z, 5).tolist() for k, z in o[-1].items()}, flush=True)
class Old:                                         # last step's speed anywhere
    def __init__(s, sc, c, b, mp): s.sc, s.c, s.b, s.mp = sc, c, b, mp
    def vel(s, x):
        lab = inside(s.b.P, x).astype(int); o = []
        for q in np.array_split(np.arange(len(x)), max(1, len(x)//6000)): r = s.sc.rows(x[q], lab[q]); o.append(np.stack([r[1]@s.c, -(r[0]@s.c)], 1))
        return np.concatenate(o)
if __name__ == '__main__':
    out = open(sys.argv[1], 'a')
    for t in sys.argv[2:]:
        if t == '-v': continue
        n, dt, z, amp, ng = t.split(':'); s = time.time(); o = []
        try: run(o, int(n), float(dt), float(z), float(amp), int(ng))
        except Exception as e: print('STOPPED at step', len(o), repr(e), flush=True)
        out.write(json.dumps(dict(task='foot:'+t, sec=round(time.time()-s), steps=o))+'\n'); out.flush(); print(t, round(time.time()-s), 's', {k: np.round(v, 5).tolist() for k, v in o[-1].items()}, flush=True)
