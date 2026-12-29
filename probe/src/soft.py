"""march of ONE soft body (stored stretch, own momentum) that wears its grid, in dense fluid that carries itself. Two shares (3/4 mirrored, 1/4 plain), each solved at its own middle place (r7car's frozen rule);
stretch energy G/2 (|F|^2 - 2 det F) (r7ate). python soft.py OUT.json case=blocksoft dt=.05 f=1"""
import sys, json, math, time, os, numpy as np, scipy.sparse as sp, scipy.linalg as la
from core import *
from coat import gauss, thirds
from smap import SplineMap
from pmap import Map
CASE = dict(blocksoft=((2.6, 2.1), 1.4, .9, 300.), blockstiff=((2.6, 2.1), 1.4, .9, 3000.), barsoft=((3.1, 1.9), 2.4, .3, 3000.), barstiff=((3.1, 1.9), 2.4, .3, 30000.))
def load(case):
    g = lambda t: math.sin(math.pi*t/.6)**2 if t < .6 else 0.
    if case[:2] == 'bl': return lambda B, t: g(t)*np.stack([220+330*B[:, 1], 40+60*B[:, 0]], 1)
    return lambda B, t: g(t)*np.stack([0*B[:, 0], 30-600*np.cos(np.pi*B[:, 0]/1.2)], 1)
class Flow:                                        # a solved flow, at its own place
    def __init__(s, sc, c): s.sc, s.c = sc, c
    def __call__(s, x):
        i = np.flatnonzero(((x > 0) & (x < s.sc.room)).all(1)); o = np.zeros((len(x), 2))
        for q in np.array_split(i, max(1, len(i)//6000)):
            if len(q): r = s.sc.rows(x[q]); o[q] = np.stack([r[1]@s.c, -(r[0]@s.c)], 1)
        return o
def grads(r, c): return np.stack([np.stack([r[3]@c, r[4]@c], 1), np.stack([-(r[2]@c), -(r[3]@c)], 1)], 1)   # slope of the speed (n, 2, 2)
def middle(x, g, T, tol=1e-7, mx=30):              # Y + T/2 g(Y) = x
    Y = x-T/2*g(x); j = np.arange(len(x))
    for _ in range(mx):
        Z = x[j]-T/2*g(Y[j]); d = np.abs(Z-Y[j]).max(1); Y[j] = Z; j = j[d > tol]
        if not len(j): break
    return Y
def restpts(b, ng, wo): g = [gauss(np.r_[e[0]-(wo-b.w), e, e[-1]+(wo-b.w)], ng) for e in b.br]; X = np.stack(np.meshgrid(g[0][0], g[1][0], indexing='ij'), -1).reshape(-1, 2); return X, np.outer(g[0][1], g[1][1]).ravel(), (abs(X) < b.sh.box[1]).all(1)
class _wide:
    def __init__(s, b, wo): s.b, s.wo, s.n = b, wo, 0; s.mp = b.mp; s.lo, s.hi = b.sh.box[0]-wo, b.sh.box[1]+wo
    def ingrid(s, X, Y): return (X > s.lo[0]) & (X < s.hi[0]) & (Y > s.lo[1]) & (Y < s.hi[1])
    def q(s, X, Y): return jq(s.b.sh.out(X, Y), s.wo)
def points(sc, b, m, X, w0, ins, ng, wo):
    """body points (weights of the rest shape: volume kept), coat points riding (weights x area ratio of the map x smooth share), the room's own"""
    S = Scene([_wide(b, wo)], sc.room, sc.h, rule='p', wz=1.); Xc = X[~ins]; x = m.fwd(Xc); k = ((x > 1e-9) & (x < np.array(sc.room)-1e-9)).all(1); Xc, x = Xc[k], x[k]; J = np.linalg.det(m.F(Xc)); w = w0[~ins][k]*J*S.shares(x)[0][0][0]
    g = [gauss(np.unique(k), ng) for k in sc.kr]; y = np.stack(np.meshgrid(g[0][0], g[1][0], indexing='ij'), -1).reshape(-1, 2); wy = np.outer(g[0][1], g[1][1]).ravel(); R = b.mp.inv(y); wy = wy*(b.sh.out(R[0][0], R[1][0])[0] > 0)*(1-S.shares(y)[0][0][0]); k = wy > 1e-15; j = w > 0; nb = int(ins.sum()); return np.concatenate([m.fwd(X[ins]), x[j], y[k]]), np.r_[w0[ins], w[j], wy[k]], np.r_[np.ones(nb, int), np.zeros(int(j.sum()+k.sum()), int)], float(J.min())
def main(out, kw):
    a = dict(dict(case='blocksoft', dt='.05', share='.25', f='1', ng='6', its='8', tol='3e-4', T='1.5', rho='100', off='.37,.21', mh='.25', px='4', lay='', pay='1e-6', rig='rest'), **kw); dt, e, f, rho, T_ = (float(a[k]) for k in ('dt', 'share', 'f', 'rho', 'T')); ng = int(a['ng']); c0, lx, ly, G = CASE[a['case']]; room = np.array([6., 4.]); off = [float(v) for v in a['off'].split(',')]; L = load(a['case'])
    lay = float(a['lay']) if a['lay'] else (e*dt/rho)**.5; wl = thirds(f, lay); near = wl[1:]
    sh = boxshape(lx, ly); base = Rigid(c0, 0.); mp = Map(base, (lx/2, ly/2), h=float(a['mh'])).price(float(a['pay']), a['rig']) if float(a['pay']) else SplineMap(base, (lx/2, ly/2), h=float(a['mh'])); body = lambda m: Body(sh, m, 1e-9, hb=.5*f, p=(int(a['px']), 3), near=tuple(near), w=1.*f); b0 = body(mp); X, w0, ins = restpts(b0, ng, 1.6*f); Xb, V = X[ins], w0[ins]; nb = len(V); A = V.sum()
    x = base.fwd(Xb); v = np.zeros((nb, 2)); F = np.broadcast_to(np.eye(2), (nb, 2, 2)).copy(); at = lambda y: np.zeros((len(y), 2)); g = None; Gk = np.zeros((nb, 2, 2)); ub = np.zeros((nb, 2)); sums = dict(lost=0., work=0., num=0.); rows = []; t = 0.; t0 = time.time(); PR = dict(p00=(-1, -1), p10=(1, -1), p11=(1, 1), p01=(-1, 1)); Kold = 0.; Eold = 0.; r_ = {}
    proj = lambda M: np.stack([M[..., 0, 0]-M[..., 1, 1], M[..., 0, 1]+M[..., 1, 0]], -1)
    def share(T, mir):
        nonlocal mp, x, v, F, at, g, Gk, ub, t
        tm = T/2 if mir else T; fb = L(Xb, t+T/2)
        for k in range(int(a['its'])):
            m = mp.copy(); m.c = mp.c+mp.fit(Xb, T/2*ub, V); b = body(m); sc = Scene([b], room=room, h=f, off=off, rho=rho/tm, wl=wl); xq, wq, lab, jm = points(sc, b, m, X, w0, ins, ng, 1.6*f); i = np.arange(nb); fl = np.arange(nb, len(xq))
            wold = np.zeros((len(xq), 2)); wold[i] = v; y = xq[fl]; wold[fl] = at(y-(T/2*g(y) if g else 0))
            Mk = np.linalg.solve(np.eye(2)-T/2*Gk, F)
            sc.assemble(xq, wq, lab, [], uold=lambda q: wold[q]); rw = sc.rows(xq[i]); gx, gy, xx, xy, yy = rw[:5]; d = lambda z: sp.diags(z); M = Mk
            P = [d(M[:, 0, 0])@xy+d(M[:, 1, 0])@yy+d(M[:, 0, 1])@xx+d(M[:, 1, 1])@xy, d(M[:, 0, 1])@xy+d(M[:, 1, 1])@yy-d(M[:, 0, 0])@xx-d(M[:, 1, 0])@xy]; P0 = proj(F); K = sc.K
            for j in (0, 1): K = K+(G*tm)*(P[j].T@d(V)@P[j]); 
            Fv = sc.F[:, -1]+gy.T@(V*fb[:, 0])-gx.T@(V*fb[:, 1])
            # stress at the middle: P(F0 + T/2 L M); in the plain share once more T/2: implicit factor T/2 or T
            for j in (0, 1): Fv = Fv-G*(P[j].T@(V*P0[:, j]))
            sc.K, sc.F = K.tocsr(), Fv[:, None]; sc.solve(); c = sc.c[:, 0]; un = np.stack([gy@c, -(gx@c)], 1); Gn = grads(rw, c); ch = max(np.abs(un-ub).max(), 0); ub, Gk = un, Gn; g = Flow(sc, c)
            if ch < float(a['tol'])*max(1e-3, np.abs(ub).max())*10: break
        r = sc.rows(xq); u = np.stack([r[1]@c, -(r[0]@c)], 1); unew = 2*u-wold if mir else u; kin = .5*rho*float(wq@(unew**2).sum(1)); rub = T*float(wq[fl]@(4*(r[3]@c)[fl]**2+((r[4]-r[2])@c)[fl]**2)); num = 0. if mir else .5*rho*float(wq@((u-wold)**2).sum(1)); work = T*float(V@(ub*fb).sum(1)); I = np.eye(2); Fm = np.linalg.solve(I-T/2*Gk, F); F1 = Fm+T/2*Gk@Fm; W = lambda F: .5*G*float(V@(proj(F)**2).sum(1)); de = W(F1)-W(F)
        spl = 0. if mir else G*T*T/2*float(V@(proj(Gk@Fm)**2).sum(1))
        x = x+T*ub; m1 = mp.copy(); m1.c = 2*m.c-mp.c; mp = m1; v = 2*ub-v if mir else ub.copy(); F = F1; old, gg, TT = at, g, T; at = (lambda y: (lambda Y: 2*gg(Y)-old(2*Y-y))(middle(y, gg, TT))) if mir else (lambda y: gg(middle(y, gg, TT))); t += T
        return dict(kin=kin, rub=rub, num=num, work=work, spl=spl, it=k+1, ch=float(ch), n=sc.nlive, npt=len(xq), dmin=jm, res=sc.res, W=W(F1), area=float(wq.sum()/room.prod()-1))
    for n in range(int(round(T_/dt))):
        q = [share((1-e)*dt, True), share(e*dt, False)]; mv = lambda z: V@z/A; ks = .5*rho*float(V@(v**2).sum(1)); sums['lost'] += sum(z['rub'] for z in q); sums['work'] += sum(z['work'] for z in q); sums['num'] += sum(z['num']+z['spl'] for z in q); K = q[1]['kin']; E = q[1]['W']; bal = K+E-Kold-Eold+sum(z['rub']+z['num']+z['spl']-z['work'] for z in q); Kold, Eold = K, E; Fm = np.einsum('n,nij->ij', V, F)/A; pc = {k: mp.fwd(np.array([[p[0]*lx/2, p[1]*ly/2]]))[0] for k, p in PR.items()}
        o = dict(t=t, cx=mv(x[:, 0]), cy=mv(x[:, 1]), vx=mv(v[:, 0]), vy=mv(v[:, 1]), Fxx=Fm[0, 0], Fxy=Fm[0, 1], Fyx=Fm[1, 0], Fyy=Fm[1, 1], K_solid=ks, K_fluid=K-ks, E_stretch=E, **sums, bal=bal, it=sum(z['it'] for z in q), ch=max(z['ch'] for z in q), n=q[1]['n'], npt=q[1]['npt'], dmin=min(z['dmin'] for z in q), det=float(np.abs(np.linalg.det(F)-1).max()), mapgap=float(np.abs(mp.fwd(Xb)-x).max()), area=q[1]['area'], res=q[1]['res'], sec=time.time()-t0, **{k+'xy'[j]: pc[k][j] for k in pc for j in (0, 1)}); o = {k: float(z) for k, z in o.items()}; rows.append(o); json.dump(dict(args=a, rows=rows), open(out, 'w')); print(' '.join('%s %.4g' % (k, o[k]) for k in ('t', 'cx', 'cy', 'vx', 'vy', 'Fxx', 'Fxy', 'K_fluid', 'E_stretch', 'lost', 'work', 'num', 'bal', 'it', 'ch', 'n', 'npt', 'dmin', 'det', 'mapgap', 'area', 'sec')), flush=True)
if __name__ == '__main__': main(sys.argv[1], dict(z.split('=') for z in sys.argv[2:]))
