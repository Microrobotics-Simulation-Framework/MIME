"""March of ONE soft body whose stuff is a list of laws (laws.py), in dense fluid of constant volume that carries itself; the coat of r7com (core, coat, smap: unchanged), its two shares and middle places.
New here: velocity functions v = b x rest splines x room directions inside the body (b = pi / outline integral of dl/r^2: 0 at the face, free slope), laid out only if a law wants 'rest'.
python vm.py OUT.json scene=push_1_100 dt=.05 h=1"""
import sys, json, math, time, types, numpy as np, scipy.sparse as sp, scipy.sparse.linalg
import scn, laws as W
from core import *
from coat import gauss, thirds
from smap import SplineMap
class Flow:                                        # a solved flow, at its own place (water's part: the potential)
    def __init__(s, sc, c): s.sc, s.c = sc, c
    def __call__(s, x):
        i = np.flatnonzero(((x > 0) & (x < s.sc.room)).all(1)); o = np.zeros((len(x), 2))
        for q in np.array_split(i, max(1, len(i)//6000)):
            if len(q): r = s.sc.rows(x[q]); o[q] = np.stack([r[1]@s.c, -(r[0]@s.c)], 1)
        return o
class Map(SplineMap):
    """the coat's map; a told increment = best rigid part + the rest, fitted on the body with a price on its slopes OUTSIDE the body (without a price the fit buys 1e-5 inside with slopes 35 times too large outside)"""
    def price(s, pay):
        g = [gauss(np.unique(np.r_[np.unique(k), -l, l]), 4) for k, l in zip(s.ks, s.half)]; Q = np.stack(np.meshgrid(g[0][0], g[1][0], indexing='ij'), -1).reshape(-1, 2); q = np.outer(g[0][1], g[1][1]).ravel(); D = s.mat(Q); o = sp.diags(q*(abs(Q) > s.half).any(1)); s.Q = [Q, D[0].T@sp.diags(q), s.lu((D[0].T@sp.diags(q)@D[0]).tocsc())]; s.pay = pay*(D[1].T@o@D[1]+D[2].T@o@D[2]); return s
    def lu(s, A): return sp.linalg.splu(A+1e-15*sp.eye(s.m, format='csc'))
    def told(s, X, v, w):
        A = w.sum(); c = w@X/A; u = w@v/A; y = X-c; om = (w@(y[:, 0]*(v-u)[:, 1]-y[:, 1]*(v-u)[:, 0]))/(w@(y**2).sum(1)); r = lambda x: u+om*np.stack([-(x-c)[:, 1], (x-c)[:, 0]], 1)
        if not hasattr(s, 'A'): M = s.mat(X)[0]; s.A = [M.T@sp.diags(w), s.lu((M.T@sp.diags(w)@M+s.pay).tocsc())]
        return s.Q[2].solve(s.Q[1]@r(s.Q[0]))+s.A[1].solve(s.A[0]@(v-r(X)))
    def copy(s): o = object.__new__(Map); o.__dict__ = dict(s.__dict__); return o
def middle(x, g, T, tol=1e-7, mx=30):              # Y + T/2 g(Y) = x
    Y = x-T/2*g(x); j = np.arange(len(x))
    for _ in range(mx):
        Z = x[j]-T/2*g(Y[j]); d = np.abs(Z-Y[j]).max(1); Y[j] = Z; j = j[d > tol]
        if not len(j): break
    return Y
class _wide:
    def __init__(s, b, wo): s.b, s.wo, s.n = b, wo, 0; s.mp = b.mp; s.lo, s.hi = b.sh.box[0]-wo, b.sh.box[1]+wo
    def ingrid(s, X, Y): return (X > s.lo[0]) & (X < s.hi[0]) & (Y > s.lo[1]) & (Y < s.hi[1])
    def q(s, X, Y): return jq(s.b.sh.out(X, Y), s.wo)
def grid(e, ng): g = [gauss(k, ng) for k in e]; return np.stack(np.meshgrid(g[0][0], g[1][0], indexing='ij'), -1).reshape(-1, 2), np.outer(g[0][1], g[1][1]).ravel()
def water(sc, b, m, Xc, w0, ng, wo):
    """coat points riding (weights x area ratio of the map x smooth share), the room's own (r7com's rule)"""
    S = Scene([_wide(b, wo)], sc.room, sc.h, rule='p', wz=1.); x = m.fwd(Xc); k = ((x > 1e-9) & (x < np.array(sc.room)-1e-9)).all(1); Xc, x = Xc[k], x[k]; J = np.linalg.det(m.F(Xc)); w = w0[k]*J*S.shares(x)[0][0][0]
    g = [gauss(np.unique(k), ng) for k in sc.kr]; y = np.stack(np.meshgrid(g[0][0], g[1][0], indexing='ij'), -1).reshape(-1, 2); wy = np.outer(g[0][1], g[1][1]).ravel(); R = b.mp.inv(y); wy = wy*(b.sh.out(R[0][0], R[1][0])[0] > 0)*(1-S.shares(y)[0][0][0]); k = wy > 1e-15; j = w > 0; return np.concatenate([x[j], y[k]]), np.r_[w[j], wy[k]], float(J.min())
def bee(X, P):
    """b = pi / integral of dl/r^2 over the outline P (rest), with its slopes"""
    f = np.zeros((3, len(X)))
    for a, e in zip(P, np.roll(P, -1, 0)):
        L = np.hypot(*(e-a)); t = (e-a)/L; n = np.array([-t[1], t[0]]); h = (X-a)@n; t1, t2 = (X-e)@t, (X-a)@t; g = np.arctan2(h*L, h*h+t1*t2)/h; r1, r2 = t1*t1+h*h, t2*t2+h*h; ft = 1/r2-1/r1; fd = -g/h-(t2/r2-t1/r1)/h; f += np.stack([g, ft*t[0]+fd*n[0], ft*t[1]+fd*n[1]])
    return np.pi/f[0], -np.pi*f[1]/f[0]**2, -np.pi*f[2]/f[0]**2
class Inner:
    """the volume-changing functions at the body's fixed points: values and rest slopes. cuts: rest places along X where the stuff changes (slopes may jump there)"""
    def __init__(s, X, P, br, cuts, p=3):
        ks = [np.array([e[0]]*(p+1)+[v for v in e[1:-1] for _ in range(p if q == 0 and any(abs(v-c) < 1e-9 for c in cuts) else 1)]+[e[-1]]*(p+1)) for q, e in enumerate(br)]
        I, T = tens(ks, (p, p), X[:, 0], X[:, 1]); b, bx, by = (v[:, None] for v in bee(X, P)); s.n = (len(ks[0])-p-1)*(len(ks[1])-p-1); r = np.repeat(np.arange(len(X)), I.shape[1]); g = lambda v: sp.csr_matrix((v.ravel(), (r, I.ravel())), (len(X), s.n)); s.N, s.X, s.Y = g(b*T[0]), g(b*T[1]+bx*T[0]), g(b*T[2]+by*T[0])
class Body1:
    """state at fixed rest points: X, V (rest weights), x, u, F; stuff: list of laws"""
def march(z, a, out=None, stuff=None):
    dt, e, f, rho = float(a['dt']), float(a['share']), float(a['h']), z['rho']; ng = int(a['ng']); room = np.array(z['room']); off = [float(v) for v in a['off'].split(',')]; h = np.array(z['h']); K = z['K']; two = K[0] != K[1]; cuts = [0.] if two else []; wo = 1.6*f
    wl = thirds(f, (e*dt/rho)**.5); sh = boxshape(*(2*h)); mp = Map(Rigid(z['c'], 0.), h, h=float(a['mh'])); mp = mp.price(float(a['pay'])) if float(a['pay']) else mp; mkb = lambda m: Body(sh, m, 0., hb=.5*f, p=(int(a['px']), 3), near=tuple(wl[1:]), w=1.*f); b0 = mkb(mp)
    bi = [np.unique(np.round(np.r_[[v for v in k if abs(v) <= l+1e-9], cuts if q == 0 else []], 12)) for q, (k, l) in enumerate(zip(b0.br, h))]; X, V = grid(bi, ng); Xc, w0 = grid([np.r_[k[0]-(wo-b0.w), k, k[-1]+(wo-b0.w)] for k in b0.br], ng); k = (abs(Xc) < h).all(1); Xc, w0 = Xc[~k], w0[~k]; nb, A = len(V), V.sum(); lf = X[:, 0] < 0
    if stuff is None: stuff = [W.Speed(z['rhos']), W.Shape(z['G'])]+([W.Volume(np.where(lf, *K))] if a['vol'] == '1' else [])+([W.Rub(float(a['mus']))] if float(a['mus']) else [])+[W.Push(z['f'])]
    inn = Inner(X, sh.poly, bi, cuts) if any('rest' in l.wants for l in stuff) else None; nv = inn.n if inn and a['v'] == '1' else 0
    st = dict(u=np.zeros((nb, 2)), F=np.broadcast_to(np.eye(2), (nb, 2, 2)).copy()); x = X+z['c']; at = lambda y: np.zeros((len(y), 2)); g = None; Gk = np.zeros((nb, 2, 2)); ub = uc = np.zeros((nb, 2)); curl = a['ride'] == 'curl' and nv > 0; t = 0.; t0 = time.time(); rows = []; sums = dict(lost=0., work=0., num=0.); Eold = 0.; ins = cap(np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])*h, .02); kin_ = 0.
    det = lambda F: F[:, 0, 0]*F[:, 1, 1]-F[:, 0, 1]*F[:, 1, 0]; ene = lambda l, y: .5*float(V@(l.k*sum(v*v for v in y)))
    def share(T, mir):
        nonlocal mp, x, at, g, Gk, ub, uc, t, st
        tm = T/2 if mir else T; fb = sum(l.f(X, t+T/2) for l in stuff if hasattr(l, 'f'))
        for k in range(int(a['its'])):
            m = mp.copy(); m.c = mp.c+(mp.told if hasattr(mp, 'pay') else mp.fit)(X, T/2*(uc if curl else ub), V); b = mkb(m); sc = Scene([b], room=room, h=f, off=off, rho=rho/tm, wl=wl); xq, wq, jm = water(sc, b, m, Xc, w0, ng, wo); wold = at(xq-(T/2*g(xq) if g else 0))
            sc.assemble(xq, wq, np.zeros(len(xq), int), [], uold=lambda q: wold[q]); xm = m.fwd(X); r = sc.rows(x+T/2*ub if curl else xm); q = types.SimpleNamespace(X=X, F=np.linalg.solve(np.eye(2)-T/2*Gk, st['F'])); q.J = det(q.F); S = [[r[3], r[4]], [-r[2], -r[3]]]; q.U = [r[1], -r[0]]
            if nv:
                Q = np.linalg.inv(q.F if curl else m.F(X)); d_ = sp.diags; o = sp.csr_matrix((nb, nv)); D = [d_(Q[:, 0, j])@inn.X+d_(Q[:, 1, j])@inn.Y for j in (0, 1)]; j2 = lambda M, v, c: sp.hstack([M]+([v, o] if c == 0 else [o, v])).tocsr(); q.U = [j2(q.U[c], inn.N, c) for c in (0, 1)]; S = [[j2(S[c][j], D[j], c) for j in (0, 1)] for c in (0, 1)]
            q.L = S; n = sc.N+2*nv; KK = sp.block_diag([sc.K, sp.csr_matrix((2*nv, 2*nv))]).tocsr(); F = np.r_[sc.F[:, -1], np.zeros(2*nv)]; put = []
            for l in stuff:                        # the one place where laws enter: a stored law, a rubbing law, a push
                if l.stores:
                    R = q.U if isinstance(l, W.Speed) else l.rate(q); y0 = l.y(st); wt = V*l.k*(1/tm if R is q.U else tm); to = y0 if R is q.U else [-v/tm for v in y0]; put.append((l, R, y0))
                    for M, v in zip(R, to): KK = KK+M.T@sp.diags(wt)@M; F += M.T@(wt*v)
                elif hasattr(l, 'rows'):
                    w_, R = l.rows(q); put.append((l, R, w_))
                    for M in R: KK = KK+M.T@sp.diags(V*w_)@M
            for c in (0, 1): F += q.U[c].T@(V*fb[:, c])
            sc.K, sc.F = KK.tocsr(), F[:, None]; sc.solve(it=int(a['ref'])); c = sc.c[:, 0]; un = np.stack([q.U[0]@c, q.U[1]@c], 1); Gk = np.stack([np.stack([S[i][j]@c for j in (0, 1)], 1) for i in (0, 1)], 1); ch = np.abs(un-ub).max(); ub = un; g = Flow(sc, c[:sc.N]); uc = g(xm) if curl else ub
            if ch < float(a['tol'])*max(1e-3, np.abs(ub).max())*10: break
        r = sc.rows(xq); cw = c[:sc.N]; u = np.stack([r[1]@cw, -(r[0]@cw)], 1); un = 2*u-wold if mir else u; Fm = np.linalg.solve(np.eye(2)-T/2*Gk, st['F']); F1 = Fm+T/2*Gk@Fm; new = dict(u=2*ub-st['u'] if mir else ub.copy(), F=F1); rub = T*float(wq@(4*(r[3]@cw)**2+((r[4]-r[2])@cw)**2)); num = 0. if mir else .5*rho*float(wq@((u-wold)**2).sum(1)); work = T*float(V@(ub*fb).sum(1))
        for l, R, y in put:
            if not l.stores: rub += T*float(V@(y*sum((M@c)**2 for M in R)))
            elif not mir: num += ene(l, [p-q_ for p, q_ in zip(l.y(new), y)])
        x = x+T*ub; m1 = mp.copy(); m1.c = 2*m.c-mp.c; mp = m1; st = new; old, gg = at, g; at = (lambda y: (lambda Y: 2*gg(Y)-old(2*Y-y))(middle(y, gg, T))) if mir else (lambda y: gg(middle(y, gg, T))); t += T
        return dict(kin=.5*rho*float(wq@(un**2).sum(1)), rub=rub, num=num, work=work, it=k+1, ch=float(ch), n=sc.nlive, npt=len(xq)+nb, dmin=jm, res=sc.res, wsum=float(wq.sum()))
    for n in range(int(round(float(a.get('T') or z['T'])/dt))):
        q = [share((1-e)*dt, True), share(e*dt, False)]; mv = lambda y: V@y/A; ks = sum(ene(l, l.y(st)) for l in stuff if isinstance(l, W.Speed)); E = sum(ene(l, l.y(st)) for l in stuff if l.stores)-ks; kf = q[1]['kin']
        for k in ('lost', 'work', 'num'): sums[k] += sum(p[{'lost': 'rub'}.get(k, k)] for p in q)
        bal = kf+ks+E+sums['lost']+sums['num']-sums['work']; J = det(st['F']); Fm = np.einsum('n,nij->ij', V, st['F'])/A; P = mp.fwd(ins); ar = .5*abs(float((P[:, 0]*np.roll(P[:, 1], -1)-P[:, 1]*np.roll(P[:, 0], -1)).sum())); pc = mp.fwd(np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])*h); JL, JR = [float(V[i]@J[i]/V[i].sum()) for i in (lf, ~lf)]
        o = dict(t=t, cx=mv(x[:, 0]), cy=mv(x[:, 1]), vx=mv(st['u'][:, 0]), vy=mv(st['u'][:, 1]), Fxx=Fm[0, 0], Fxy=Fm[0, 1], Fyx=Fm[1, 0], Fyy=Fm[1, 1], K_solid=ks, K_fluid=kf, E_stretch=E, **sums, bal=bal, JL=JL, JR=JR, **{'M%d' % (i+1): float(V@((J-1)*q_))/A for i, q_ in enumerate(scn.moments(X, h))}, Jmin=J.min(), Jmax=J.max(), vol=float(V@J)/A-1, outline=ar/A-1, mapgap=np.abs(mp.fwd(X)-x).max(), it=sum(p['it'] for p in q), ch=max(p['ch'] for p in q), n=q[1]['n'], nv=2*nv, npt=q[1]['npt'], dmin=min(p['dmin'] for p in q), room=(q[1]['wsum']+float(V@J))/room.prod()-1, res=max(p['res'] for p in q), sec=time.time()-t0, **{k+'xy'[j]: pc[i][j] for i, k in enumerate(('p00', 'p10', 'p11', 'p01')) for j in (0, 1)}); o = {k: float(v) for k, v in o.items()}; rows.append(o)
        if out: json.dump(dict(args=a, rows=rows), open(out, 'w'))
        print(' '.join('%s %.4g' % (k, o[k]) for k in ('t', 'cx', 'cy', 'vx', 'vy', 'M1', 'M2', 'M3', 'Jmin', 'Jmax', 'vol', 'outline', 'E_stretch', 'lost', 'work', 'num', 'bal', 'it', 'ch', 'n', 'nv', 'npt', 'dmin', 'mapgap', 'room', 'res', 'sec')), flush=True)
        if o['dmin'] <= 0: print('STOP: the coat has folded'); break
    return rows
DEF = dict(scene='push_1_100', dt='.05', share='.25', h='1', ng='6', its='12', tol='3e-4', off='.37,.21', mh='.25', px='4', vol='1', v='1', mus='0', ref='6', ride='all', pay='1e-6')
if __name__ == '__main__': a = dict(DEF, **dict(z.split('=') for z in sys.argv[2:])); march(scn.get(a['scene']), a, sys.argv[1])
