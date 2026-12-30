"""march2.py: told motion with inertia for the form of v2.py.  python march2.py TEST POINT cell=.5 dt=.05 [skew=1 first=.005 kind=quin inner=.5 band=1.5 T=1]"""
import sys, json, time, os, math, numpy as np, scipy.sparse as sp
from v2 import *
TRI = 1.2*np.array([[math.cos(math.radians(z)), math.sin(math.radians(z))] for z in (0, 80, 200)])      # angles 80, 60, 40 degrees on a circle of radius 1.2
def form(test, cell, **o):
    room = Room(0, 0, round(8/cell), round(6/cell), cell); k = dict(kind=o.get('kind', 'quin'), inner=float(o['inner']) if 'inner' in o else float(o.get('deep', .4))/cell, band=float(o.get('band', 1.5)), rat=float(o.get('rat', 1.))); g = float(o.get('grow', 2.))
    if o.get('star') or 'tri' in test:
        P = [[-1., -.8], [1., -.8], [1., .8], [-1., .8]] if 'tri' not in test else TRI; return Star(P, cell, first=float(o.get('first', .005)), grow=g, deep=float(o.get('deep', .4)), band=k['band'], kind=k['kind'], rat=k['rat']), room
    if 'disc' in test:
        f = grade(k['inner']*cell, float(o.get('first', .01)), g, cell)[1:-1]/cell; return Disc(.8, cell, first=f, **k), room
    return Box(2., 1.6, cell, first=float(o.get('first', .005)), grow=g, **k), room
def reach(m):                                      # how far each room cell comes past the fade's inner rim
    R = m.room; d = np.full((R.nx, R.ny), -np.inf); c, n = math.cos(m.pose[2]), math.sin(m.pose[2])
    for P in m.P:
        if P.ix is None or not len(P.ix): continue
        x, y = P.x-m.pose[0], P.y-m.pose[1]; np.maximum.at(d, (P.ix, P.iy), m.bd.depth(c*x+n*y, -n*x+c*y).max(1))
    return d
def kept(room, r0, r1, thr):                       # room functions (velocity, pressure) of the carrying stage: those of the cells that reach far enough into the fade at BOTH ends of the step
    ix, iy = np.nonzero(np.minimum(r0, r1) > thr*room.H); o = []
    for k in (2, 1): z = np.zeros(room.size(k), bool); z[room.ids(ix, iy, k)] = 1; o.append(z)
    return o
def field(bd, room, pose, u, x, y):                # a field given by its coefficients, read anywhere in the water: values and slopes (n x 2 each)
    cx, cy, th = pose; c, n = math.cos(th), math.sin(th); X, Y = c*(x-cx)+n*(y-cy), -n*(x-cx)+c*(y-cy); S, r = bd.back(X, Y); S = bd.wrap(S); V = np.zeros((len(x), 2)); GX, GY = V.copy(), V.copy()
    inn = bd.holds(S, r); bi = np.clip(np.searchsorted(bd.sl, S, 'right')-1, 0, bd.ns-1); bj = np.clip(np.searchsorted(bd.rl, r, 'right')-1, 0, bd.nr-1); ix, iy = np.clip(((x-room.x0)/room.H).astype(int), 0, room.nx-1), np.clip(((y-room.y0)/room.H).astype(int), 0, room.ny-1)
    for k, hb in ((inn, True), (~inn, False)):
        if not k.any(): continue
        o = [z[k][:, None] for z in (S, r, x, y)]; P = Pts(bi[k] if hb else None, bj[k] if hb else None, ix[k], iy[k], o[0] if hb else None, o[1] if hb else None, o[2], o[3], np.ones((k.sum(), 1))); t = Tab(P, bd, room, pose, 2); co = u[t.id]
        V[k], GX[k], GY[k] = [np.matmul(z, co)[:, 0] for z in (t.V, t.X, t.Y)]
    return V, GX, GY
def carry(bd, room, pose, q, old, u, nq):          # M and N (test, rate along the flow of the trial) at a pose, body speed q. The flow: w (old field ridden back with the body, turned) + (1 - w) (old field in place) + (change of told speed) on the lifts
    P = pieces(bd, room, pose, nq); N = nfun(bd, room, 2); nb = bd.size(2); rid = lambda x, y: (q[0]-q[2]*(y-pose[1]), q[1]+q[2]*(x-pose[0])); T = [Tab(p, bd, room, pose, 2, rider=rid) for p in P]; LM, LN, LC = [], [], []; dv = gr = 0.; d = pose[2]-old[2]; c, n = math.cos(d), math.sin(d); R = np.array([[c, -n], [n, c]]); qo = np.array([*(R@u[nb]), u[nb+1, 1]]); dq = np.asarray(q)-qo; L = np.zeros((N, 2)); L[nb:nb+3] = [[dq[0], dq[1]], [0, dq[2]], [-dq[2], 0]]
    for t in T:
        if not len(t.id): continue
        x, y = t.P.x.ravel(), t.P.y.ravel(); sh = t.P.x.shape; b, gx, gy = np.zeros((3, len(x), 2)); w = wx = wy = np.zeros(len(x)); hb = t.P.S is not None and t.P.bi[0] >= 0
        if hb:
            w, wX, wY = [z.ravel() for z in bd.weight(t.P.S, t.P.r)]; e, f = math.cos(pose[2]), math.sin(pose[2]); wx, wy = e*wX-f*wY, f*wX+e*wY; X, Y = x-pose[0], y-pose[1]; v, vx, vy = field(bd, room, old, u, old[0]+c*X+n*Y, old[1]-n*X+c*Y); v = v@R.T; vx, vy = (c*vx-n*vy)@R.T, (n*vx+c*vy)@R.T; b += w[:, None]*v; gx += w[:, None]*vx+wx[:, None]*v; gy += w[:, None]*vy+wy[:, None]*v; co = L[t.id]; b += np.matmul(t.V, co).reshape(-1, 2); gx += np.matmul(t.X, co).reshape(-1, 2); gy += np.matmul(t.Y, co).reshape(-1, 2)
        k = w < 1
        if k.any(): v, vx, vy = field(bd, room, old, u, x[k], y[k]); z = (1-w[k])[:, None]; b[k] += z*v; gx[k] += z*vx-wx[k][:, None]*v; gy[k] += z*vy-wy[k][:, None]*v
        div = (gx[:, 0]+gy[:, 1]).reshape(sh); b = b.reshape(sh+(2,)); t.R = t.T+b[..., :1]*t.X+b[..., 1:]*t.Y; LM.append((t.id, t.id, gram(t.V, t.V, t.w))); LN.append((t.id, t.id, gram(t.V, t.R, t.w))); LC.append((t.id, t.id, gram(t.V, t.V, t.w*div/2))); dv += (t.w*div**2).sum(); gr += (t.w.ravel()[:, None]*(gx**2+gy**2)).sum()
    return summed(LM, N, N), summed(LN, N, N), summed(LC, N, N), math.sqrt(dv/gr), sum(p.x.size for p in P)
def blend(bd, room, old, u, pose, q, x, y):        # the carrying flow of `carry` at any points, body at `pose`
    d = pose[2]-old[2]; c, n = math.cos(d), math.sin(d); R = np.array([[c, -n], [n, c]]); nb = bd.size(2); dq = np.asarray(q)-np.array([*(R@u[nb]), u[nb+1, 1]]); X, Y = x-pose[0], y-pose[1]; e, f = math.cos(pose[2]), math.sin(pose[2]); S, r = bd.back(e*X+f*Y, -f*X+e*Y); w = bd.weight(S, r)[0]; b = np.zeros((len(x), 2)); k = w > 0
    if k.any(): Xk, Yk = X[k], Y[k]; b[k] = w[k][:, None]*(field(bd, room, old, u, old[0]+c*Xk+n*Yk, old[1]-n*Xk+c*Yk)[0]@R.T+np.stack([dq[0]-dq[2]*Yk, dq[1]+dq[2]*Xk], 1))
    k = w < 1
    if k.any(): b[k] += (1-w[k])[:, None]*field(bd, room, old, u, x[k], y[k])[0]
    return b
def trace(bd, room, scene, u, t1, dt, x, y, sub=2):    # where the matter now at x, y was a step ago
    P = np.stack([x, y], 1); h = -dt/sub; t = t1; old = scene['pose'](t1-dt); hi = np.array([room.xl[-1], room.yl[-1]]); f = lambda t, P: blend(bd, room, old, u, scene['pose'](t), scene['rate'](t), *np.clip(P, 0, hi).T)
    for _ in range(sub): k1 = f(t, P); k2 = f(t+h/2, P+h/2*k1); k3 = f(t+h/2, P+h/2*k2); k4 = f(t+h, P+h*k3); P = P+h/6*(k1+2*k2+2*k3+k4); t += h
    return np.clip(P, 0, hi)
def march_trace(test, scene, bd, room, rho, dt, T, nq=6, log=None, sub=2, press=False, **_):
    q3 = lambda v: np.array([[v[0], v[1]], [0, v[2]], [-v[2], 0]], float); pose, rate = scene['pose'], scene['rate']; t = 0.; N = nfun(bd, room, 2); nb = bd.size(2); x0 = np.zeros((N, 2)); E0 = 0.; O = []; a = rho/dt
    for k in range(int(round(T/dt))):
        c0 = time.time(); t1 = t+dt; m1 = Mats(bd, room, pose(t1), nq=nq); rhs = np.zeros((N, 2)); Es = 0.; U = []
        if x0.any():
            for tb in m1.t:
                sh = tb.P.x.shape; P = trace(bd, room, scene, x0, t1, dt, tb.P.x.ravel(), tb.P.y.ravel(), sub); v = field(bd, room, pose(t), x0, *P.T)[0].reshape(sh+(2,)); U.append(v); Es += rho/2*float((tb.w[..., None]*v*v).sum()); np.add.at(rhs, tb.id, np.matmul(np.swapaxes(tb.V*tb.w[..., None], 1, 2), v))
        q = np.asarray(rate(t1), float); G = np.zeros((N, 2)); G[nb:nb+3] = q3(q); f = np.r_[m1.free, m1.free]; V = m1.visc(); A = a*m1.mass()+V; B = m1.div()[m1.ponn]; S = Saddle(A[f][:, f], B[:, f], m1.Q[m1.ponn][:, m1.ponn]); gv = G.T.ravel(); rh = a*rhs.T.ravel(); z, p = S((rh-A@gv)[f], -(B@gv)); X = gv.copy(); X[f] += z; F = m1.rig.T@(A@X-rh+B.T@p); S.close(); x1 = X.reshape(2, N).T; E1 = rho/2*float((x1*(m1.M@x1)).sum())
        r = dict(t=t1, F=F.tolist(), E=E1, W=dt*float(F@q), D=dt*float(X@(V@X)), handed=Es, lost1=E0-Es, div=0., extra=[0, 0, 0], n=int(f.sum()+m1.ponn.sum()), carried=0, pts=m1.npts, pieces=m1.npc, rounds=S.rounds, secs=time.time()-c0); O.append(r)
        if log: log(r)
        t, x0, E0 = t1, x1, E1
    return O
def march(test, scene, bd, room, rho, dt, T, skew=True, nq=6, log=None, nocarry=False, thr=.5):
    import pypardiso; q3 = lambda v: np.array([[v[0], v[1]], [0, v[2]], [-v[2], 0]], float); pose, rate = scene['pose'], scene['rate']; t = 0.; m0 = Mats(bd, room, pose(0.), nq=nq); N = m0.N; nb = m0.nb; x0 = np.zeros((N, 2)); r0 = reach(m0); O = []; wall = np.r_[np.zeros(nb+3, bool), room.wall()]; lift = np.zeros(N, bool); lift[nb:nb+3] = 1; gone = np.r_[bd.gone, np.zeros(N-nb, bool)]; n = int(round(T/dt)); g2, w2 = gauss(2); E0 = 0.
    for k in range(n):
        c0 = time.time(); t1 = t+dt; m1 = Mats(bd, room, pose(t1), nq=nq); r1 = reach(m1); kv, kp = kept(room, r0, r1, thr); J1 = np.zeros(3); r1s = 0; F1 = ~wall & ~lift & ~gone & ~np.r_[bd.surf, np.zeros(N-nb, bool)] & m0.on & m1.on; F1[nb+3:] &= kv; xs = np.zeros((N, 2)); dvs = []; Cx = 0.
        if x0.any() and not nocarry:
            A = [[0, 0], [0, 0]]; Cs = []
            for g, w in zip(g2, w2):
                M, Nn, C, dv, _ = carry(bd, room, pose(t+g*dt), rate(t+g*dt), pose(t), x0, nq); dvs.append(dv); Nf, Cf = Nn, C; Cs.append((g, w, Cf)); l, dl = (1-g, g), (-1/dt, 1/dt); S = (Nf-Nf.T)/2 if skew else Nf
                for i in (0, 1):
                    for j in (0, 1): A[i][j] = A[i][j]+dt*w*(((l[i]*dl[j]-dl[i]*l[j])/2 if skew else l[i]*dl[j])*M+l[i]*l[j]*S)
            f = .5 if skew else 1.; A[0][0] = A[0][0]+f*m0.M
            if skew: A[1][1] = A[1][1]+.5*m1.M
            q = np.asarray(rate(t1), float); G = np.zeros((N, 2)); G[nb:nb+3] = q3(q); gv = G.T.ravel(); gg = np.r_[gv, gv]; A = rho*sp.bmat([[A[0][0], None, A[0][1], None], [None, A[0][0], None, A[0][1]], [A[1][0], None, A[1][1], None], [None, A[1][0], None, A[1][1]]], 'csr'); pf = m0.ponn & m1.ponn; pf[bd.size(1):] &= kp
            pick = lambda m: sp.vstack([sp.identity(m.m, format='csr')[pf]]+([sp.csr_matrix((m.ponn & ~pf)[None].astype(float))] if (m.ponn & ~pf).any() else []), 'csr'); T0, T1 = pick(m0), pick(m1)      # the pressures left out, as one: a level pressure stays exact
            B = sp.block_diag([T0@m0.div(), T1@m1.div()], 'csr'); Qq = sp.block_diag([T0@m0.Q@T0.T, T1@m1.Q@T1.T], 'csr'); ff = np.tile(F1, 4); b = np.r_[rho*(m0.mass()@x0.T.ravel()), np.zeros(2*N)]; S = Saddle(A[ff][:, ff], B[:, ff], Qq); z, p = S((b-A@gg)[ff], -(B@gg)); r1s = S.rounds; S.close(); zz = gg.copy(); zz[ff] += z; res = A@zz-b+B.T@p; R0, R1 = m0.rig.T@res[:2*N], m1.rig.T@res[2*N:]; J1 = R0+R1; xm, xs = zz[:2*N].reshape(2, N).T, zz[2*N:].reshape(2, N).T
            for g, w, C in Cs: Cx = Cx+w*rho*(C@((1-g)*xm+g*xs))                      # force field the skew form adds: density x half the divergence x speed
        elif nocarry: xs[F1] = x0[F1]
        q = np.asarray(rate(t1), float); G = np.zeros((N, 2)); G[nb:nb+3] = q3(q); f = np.r_[m1.free, m1.free]; a = rho/dt; V = m1.visc(); Mm = m1.mass(); A = a*Mm+V; B = m1.div()[m1.ponn]; S = Saddle(A[f][:, f], B[:, f], m1.Q[m1.ponn][:, m1.ponn]); gv = G.T.ravel(); xv = xs.T.ravel(); rhs = a*(Mm@xv)
        z, p = S((rhs-A@gv)[f], -(B@gv)); X = gv.copy(); X[f] += z; F = m1.rig.T@(A@X-rhs+B.T@p)+J1/dt; S.close(); x1 = X.reshape(2, N).T; en = lambda M, x: rho/2*float((x*(M@x)).sum()); E1 = en(m1.M, x1); Es = en(m1.M, xs)
        r = dict(t=t1, F=F.tolist(), E=E1, W=dt*float(F@q), D=dt*float(X@(V@X)), handed=Es-float(J1@q), lost1=E0+float(J1@q)-Es, F1=(J1/dt).tolist(), rounds1=r1s, again=Saddle.again, div=max(dvs) if dvs else 0., extra=(m1.rig.T@np.asarray(Cx).T.ravel()).tolist() if np.ndim(Cx) else [0, 0, 0], n=int(f.sum()+m1.ponn.sum()), carried=int(F1.sum()), pts=m1.npts, pieces=m1.npc, rounds=S.rounds, secs=time.time()-c0); O.append(r)
        if log: log(r)
        t, m0, r0, x0, E0 = t1, m1, r1, x1, E1
    return O
if __name__ == '__main__':
    import scene9, rec
    test, point = sys.argv[1:3]; o = dict(z.split('=') for z in sys.argv[3:]); cell, dt = float(o.pop('cell', .5)), float(o.pop('dt', .05)); s = scene9.march(test, point); at = o.pop('at', None)
    if at: c = np.array([float(v) for v in at.split(',')]+[0.]); p0 = s['pose']; s['pose'] = lambda t, p0=p0, o0=p0(0.): p0(t)-o0+c        # another start
    T = float(o.pop('T', s['T'])); sk = o.pop('skew', '1') == '1'; tr = o.pop('trace', '0') == '1'; march = march_trace if tr else march; nc = o.pop('nocarry', '0') == '1'; nq = int(o.pop('nq', 6)); thr = float(o.pop('thr', .5)); bd, room = form(test, cell, **o); tag = '_'.join([test, point, '%g' % cell, '%g' % dt]+['%s%s' % z for z in o.items()]+([] if sk else ['plain'])+(['trace'] if tr else [])+(['at'+at] if at else [])+(['T%g' % T] if T != s['T'] else [])+(['nocarry'] if nc else [])+(['nq%d' % nq] if nq != 6 else [])+(['thr%g' % thr] if thr != .5 else [])); os.makedirs('out', exist_ok=True)
    try: tq, tF = scene9.truth(test, point); tF = np.asarray(tF).reshape(len(tq), -1)
    except Exception as e: tq = None; print('no truth', e)
    ii = [2] if test.startswith('spin') else [0, 1]
    def log(r): f = np.array(r['F'])[ii]; ref = [np.interp(r['t'], tq, c) for c in tF.T] if tq is not None else None; print('%.4f F %s ref %s off %.3f %% E %.4f lost1 %.2e loss2 %.1e div %.3f extra %.3f %% rounds %d n %d carried %d pieces %d %.1fs' % (r['t'], np.round(f, 4), np.round(ref, 4) if ref is not None else '', 100*np.linalg.norm(f-ref)/np.linalg.norm(ref) if ref is not None else 0, r['E'], r['lost1'], r['W']-r['D']-r['E']+r['handed'], r['div'], 100*np.linalg.norm(np.array(r['extra'])[ii])/np.linalg.norm(f), r.get('rounds1', 0), r['n'], r['carried'], r['pieces'], r['secs']), flush=True)
    O = march(test, s, bd, room, s['rho'], dt, T, skew=sk, nq=nq, log=log, nocarry=nc, thr=thr); R = rec.Rec('VE2'+('-trace' if tr else '')+('' if sk else '-plain')+('-nocarry' if nc else ''), test, point, cell=cell, dt=dt, tag=tag); R.start(0.)
    for r in O: R.add(r['t'], np.array(r['F'])[ii], energy=r['E'], work=r['W'], spent=r['D'], handed=r['handed'], unknowns=r['n'], pieces=r['pieces'], points=r['pts'], rounds=r['rounds'], again=r.get('again', 0), per_point=36+3)
    row = R.row((tq, tF) if tq is not None else None); rec.append(row, 'out/rows.jsonl'); json.dump(O, open('out/%s.json' % tag, 'w')); print(rec.table([row]))
