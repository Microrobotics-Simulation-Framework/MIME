"""rsoft.py: matter that stores energy, in the same one solve (rad.py). The places X of the matter are carried like the flow: straight in time with a jump at the start, X(s) = X_a + s (X_b - X_a):
X_b = X_0 + dt (w_1 + w_2) / 2, X_a = X_0 + dt sum over the two inner times of (1/2 - s_q) w_q, w_q = V_q x(s_q) the matter's speeds there; the stress is read from X(s_q).
Then the stored energy's change = its work - 1/2 (X_a - X_0) . C_0 (X_a - X_0): moving and stored energy never rise above the work. Told means are held at the two inner times by the pushes they take."""
import sys, time, numpy as np, scipy.sparse as sp
import form as fo, step as st, soft as so, rad
from soft import Matter, ramp
from step import q2, NotSettled, Stop
from pypardiso import PyPardisoSolver
def way(t): z = min(max(t/.25, 0.), 1.); return .25*(z**3-z**4/2) if t < .25 else .125+t-.25
class Soft(so.Soft):
    def __init__(s, *a, passes=2, plant='', alarm=0, **k): super().__init__(*a, **k); s.passes = passes; s.plant = plant; s.ab = None; s.alarm = alarm
    def inner(s, P1, bump, z, dt):
        """the grid at the part z of the step: straight way from P_0 to P_1, the matter's corners on the matter's own (bent) way, the coat following smoothly. bump: the matter's corners' way off the straight one at 1/2 of a parabola 4 z (1 - z)"""
        g = s.F.G[1]; B = np.zeros_like(P1); D = np.zeros_like(P1)
        if bump is not None: D = s.spread(bump[s.skin]); D[s.m.cid] = bump[s.m.cid]
        return s.P+z*(P1-s.P)+4*z*(1-z)*D, (P1-s.P)/dt+4*(1-2*z)*D/dt
    def matrix(s, P, dP, c):
        F = s.F; g = F.place(np.array([[*P[s.skin].mean(0), 0]]), None, {1: (P, dP)}); pc = F.pieces(g); e = pc[1].sum()-F.area
        if abs(e) > 1e-9*F.area: raise Stop('area of the weights off by %.1e' % e)
        M, K, N = F.sums(g, pc, 7, c); Mw, Kw = F.weakm(g); return (g, pc), M+F.eps*Mw, K+F.eps*Kw, K, (N-N.T)/2 if s.plant != 'skew' else N
    def step(s, dt, P1, X1, line=None, bump=None):
        F = s.F; m = s.m; n = F.n; X0 = m.X.ravel(); T = s.t; i = slice(F.off[1]+F.nc[1], F.off[2]); none = np.zeros(0, int); first = s.ab is None
        if line is not None: a, b = line
        elif first: a, b = s.x, s.x
        else: a0, b0, d0 = s.ab; a, b = b0, b0+(b0-a0)*dt/d0
        geo = []; V = []; L = []; mid = []
        for z in q2:
            P, dP = s.inner(P1, bump, z, dt); o = s.matrix(P, dP, a+z*(b-a)); geo.append(o); c = o[0][0]; V.append(m.speeds(c['V'][i], c['C'][i], F.Col[i], n)); r, md = s.rows(c, None); L.append(r); mid.append(md)
        c1, M1, M1o, _, _ = s.mats(P1, None, 1); M0 = s.M0; Ms, Ks, S2 = ([o[k] for o in geo] for k in (1, 2, 4)); A = rad.March.pair(s, Ms, Ks, S2, M0, M1, dt)
        w = np.array([[(1-q2[q])*(.5-q2[r])+q2[q]*.5 for r in (0, 1)] for q in (0, 1)])              # X(s_q) = X_0 + dt sum_r w_qr V_r x(s_r), from X_a and X_b
        f = lambda z: (1-z, z); B = [[0, 0], [0, 0]]
        CV = [m.C0@v for v in V]
        for q in (0, 1):
            for r in (0, 1):
                H = (V[q].T@CV[r]).tocsr()*(dt*dt/2*w[q, r])
                for u in (0, 1):
                    for v in (0, 1): B[u][v] = B[u][v]+f(q2[q])[u]*f(q2[r])[v]*H
        A = (A+sp.bmat(B, 'csr')).tocsr(); told = [k for k in range(3) if s.told[k] is not None]; gm = np.array([0. if q is None else q for q in s.given]); force = []; load = np.concatenate([M0@s.x, np.zeros(n)])
        Xg = [X0.reshape(-1, 2) if line is None else s.Xq[q] for q in (0, 1)]; Fb = []
        for q, z in enumerate(q2):
            t = T+z*dt; bp = s.push(t, m, Xg[q]) if s.push else None; l = L[q].T@(gm*ramp(t))-V[q].T@(m.C0@X0)+(V[q].T@bp if s.push else 0.); Fb.append(bp)
            for u in (0, 1): load[u*n:(u+1)*n] += dt/2*f(z)[u]*np.ravel(l)
        Pq = rad.Pair(A, none); big = []
        y, _, e0, e1 = Pq(load, np.zeros(0)); k = len(told); fq = np.zeros((2, 3))
        if k:                                                                       # two inner times x the told means
            ve = np.array([s.told[j][0]*ramp(T+dt) for j in told]); wy = np.array([s.told[j][0]*(way(T+dt)-way(T)) for j in told]); va = 2*wy/dt-ve; want = np.concatenate([va+z*(ve-va) for z in q2]); R = []
            for q, z in enumerate(q2): h = L[q][told].toarray(); R += [np.concatenate([(1-z)*x, z*x]) for x in h]
            R = np.array(R); Y = np.array([Pq(r*dt/2, np.zeros(0))[0] for r in R]).T; g = np.linalg.solve(R@Y, want-R@y); y = y+Y@g; fq[:, told] = g.reshape(2, k)
        Pq.free(); a1, b1 = y[:n], y[n:]; xq = [a1+z*(b1-a1) for z in q2]; wq = [v@x for v, x in zip(V, xq)]; Xb = X0+dt/2*(wq[0]+wq[1]); Xa = X0+dt*sum((.5-z)*u for z, u in zip(q2, wq)); s.Xq = [(Xa+z*(Xb-Xa)).reshape(-1, 2) for z in q2]
        slope = np.sqrt(3)*(wq[1]-wq[0]); s.bow = -(dt/8*slope).reshape(-1, 2)           # way(z) - straight = dt (z^2 - z) / 2 x slope of the speed = 4 z (1 - z) x (- dt slope / 8)
        ex = lambda M, u: .5*float(u@(M@u)); los = dt/2*sum(float(x@(K@x)) for x, K in zip(xq, Ks)); lo = dt/2*sum(float(x@(o[3]@x)) for x, o in zip(xq, geo)); wk = 0.; dr = np.zeros(3)
        for q, z in enumerate(q2):
            p = fq[q]+gm*ramp(T+z*dt); wk += dt/2*float(p@(L[q]@xq[q])); dr += p/2
            if s.push: h = Fb[q].reshape(-1, 2); wk += dt/2*float(Fb[q]@wq[q]); r = s.Xq[q]-mid[q]; dr += np.array([*h.sum(0), (r[:, 0]*h[:, 1]-r[:, 1]*h[:, 0]).sum()])/2
        fall = ex(M0, a1-s.x)+.5*float((Xa-X0)@(m.C0@(Xa-X0))); Xn = Xb.reshape(-1, 2); dE = ex(M1, b1)-ex(M0, s.x)+m.energy(Xn)-m.energy(m.X); c, _ = c1; Le, me = s.rows(c, None)
        if dE+los-wk > 1e-6*max(abs(wk), los, 1e-300): s.log('RISE t %.4f: energy %.1e of the turnover above the work' % (T+dt, (dE+los-wk)/max(abs(wk), los)))
        if e1 > 1e-9: s.log('LOUD t %.4f: the solve leaves %.1e of its load' % (T+dt, e1))
        ch = float(np.sqrt(max((b1-b)@(M1@(b1-b)), 0)/max(b1@(M1@b1), 1e-300))); end = fq[0]+(1-q2[0])/(q2[1]-q2[0])*(fq[1]-fq[0]); return dict(x=b1, a=a1, b=b1, X=Xn, M1=M1, force=end, push=fq.mean(0), drive=dr, book1=dE+los+fall-wk, book2=0., lost=fall, loss=lo, weak_loss=los-lo, work=wk, energy=ex(M1o, b1), weak=ex(M1, b1)-ex(M1o, b1), stored=m.energy(Xn), mean=Le@b1, mid=me, g1=c1, det=m.det(Xn), rest_first=e0, rest=e1, change=ch)
    def advance(s, dt, most=40):
        w = time.time(); tol = 1e-8*.03*s.F.H/.25; X1 = s.m.X+dt*s.lastv if s.hist or getattr(s, 'lastv', None) is not None else s.m.X; xs, rs = [], []; line = bump = None
        for k in range(1, most+1):
            P1 = s.coat(X1); o = s.step(dt, P1, X1, line, bump); r = o['X']-X1; xs.append(X1.ravel()); rs.append(r.ravel()); line = (o['a'], o['b']); bump = s.nodes(s.bow)
            if abs(r).max() < tol and k > 1 and o['change'] < 1e-6: break
            xs, rs = xs[-6:], rs[-6:]; X1 = o['X']
            if len(rs) > 1: dR = np.stack([rs[-1]-z for z in rs[:-1]], 1); dX = np.stack([xs[-1]-z for z in xs[:-1]], 1); q = np.linalg.lstsq(dR, rs[-1], rcond=1e-10)[0]; X1 = (xs[-1]+rs[-1]-(dX+dR)@q).reshape(-1, 2)
        else: raise NotSettled('bent grid moves %.1e after %d repeats' % (abs(r).max(), most))
        if o['det'][0] <= 0: raise Stop('matter folded: det F %.3f' % o['det'][0])
        if s.alarm: c, pc = o['g1']; al, wa = s.F.sums(c, s.F.pieces(c, s.F.theta/2, 14), 8, o['x'], True); ba = s.F.sums(c, pc, 8, o['x']); al = al[1]/max(ba[1], 1e-300)-1; abs(al) > 1e-3 and s.log('ALARM: friction summed again differs by %.2e' % al)
        else: al = 0.
        s.lastv = (o['X']-s.m.X)/dt; s.dP = (P1-s.P)/dt; s.ab = (o['a'], o['b'], dt); s.x = o['x']; s.P = P1; s.m.X = o['X']; s.M0 = o['M1']; s.t += dt; h = {k2: v for k2, v in o.items() if k2 not in ('x', 'a', 'b', 'X', 'M1', 'g1')}; h.update(t=s.t, repeats=k, alarm=al, wall=time.time()-w, flow=[], corners=s.P[s.F.kn[1]].tolist()); s.hist.append(h); return h
