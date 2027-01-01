"""extra.py, the line marked EXTRA: the plain step with the bodies' own friction as its mean over the way (R10PSH's RULE.md B). Told bodies: only the push changes: own_push + mean over the told way of R q, less R_1 q_1 (corr.py's mean).
Free bodies, three sentences more than the frozen step: (W) stage 1's grids go the way on which every gap runs evenly from start to end; (A) in the carrying flow each free-moving constant is set so that it keeps its distance from the one of least friction, G_q c = G_0 x_0; (B) the end solve's friction is K_1 plus, on the bodies' own rows, (mean of their own resistance R over the way - R_1). They replace the half-and-half friction with its tie, and the stop 'the step curves by more than a gap'."""
import numpy as np
import step as st, plain, outline as ol, film, corr
from step import Stop, NotSettled, Crossed, PyPardisoSolver, gaps, put, told_solve, q2
class March(plain.March):
    def __init__(s, *a, parts='BWA', **k): super().__init__(*a, **dict(k, extra=0)); s.parts = parts; s.R0 = None
    def own(s, K): t = s.F.told; return told_solve(K.tocsr(), np.zeros((s.F.n, len(t))), t, np.eye(len(t)), False)[1]      # the general factor: the symmetric one fails in trials at gaps of about 1e-6
    def films(s):
        B = s.F.body[1:]; room = s.F.K[0][2]
        if all('R' in b for b in B): L = film.Law([b['R'] for b in B], room); return (lambda C: L(np.asarray(C))), (lambda C0, C1: film.swg(L, C0, C1))
        return (lambda C: ol.table(B, room, np.asarray(C))), (lambda C0, C1: ol.swing(B, room, C0, C1))
    def even(s, q1, z):
        """(W) the places at z of the way from s.q to q1 whose gaps are nearest, each on its own scale, to those that run evenly"""
        F = s.F; g0, g1 = gaps(F, s.q), gaps(F, q1); g = g0+z*(g1-g0); p = (s.q+z*(q1-s.q)).ravel()
        for _ in range(30):
            r = (gaps(F, p)-g)/g; n = len(p); J = np.array([(gaps(F, p+e)-gaps(F, p-e))/2e-6/g for e in 1e-6*np.eye(n)]).T if g.min() > 1e-5 else np.array([(gaps(F, p+e)-gaps(F, p-e))/(.02*g.min())/g for e in .01*g.min()*np.eye(n)]).T; d = np.linalg.lstsq(J, -r, rcond=1e-9)[0]; p = p+d
            if abs(d).max() < 1e-11: break
        return p.reshape(-1, 3)
    def step(s, dt, q1, v1, vg=None):
        if not len(s.free):
            o = super().step(dt, q1, v1, vg); s.Rs = s.own(s.mats(s.q, None, 3)[3]) if s.Rs is None else s.Rs; R0, Rh, R1 = s.Rs, s.own(s.mats(s.pose(s.t+dt/2), None, 3)[3]), s.own(o['K1']); s.Rs = R1; o['push'] = o['own_push']+corr.mean(s, s.t, dt, R0, Rh, R1, np.ravel(s.v)); return o
        F = s.F; told = F.told; t0 = s.t; zz = F.zc[F.zc >= 0]; geo = []; Gr = lambda K, y: np.linalg.solve(K[:, zz][zz].toarray(), (K@y)[zz]); x0 = s.x; xo = x0 if s.xo is None else s.xo
        if s.k0 is None: s.k0 = s.mats(s.q, None, 3)[3]
        if 'W' in s.parts: way = lambda z: s.even(q1, z); pl = [(way(z), (way(z+1e-3)-way(z-1e-3))/(2e-3*dt)) for z in q2]; qh = way(.5)
        else: pl = [(s.q+z*(q1-s.q), (q1-s.q)/dt) for z in q2]; qh = (s.q+q1)/2
        for q, v in pl: g, Mt, _, Kt, _ = s.mats(q, v, 3); geo.append((g, Mt, np.ravel(v), Kt))
        g1, M1, M1o, K1, K1o = s.mats(q1, v1, 3); M0 = s.M0; a, b = x0, 2*x0-xo; G0 = Gr(s.k0, x0); val = np.zeros((0, 1))
        for k in range(s.passes):
            S2 = []
            for (g, _, v, Kt), z in zip(geo, q2):
                c = a+z*(b-a); c[told] = v
                if 'A' in s.parts: c[zz] += G0-Gr(Kt, c)
                N = F.sums(*g, 4, c)[2]; S2.append((N-N.T)/2)
            aa, bb, r = s.carry([x[1] for x in geo], S2, M0, M1, dt, x0[:, None], told[:0], val); a, b = aa[:, 0], bb[:, 0]
        T, sw = s.films(); Rh, R1 = s.own(s.mats(qh, None, 3)[3]), s.own(K1); D = sw(s.q, q1)+(Rh-T(qh))-(R1-T(q1)) if s.law else Rh-R1; D = (D+D.T)/2
        L = (M1@b)[:, None]; L[told, 0] += dt*np.ravel(s.push(t0, t0+dt)); U = np.zeros((F.n, len(told))); U[told, np.arange(len(told))] = 1.
        x, _ = told_solve((M1+dt*K1).tocsr(), L, told[:0], val, True, U, dt*D); x = x[:, 0]; V = x[told]; ex = lambda M, y: .5*y@(M@y); wp = dt*float(np.ravel(s.push(t0, t0+dt))@V); fric = x@(K1@x)+V@D@V; e0, eb = ex(M0, x0), ex(M1, b)
        o = dict(energy=ex(M1o, x), weak=ex(M1, x)-ex(M1o, x), loss=dt*fric, weak_loss=0., work=wp, book1=eb-e0+ex(M0, a-x0), book2=ex(M1, x)-eb+ex(M1, x-b)+dt*fric-wp, lost_by_step=ex(M0, a-x0)+ex(M1, x-b), stage1=(e0-eb)/max(e0, 1e-300))
        if not np.isfinite(list(o.values())).all(): raise Stop('energy not finite')
        o.update(force=np.zeros(3*s.nb), x=x, K1=K1, b=b, M1=M1, r1=np.zeros(3*s.nb), g1=g1, points=len(g1[1][1]), pieces=len(g1[1][3])); return o
    def balance(s, dt, t1, most=40):
        """the end places = start + step x the end speeds (Broyden from slope 1), no trial takes over nine tenths of a gap"""
        F = s.F; q0 = s.q.ravel(); g0 = g = gaps(F, s.q)
        def cut(p, d):
            k = 1.
            while (gaps(F, p+k*d) < .1*g).any():
                k /= 2
                if k < 1e-9: raise NotSettled('no move without crossing, gap %.2e' % g.min())
            return k*d
        p = q0+cut(q0, dt*s.v.ravel()); B = np.eye(len(q0)); miss = None
        for n in range(1, most+1):
            q = p.reshape(-1, 3); gq = gaps(F, q).min()
            try: o = s.step(dt, q, (q-s.q)/dt)
            except (NotSettled, Crossed): raise
            except Stop as e: raise NotSettled('trial %d at gap %.2e: %s' % (n, gq, str(e)[:60]))
            print('      trial %d gap %.3e' % (n, gq), flush=True); vf = o['x'][F.told]; m = p-q0-dt*vf
            if miss is not None: d = p-old; y = B@(m-miss); B = B+np.outer(d-y, d@B)/(d@y)
            dp = -B@m; g = gaps(F, q); dg = abs(gaps(F, p+dp)-g); way = max(abs(p-q0).max(), 1e-12); s.trace = (n, float(abs(dp).max()/way), float((dg/g).max()))
            if abs(dp).max() < 1e-6*way and (dg < 1e-4*g).all(): return q, vf.reshape(-1, 3), o, n
            old, miss = p, m; p = p+cut(p, dp)
        raise NotSettled('next move %.1e of the way, %.1e of the gap %.2e, after %d trials' % (abs(dp).max()/way, (dg/g).max(), g.min(), most))
