"""thr.py: a step of several friction solves in the form's own program (told bodies). Every part: carry (skew, both grids), then friction.
shares th (middle, cut in mm equal parts) and 1 - th (backward end part). th=0: the plain step.
carry='each': the flow is carried from solve place to solve place (mm+1 carries a step), each friction solve is made at its own half-way place;
carry='once': one carry over the whole step first, then all friction solves at the end place (at='end') or with the friction of the half-way places and the mass of the end place (at='mid').
wind='line': carrying flow = straight line through the last two step ends, drawn on (the form's own); 'last': the flow at the carry's start, held."""
import numpy as np, step as st, time
class March3(st.March):
    def __init__(s, *a, th=.875, mm=2, carry3='each', at='mid', wind='line', fault=0, **k): super().__init__(*a, **k); s.th, s.mm, s.c3, s.at, s.wind, s.fault = th, mm, carry3, at, wind, fault; assert not s.free
    def drive(s, ta, tb, M0, x0, vs, c0, c1):
        """carry x0 (told speeds vs) from ta to tb; the wind is c0 at ta, c1 at tb"""
        F = s.F; h = tb-ta; geo = []
        for z in st.q2: t = ta+z*h; v = s.rate(t); geo.append((*s.mats(s.pose(t), v, 1)[:2], np.ravel(v)))
        g, M1, M1o, K1, K1o = s.mats(s.pose(tb), s.rate(tb), 3)
        for k in range(s.passes):                                            # second pass: the wind made from the first pass's own flow (end: its end taken after the friction of the carry's own span)
            S = []
            for (G, _, v), z in zip(geo, st.q2): c = c0+z*(c1-c0); c[F.told] = v; N = F.sums(*G, 4, c)[2]; S.append((N-N.T)/2)
            a, b, r = s.carry([q[1] for q in geo], S, M0, M1, h, x0[:, None], F.told, vs[:, None]); a, b, r = a[:, 0], b[:, 0], r[:, 0]; c0, c1 = a, b
            if s.end and k < s.passes-1: c1 = st.told_solve((M1+h*K1).tocsr(), (M1@b)[:, None], F.told, np.ravel(s.rate(tb)).astype(float)[:, None], True)[0][:, 0]
        ex = lambda M, y: .5*y@(M@y)
        return b, (g, M1, M1o, K1, K1o), r, ex(M1, b)-ex(M0, x0)+ex(M0, a-x0)-r@vs
    def advance(s, dt):
        w0 = time.time(); F = s.F; told = F.told; t0 = s.t; t1 = t0+dt; nm = s.mm if s.th > 0 else 0; hs = [s.th*dt/max(nm, 1)]*nm+[(1-s.th if nm else 1.)*dt]; T = np.cumsum([0]+hs); tau = [t0+(a+b)/2 for a, b in zip(T[:nm], T[1:])]+[t1]; ex = lambda M, y: .5*y@(M@y)
        x = s.x; xo = x if s.xo is None else s.xo; M = s.M0; e0 = ex(M, x); vs = np.ravel(s.v).astype(float); parts = []; J = 0.; W = 0.; loss = 0.; books = []; solved = x; ln = lambda t: s.x+(t-t0)/dt*(s.x-xo); ta = t0; rc = np.zeros(len(told)); hc = 0.
        for j, (h, tj) in enumerate(zip(hs, tau)):
            mid = j < nm; last = not mid
            if s.c3 == 'each' or j == 0:
                tb = tj if s.c3 == 'each' else t1; x0 = x; wa, wb = (ln(ta), ln(tb)) if s.wind == 'line' else (x0, x0); x, G, rc, bk = s.drive(ta, tb, M, x0, vs, wa, wb); hc = tb-ta; books.append(bk); J = J+rc; W += rc@vs; M = G[1]; ta = tb
            K = G[3]
            if s.c3 == 'once' and s.at == 'mid' and mid: K = s.mats(s.pose(tj), s.rate(tj), 3)[3]
            z = h/2 if mid and not s.fault else h; tv = tj if not (mid and s.fault) else t0+T[j+1]; v = np.ravel(s.rate(tv)).astype(float); y, r = st.told_solve((M+z*K).tocsr(), (M@x)[:, None], told, v[:, None], True); y, r = y[:, 0], r[:, 0]; g = 2. if mid and not s.fault else 1.
            parts.append((tv, (rc/hc+r/z).tolist())); J = J+g*r; W += g*(r@v); loss += h*(y@(K@y)); new = 2*y-x if mid else y; books.append(ex(M, new)-ex(M, x)+h*(y@(K@y))-g*(r@v)+(0 if mid and not s.fault else ex(M, y-x))); x, vs = new, (2*v-vs if mid else v)
        E1 = ex(M, x); f = np.array(parts[-1][1]); s.xo, s.x, s.M0 = s.x, x, M; s.q, s.v = np.array(s.pose(t1), float), np.array(s.rate(t1), float); s.t = t1; s.k += 1
        if not np.isfinite([E1, W, loss]).all(): raise st.Stop('energy not finite')
        h = dict(force=f, push=J/dt, parts=parts, energy=E1, rise=E1-e0-W, work=W, loss=loss, book=max(map(abs, books)), t=t1, wall=time.time()-w0); s.hist.append(h); return h
