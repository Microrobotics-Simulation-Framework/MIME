"""cmb.py: one step of several friction solves with a choice of the carrying flow (told bodies), on the frozen program's files (form, kern, grid, step: unchanged).
Every part: a carry from solve place to solve place (skew, both grids), then friction. th: share of the middle parts (mm of them), 1 - th: the backward end part. th=0: the plain step.
wind (what the carrying flow c is made of, at each inner time t_q = ta + z h of a carry from ta to ta + h):
 line   the straight way through the last two step ends, drawn on; passes=2 (end=1): a second carry with the first one's own flow
 rub    MADE, not read: the last SOLVED flow y (it stands at ta, friction done up to ta), body speeds of t_q put in, one backward friction step over z h with the masses and losses of t_q
 rubx   the same from the carried state x (after a middle part x = 2 y - x_before)
 flat   the last solved flow, body speeds put in, no friction (the plant: what the friction step is for)"""
import numpy as np, time, step as st, form as fo
CNT = {}
def tally(k, t): a = CNT.setdefault(k, [0, 0.]); a[0] += 1; a[1] += time.time()-t
_f, _s, _p = st.factor, fo.Form.sums, fo.Form.pieces
def factor(A, spd): t = time.time(); r = _f(A, spd); tally('core solve' if spd else 'double solve', t); return r
def sums(s, c, pc, want, *a, **k): t = time.time(); r = _s(s, c, pc, want, *a, **k); tally('sum %s' % {1: 'mass', 3: 'mass+loss', 4: 'carrying'}.get(want, want), t); return r
def pieces(s, *a, **k): t = time.time(); r = _p(s, *a, **k); tally('cuts', t); return r
st.factor, fo.Form.sums, fo.Form.pieces = factor, sums, pieces
ex = lambda M, y: .5*y@(M@y)
class March3(st.March):
    def __init__(s, *a, th=.875, mm=2, wind='rub', **k): super().__init__(*a, **k); s.th, s.mm, s.wind, s.y = th, mm, wind, np.zeros_like(s.x); assert not s.free
    def drive(s, ta, tb, M0, x0, vs, c0, c1):
        """carry x0 (told speeds vs) from ta to tb"""
        F = s.F; h = tb-ta; geo = []; made = s.wind != 'line'; C = []; rat = []
        for z in st.q2:
            t = ta+z*h; v = np.ravel(s.rate(t)).astype(float); g, M, _, K, _ = s.mats(s.pose(t), s.rate(t), 3 if s.wind in ('rub', 'rubx') else 1); geo.append((g, M, v))
            if made:
                c = (x0 if s.wind == 'rubx' else s.y).copy(); c[F.told] = v
                if s.wind != 'flat': k0 = c@(K@c); c = st.told_solve((M+z*h*K).tocsr(), (M@c)[:, None], F.told, v[:, None], True)[0][:, 0]; rat.append(float(k0/max(c@(K@c), 1e-300)))
                C.append(c)
        g, M1, M1o, K1, K1o = s.mats(s.pose(tb), s.rate(tb), 3)
        for k in range(1 if made else s.passes):
            S = []
            for i, ((G, _, v), z) in enumerate(zip(geo, st.q2)): c = C[i] if made else c0+z*(c1-c0); c[F.told] = v; N = F.sums(*G, 4, c)[2]; S.append((N-N.T)/2)
            a, b, r = s.carry([q[1] for q in geo], S, M0, M1, h, x0[:, None], F.told, vs[:, None]); a, b, r = a[:, 0], b[:, 0], r[:, 0]; c0, c1 = a, b
            if s.end and not made and k < s.passes-1: c1 = st.told_solve((M1+h*K1).tocsr(), (M1@b)[:, None], F.told, np.ravel(s.rate(tb)).astype(float)[:, None], True)[0][:, 0]
        s.rat = max(rat) if rat else 0.; return b, (g, M1, M1o, K1, K1o), r, ex(M1, b)-ex(M0, x0)+ex(M0, a-x0)-r@vs
    def advance(s, dt):
        w0 = time.time(); F = s.F; told = F.told; t0 = s.t; t1 = t0+dt; nm = s.mm if s.th > 0 else 0; hs = [s.th*dt/max(nm, 1)]*nm+[(1-s.th if nm else 1.)*dt]; T = np.cumsum([0]+hs); tau = [t0+(a+b)/2 for a, b in zip(T[:nm], T[1:])]+[t1]
        x = s.x; xo = x if s.xo is None else s.xo; M = s.M0; e0 = ex(M, x); vs = np.ravel(s.v).astype(float); parts = []; J = 0.; W = 0.; loss = 0.; books = []; ln = lambda t: s.x+(t-t0)/dt*(s.x-xo); ta = t0; rat = 0.
        for j, (h, tj) in enumerate(zip(hs, tau)):
            mid = j < nm; x0 = x; x, G, rc, bk = s.drive(ta, tj, M, x0, vs, ln(ta), ln(tj)); rat = max(rat, s.rat); hc = tj-ta; books.append(bk); J = J+rc; W += rc@vs; M = G[1]; ta = tj; K = G[3]
            z = h/2 if mid else h; v = np.ravel(s.rate(tj)).astype(float); y, r = st.told_solve((M+z*K).tocsr(), (M@x)[:, None], told, v[:, None], True); y, r = y[:, 0], r[:, 0]; g = 2. if mid else 1.
            parts.append((tj, (rc/hc+r/z).tolist())); J = J+g*r; W += g*(r@v); loss += h*(y@(K@y)); new = 2*y-x if mid else y; books.append(ex(M, new)-ex(M, x)+h*(y@(K@y))-g*(r@v)+(0 if mid else ex(M, y-x))); x, vs, s.y = new, (2*v-vs if mid else v), y
        E1 = ex(M, x); f = np.array(parts[-1][1]); s.xo, s.x, s.M0 = s.x, x, M; s.q, s.v = np.array(s.pose(t1), float), np.array(s.rate(t1), float); s.t = t1; s.k += 1
        if not np.isfinite([E1, W, loss]).all(): raise st.Stop('energy not finite')
        h = dict(force=f, push=J/dt, parts=parts, energy=E1, rise=E1-e0-W, work=W, loss=loss, book=max(map(abs, books)), t=t1, rat=rat, wall=time.time()-w0); s.hist.append(h); return h
