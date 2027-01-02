"""plain.py: the lines to beat. The step is R10BL2's frozen one, unchanged (two=0 plain, two=1 two-step); here only what is read off it.
force: the frozen end force. own_push: the same number, the plain step's own impulse / step. push: what the change of the bodies' speeds pushes acts over the whole step; all the rest is the mean of its two ends.
  push = Z (v1 - v0) / h + half of (force - Z dv)now + half of (force - Z dv)one step earlier; Z: the friction solve's answer to the bodies' speeds (3n more loads on its one factor); dv: the speed change as the rule sees it at the end.
extra=1 (marked EXTRA, told bodies): the bodies' own resistance R enters by its mean over the way in place of its two ends: one more sum and solve half way, the closed film law between (law=0: without it)."""
import numpy as np
import step as st
from step import Stop, NotSettled, PyPardisoSolver
GS, WS = np.polynomial.legendre.leggauss(6); GS, WS = (GS+1)/2, WS/2
class March(st.March):
    def __init__(s, *a, extra=0, law=1, **k): super().__init__(*a, **k); s.extra, s.law = int(extra), int(law); s.rest = s.Rs = None; s.E = 0.; s.now = None
    def step(s, dt, q1, v1, vg=None):
        if len(s.free): return super().step(dt, q1, v1, vg)
        n = len(s.F.told); hold = st.told_solve; Z = {}
        def solve(A, L, told, val, spd, *u):
            if not spd: return hold(A, L, told, val, spd, *u)
            x, r = hold(A, np.concatenate([L, np.zeros((len(L), n))], 1), told, np.concatenate([val, np.eye(n)], 1), spd, *u); Z['Z'] = r[:, 1:]; return x[:, :1], r[:, :1]
        st.told_solve = solve
        try: o = super().step(dt, q1, v1, vg)
        finally: st.told_solve = hold
        two = s.two and s.k >= 2; w1, w0, wo = (np.ravel(z) for z in (v1, s.v, s.vo)); end = Z['Z']@(1.5*w1-2*w0+wo/2 if two else w1-w0)/dt; rest = o['force']-end; old = np.zeros_like(rest) if s.rest is None else s.rest; f = o['force']; o['own_push'] = f; o['push'] = Z['Z']@(w1-w0)/dt+(rest+old)/2; s.now = rest
        if s.extra: o['push'] = o['push']+s.way(dt, o)
        return o
    def own(s, K): t = s.F.told; return st.told_solve(K.tocsr(), np.zeros((s.F.n, len(t))), t, np.eye(len(t)), True)[1]
    def way(s, dt, o):
        """mean of R q over the way, less the mean of its two ends"""
        t0 = s.t; h = lambda z: np.ravel(s.rate(t0+z*dt)); v0 = np.ravel(s.v)
        if s.Rs is None: s.Rs = s.own(s.mats(s.q, None, 3)[3])
        R0, Rh, R1 = s.Rs, s.own(s.mats(s.pose(t0+dt/2), None, 3)[3]), s.own(o['K1']); s.Rs = R1; A = [R0@v0, Rh@h(.5), R1@h(1)]; m = 0.
        if s.law:
            import outline as ol; B = s.F.body[1:]; room = s.F.K[0][2]; C = [s.q, s.pose(t0+dt/2), s.pose(t0+dt)]; L = [ol.table(B, room, c) for c in C]; m = (ol.swing(B, room, C[0], C[2])+L[2])@sum(w*h(u) for u, w in zip(GS, WS)); A = [a-l@v for a, l, v in zip(A, L, (v0, h(.5), h(1)))]
        return m+(A[0]+4*A[1]+A[2])/6-(R0@v0+R1@h(1))/2
    def advance(s, dt, deep=0):
        h = super().advance(dt, deep)
        if not s.hist or h is not s.hist[-1] or h['step'] != dt: return h
        if s.now is not None: s.rest = s.now
        E = h['energy']+h['weak']; up = E-s.E+h['loss']+h['weak_loss']-h['work']; s.E = E
        if up > 1e-6*max(abs(h['loss']), abs(h['work'])): s.log('RISE t %.5f: ordinary energy %.3e above the work, %.1e of the step\'s turnover' % (h['t'], up, up/max(abs(h['loss']), abs(h['work']), 1e-300)))
        return h
