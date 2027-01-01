"""corr.py: EXTRA's push for told bodies without marching again. Rule B leaves the flow and the end force of a told scene as they are, so EXTRA = PLAIN's run + this: push = own_push + [mean over the told way of R q - R_1 q_1], R the bodies' own resistance.
The mean: R - L (L the closed film law) by Simpson at start, middle, end; L itself at 48 places of the told way. Run by run11.py with prog=corr; merge.py puts the two together."""
import numpy as np
import step as st, plain, outline as ol
from step import Stop, NotSettled, PyPardisoSolver
U = np.concatenate([(k+plain.GS)/8 for k in range(8)]); UW = np.tile(plain.WS/8, 8)
def mean(s, t0, dt, R0, Rh, R1, v0):
    B = s.F.body[1:]; room = s.F.K[0][2]; law = lambda t, v: ol.table(B, room, s.pose(t))@v; h = lambda z: np.ravel(s.rate(t0+z*dt)); J = [t for t in getattr(s.rate, 'jumps', []) if t0+1e-9 < t < t0+dt-1e-9]
    if J: return None                                       # a jump inside: the mean has to be taken on both sides of it
    A = [R@v-law(t0+z*dt, v) for R, v, z in ((R0, v0, 0.), (Rh, h(.5), .5), (R1, h(1.), 1.))]; return sum(w*law(t0+u*dt, h(u)) for u, w in zip(U, UW))+(A[0]+4*A[1]+A[2])/6-R1@h(1.)
class March(plain.March):
    def step(s, dt, q1, v1, vg=None): raise Stop('no flow here')
    def advance(s, dt, deep=0):
        t0 = s.t; K = lambda q: s.own(s.mats(q, None, 3)[3]); s.Rs = K(s.q) if s.Rs is None else s.Rs; af = getattr(s.rate, 'after', s.rate); v0 = np.ravel(af(t0)); R0, Rh, R1 = s.Rs, K(s.pose(t0+dt/2)), K(s.pose(t0+dt)); m = mean(s, t0, dt, R0, Rh, R1, v0)
        if m is None:
            tj = [t for t in s.rate.jumps if t0 < t < t0+dt][0]; law = lambda t, v: ol.table(s.F.body[1:], s.F.K[0][2], s.pose(t))@v; z = (tj-t0)/dt; P = lambda u: R0*(1-u)*(1-2*u)+4*Rh*u*(1-u)+R1*u*(2*u-1); va, vb = np.ravel(s.rate(tj)), np.ravel(af(tj)); m = z*sum(w*P(u*z)@np.ravel(s.rate(t0+u*z*dt)) for u, w in zip(U, UW))+(1-z)*sum(w*P(z+u*(1-z))@np.ravel(af(tj+u*(1-z)*dt)) for u, w in zip(U, UW))-R1@np.ravel(s.rate(t0+dt))
        s.Rs = R1; s.t = t0+dt; s.k += 1; s.q = s.pose(s.t); h = dict(t=s.t, step=dt, q=s.q, v=s.rate(s.t), force=np.zeros(3*s.nb), push=m, gap=0., trials=1); s.hist.append(h); return h
