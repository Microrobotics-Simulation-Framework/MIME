"""Scenes of the marches (seat R7MAP): rest outline, matter, told force per rest area at matter points, matter points that are read out."""
import math, os, numpy as np
from core import Rigid, Shape, boxshape
class Case: pass
def fork(A, H, sl):                                # block with slots (centre, width, bottom) open at the top
    P = [[-A/2, -H/2], [A/2, -H/2], [A/2, H/2]]
    for c, w, y in sorted(sl, reverse=True): P += [[c+w/2, H/2], [c+w/2, y], [c-w/2, y], [c-w/2, H/2]]
    return np.array(P+[[-A/2, H/2]], float)
def get(name):
    """name: bar_<push>  or  slot_<push>_<density>[_shut]"""
    k, *a = name.split('_'); c = Case(); c.name = name; c.mu = 1.; c.room = (8., 6.); amp = float(a[0]); c.w = None; c.x0, c.y0 = .1, -.5
    if k == 'bar':                                 # seat R7CO2's bar
        c.rho, c.drho, c.G, A, H = 10., 2., float(os.environ.get('SG', 200.)), 2., .5; c.P = boxshape(A, H).poly; c.mp = Rigid((3.9, 3.05), .2); c.read = np.array([[0., 0.], [1., 0.], [-1., 0.], [0., .25], [0., -.25]])
        def f(X, t): s = X[:, 0]/A; q = math.sin(2*math.pi*t/.6+.4); return amp*np.stack([30+20*q+0*s, 25*math.cos(2*math.pi*t/.6)+0*s+60*q*s+90*(6*s*s-.5)], 1)
    if k == 'slot':                                # two unequal arms on a bridge, bent sideways and pried open (or pressed together), let go at time .3
        c.rho = float(a[1]); c.drho, c.G, A, H, w, x0, y0 = .2*c.rho, 1000., 1.4, 1.6, .1, .1, -.5; c.w = w; c.P = fork(A, H, [(x0, w, y0)]); c.mp = Rigid((3.9, 3.05), .2); top = H/2; op = -.35 if 'shut' in a else .5
        c.read = np.array([[x0, (y0-H/2)/2], [-A/2, top], [x0-w/2, top], [x0+w/2, top], [A/2, top], [-A/2, -H/2], [A/2, -H/2], [x0-w/2-.1, top-.1], [x0+w/2+.1, top-.1]])
        def f(X, t):
            s = math.sin(math.pi*min(t, .15)/.3)**2 if t < .3+1e-9 else 0.; q = np.clip((X[:, 1]-y0)/(top-y0), 0, None)**2; z = np.clip((X[:, 0]-x0)/.05, -1, 1); return amp*s*np.stack([q-.27+op*q*z, 0*q+.15], 1)
    if k == 'fr':                                  # fresh: fr_SEED_n, all drawn: block, slot, matter, pose, load; size of the load from a beam's estimate for a way of about .15 at time .3
        g = np.random.default_rng([int(a[0]), int(a[1])]); A, H = g.uniform(1.2, 1.8, 2); w = 10**g.uniform(-1.7, -.7); x0 = g.uniform(-.2, .2)*A; y0 = -H/2+g.uniform(.25, .5); c.G = 10**g.uniform(2.3, 3.5); c.rho = 10**g.uniform(0, 2); c.drho = g.uniform(-.3, 2.)*c.rho; op = g.uniform(.2, .6)*(1 if w < .08 else g.choice([-1, 1])); si = g.uniform(.2, 1.)*g.choice([-1, 1]); top = H/2; L = top-y0; b = (A-w)/2; c.off = tuple(g.uniform(0, 1, 2)); c.mp = Rigid(np.array([4., 3.05])+g.uniform(-.2, .2, 2), g.uniform(0, 6.28))
        amp = .15*((c.rho*2+c.drho)*2/.2**2+8*4*c.G*b**3/12/b/L**4)*(1 if op > 0 else min(1, w/.15)); c.w, c.x0, c.y0 = w, x0, y0; c.P = fork(A, H, [(x0, w, y0)]); c.read = np.array([[x0, (y0-H/2)/2], [-A/2, top], [x0-w/2, top], [x0+w/2, top], [A/2, top], [-A/2, -H/2], [A/2, -H/2], [x0-w/2-.1, top-.1], [x0+w/2+.1, top-.1]])
        def f(X, t): s = math.sin(math.pi*min(t, .15)/.3)**2 if t < .3+1e-9 else 0.; q = np.clip((X[:, 1]-y0)/L, 0, None)**2; z = np.clip((X[:, 0]-x0)/(w/2), -1, 1); return amp*s*np.stack([si*(q-.27)+op*q*z, 0*q+.15*si], 1)
    c.f = f; c.A = .5*abs((c.P[:, 0]*np.roll(c.P[:, 1], -1)-c.P[:, 1]*np.roll(c.P[:, 0], -1)).sum()); return c
def graded(c, hs, lo, g=.3):
    """rest outline cut into pieces: at most hs, at most .5 slot width near the slot, lo at corners, growing by g; read-out points on the outline are kept as corners"""
    P = c.P; R = [r for r in c.read]; V = []
    for a, b in zip(P, np.roll(P, -1, 0)):
        L = np.hypot(*(b-a)); t = (b-a)/L; s = [0.]
        for r in R:
            u = (r-a)@t; d = abs((r-a)@np.array([-t[1], t[0]]))
            if d < 1e-9 and 1e-9 < u < L-1e-9: s.append(u)
        V += [a+t*u for u in sorted(s)]
    V = np.array(V); o = []; wall = np.zeros(len(P), bool)
    for a, b in zip(V, np.roll(V, -1, 0)):
        L = np.hypot(*(b-a)); m = (a+b)/2; h = hs
        if c.w and abs(m[0]-c.x0) < c.w/2+1e-9 and m[1] < c.P[:, 1].max()-1e-9 and m[1] > c.y0-1e-9: h = min(hs, .5*c.w)
        u = np.linspace(0, L, 4001); k = 1/np.minimum(h, lo+g*np.minimum(u, L-u)); z = np.r_[0, np.cumsum((k[1:]+k[:-1])/2*(u[1]-u[0]))]; n = max(2, math.ceil(z[-1])); o += [a+(b-a)/L*v for v in np.interp(np.arange(n)*z[-1]/n, z, u)]
    return np.array(o)
def books(c, w0, u, u0, F, F0, wf, uf, u0f, loss, work):
    mb = c.rho+c.drho; ke = .5*mb*(w0@(u**2).sum(1))+.5*c.rho*(wf@(uf**2).sum(1)); ko = .5*mb*(w0@(u0**2).sum(1))+.5*c.rho*(wf@(u0f**2).sum(1)); se, so = [.5*c.G*(w0@((z**2).sum((1, 2))-2)) for z in (F, F0)]; return dict(made=float(ke-ko+se-so+loss-work), ke=float(ke), se=float(se), ko=float(ko), loss=float(loss), work=float(work))
