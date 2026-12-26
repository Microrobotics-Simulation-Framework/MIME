"""The reference behind the shared interface: rest() and path() on the scenes of iface.py. h = its own largest mesh side (two values, or two orders, give its error)."""
import numpy as np
from fem import *
from ngsolve.utils import IntegrationRuleSpace
from iface import Refused, placed, pose, rate, free, nbody, nend
ng.ngsglobals.msg_level = 0


REST = ((.45, dict(p=5, eps=.01)), (.35, dict(p=6, eps=.003)), (0., dict(p=8, eps=.001)))                      # what goes with h: coarse .5, fine .4, finest .3
PATH = ((.45, dict(p=4, eps=.005, lay=4.)), (.35, dict(p=5, eps=.002, lay=4.)), (0., dict(p=6, eps=.001, lay=3.)))
def size(T, h, k): return dict(next(d for a, d in T if h >= a), **{a: b for a, b in k.items() if b is not None})


class IGeo(Geo):
    """outline of a scene of iface.py with the moving bodies in given poses"""
    def __init__(g, sc, P):
        S = placed(sc, P); g.nb = nbody(sc); W = sc['wall']; g.per = np.zeros(2, bool); g.ends = ('wall', 'wall'); g.shifts = [np.zeros(2)]; g.notes = []; H = np.array(W['hull']); g.lo, g.hi = H.min(0), H.max(0); g.L = g.hi - g.lo; g.S = []; g.solids = []; g.roomp = []; g.c = np.zeros((g.nb, 2)); g.reach = np.zeros(g.nb)
        for r in W['rooms']:
            q = poly(r, -1); g.roomp += q
            for s in flip(q):
                s.side = None
                for k, e in enumerate(W['ends']):
                    E = Seg(e[:2], e[2:])
                    if max(E.dist(np.array([s.p, s.q]))) < 1e-9 * max(g.L): s.side = 'e%d' % k
                g.S.append(s)
        for s in S:
            q = disc(s['disc'][:2], s['disc'][2], s['body']) if s['disc'] else [Seg(a, b, own=s['body']) for r in s['rim'] for a, b in zip(r, r[1:] + r[:1]) if np.hypot(*np.subtract(a, b)) > 1e-12]
            for z in q: z.side = None
            g.S += q; g.solids.append(q)
            if s['body'] >= 0: g.c[s['body']] = s['ref']; g.reach[s['body']] = max(np.hypot(*(z.p - s['ref'])) for z in q)
        g.sc = dict(bodies=[dict(c=tuple(c)) for c in g.c], walls=[], mu=1., rho=sc['rho'])


def flow(sc, P, p, alpha=0., **k): g = IGeo(sc, P); return Flow(g.sc, p, alpha, geo=g, **k)


def ends(f, n):
    """linear forms: volume a time flowing in through each end = load of a unit pressure there. The normal out of the fluid is taken from the outline (solid on the left), not from the mesh, whose sign follows the side's direction"""
    o = []; v = f.X.TestFunction()[0]
    for i in range(n):
        T = [s.tan(.5) for s in f.g.S if s.side == 'e%d' % i][0]; l = ng.LinearForm(f.X); l += (v[0] * float(T[1]) - v[1] * float(T[0])) * ds('e%d' % i, bonus_intorder=2); l.Assemble(); o.append(l)
    return o


def rest(sc, h=.5, off=None, t=0., pts=None, **k):
    k = size(REST, h, k); p = k.pop('p')
    try: f = flow(sc, pose(sc, t), p, h=h, **k); G = f.units()
    except Invalid as e: raise Refused(str(e))
    m, e = 3 * f.g.nb, nend(sc); E = ends(f, e); G = G + [f.solve(None, l) for l in E]; f.lifts(); R = np.zeros((m + e, m + e)); q = np.eye(m + e)[:, :m]
    for j, s in enumerate(G):
        R[:m, j] = -f.force(s, None if j < m else E[j - m]); R[m:, j] = [ng.InnerProduct(l.vec, s.vec) for l in E]
    a = np.outer(*(np.sqrt(np.abs(np.diag(R))),) * 2); sg = np.where(np.arange(m + e) < m, 1, -1); f.asym = float(np.max(np.abs(R - np.outer(sg, sg) * R.T) / a)) if m + e else 0.
    u = f.at(G, pts, q) if pts is not None and len(pts) else np.zeros((m + e, 0, 2))
    return dict(R=R, u=u, n=f.n, asym=f.asym, res=f.res[-1], leak=f.worst, miss=getattr(f, 'miss', 0), div=max(f.moments(s)['div'] for s in G), rooms=f.nroom, tries=f.g.tries)


class March:
    """backward Euler with a new fitted mesh a step; the old field is read at the new integration points (rigid speeds where a solid was)"""
    def __init__(s, sc, dt, t0=0., h=.5, p=4, eps=.005, lay=4., **k):
        s.quad = k.pop('quad', 1); s.carry = k.pop('carry', False); s.sc = sc; s.dt = dt; s.t = t0; s.k = dict(h=h, eps=eps, **k); s.p = p; s.lay = lay * (dt / sc['rho']) ** .5; s.fr = np.array(free(sc), bool); s.P = pose(sc, t0); s.q = rate(sc, t0); s.q[s.fr] = 0; s.miss = 0; s.n = []; s.tries = 0
        s.f = flow(sc, s.P, p, **s.k); s.u = s.f.solve(s.q.ravel()) if s.f.g.nb else ng.GridFunction(s.f.X)
        if s.fr.any(): s.u.vec[:] = 0; s.q[:] = 0
    def step(s):
        sc = s.sc; s.t += s.dt; P = pose(sc, s.t); q = rate(sc, s.t)
        if s.fr.any(): P[s.fr] = s.P[s.fr] + s.dt * s.q[s.fr]
        al = sc['rho'] / s.dt; f = flow(sc, P, s.p, al, lay=s.lay, **s.k); o = 2 * s.p + s.quad; I = IntegrationRuleSpace(f.m, order=o); r = I.GetIntegrationRules(); gx, gy, wx, wy = (ng.GridFunction(I) for _ in range(4)); gx.Interpolate(X_); gy.Interpolate(Y_); X = np.stack([gx.vec.FV().NumPy(), gy.vec.FV().NumPy()], 1)
        w = s.f.at([s.u], X, [s.q])[0]
        if s.carry: w = s.f.at([s.u], X - s.dt * w, [s.q])[0]     # transport on (never in a scored run): old speed read at x - dt u_old(x), a solid's rigid speed inside it
        s.miss = max(s.miss, s.f.miss); wx.vec.FV().NumPy()[:] = w[:, 0]; wy.vec.FV().NumPy()[:] = w[:, 1]; v = f.X.TestFunction()[0]; l = ng.LinearForm(f.X); l += al * (wx * v[0] + wy * v[1]) * dx(intrules=r); l.Assemble()
        if s.fr.any():
            f.lifts(); G = f.units(); H = f.solve(None, l); A = np.array([-f.force(z) for z in G]).T; b = -f.force(H, l); q = q.ravel(); m = np.repeat(s.fr, 3); M = np.concatenate([[z['free']['mass']] * 2 + [z['free']['inertia']] if 'free' in z else [0.] * 3 for z in sc['paths']]); L = np.concatenate([z['free']['load'] if 'free' in z else [0.] * 3 for z in sc['paths']])
            K = np.diag(M / s.dt) + A; rh = L + M / s.dt * s.q.ravel() - b - A[:, ~m] @ q[~m]; q[m] = np.linalg.solve(K[np.ix_(m, m)], rh[m]); u = ng.GridFunction(f.X); u.vec.data = H.vec
            for c, z in zip(q, G): u.vec.data += float(c) * z.vec
            q = q.reshape(-1, 3)
        else: u = f.solve(q.ravel(), l)
        F = -f.force(u, l).reshape(-1, 3); s.f, s.u, s.q, s.P = f, u, q, P; s.n.append(f.n); s.tries += f.g.tries; s.leak = max(getattr(s, 'leak', 0.), f.worst); return F


def path(sc, h=.5, off=None, dt=.01, steps=10, pts=None, every=1, t0=0., **k):
    k = size(PATH, h, k)
    try: s = March(sc, dt, t0, h, **k)
    except Invalid as e: raise Refused(str(e))
    o = dict(t=[], pose=[], q=[], F=[], Q=[], u=[], tu=[])
    for i in range(1, steps + 1):
        F = s.step(); o['t'].append(s.t); o['pose'].append(s.P.copy()); o['q'].append(s.q.copy()); o['F'].append(F); o['Q'].append([ng.InnerProduct(l.vec, s.u.vec) for l in ends(s.f, nend(sc))])
        if pts is not None and i % every == 0: z = s.f.at([s.u], pts, [s.q])[0]; z[s.f.own != -9] = np.nan; o['u'].append(z); o['tu'].append(s.t)
    o = {a: np.array(b) for a, b in o.items()}; o['Q'] = o['Q'].reshape(steps, -1); o.update(n=int(np.median(s.n)), miss=s.miss, tries=s.tries, leak=s.leak); return o
