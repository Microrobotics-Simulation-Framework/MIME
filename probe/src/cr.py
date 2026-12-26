"""reference: a new fitted mesh a step; swelling as speeds given on the discs"""
import math, numpy as np, ngsolve as ng
from ngsolve.utils import IntegrationRuleSpace
from ngsolve import dx, CF, x as X_, y as Y_
import ref
from ref import IGeo, PATH, size, ends
from fem import Flow
from scn import inner
class FlowS(Flow):
    def rigid(f, W):
        d = {}
        for n in f.g.names:
            if n[0] == 'b': b = int(n[1:].split('_')[0]); c = f.sc['bodies'][b]['c']; w = W[3*b:3*b+3]; k = W[-1]*f.cs.sgn[b]/(2*math.pi*f.RR[b]**2); d[n] = CF((w[0]-w[2]*(Y_-c[1])+k*(X_-c[0]), w[1]+w[2]*(X_-c[0])+k*(Y_-c[1])))
        return d
class Step:
    def __init__(s, cs, c, R, h, off, al, dt, prev, bad=1.):
        k = size(PATH, h, {}); p = k.pop('p'); lay = k.pop('lay'); k['lay'] = lay*(dt/1.)**.5; sc = cs.scene(c, R); s.cs, s.c, s.R = cs, c.copy(), R.copy(); g = IGeo(sc, np.zeros((cs.nb, 3))); FlowS.cs = cs; FlowS.RR = R; f = s.f = FlowS(g.sc, p, al, geo=g, h=h, **k); l = None; s.sc = sc; m = cs.m
        if al:
            I = IntegrationRuleSpace(f.m, order=2*p+1); r = I.GetIntegrationRules(); gx, gy, wx, wy = (ng.GridFunction(I) for _ in range(4)); gx.Interpolate(X_); gy.Interpolate(Y_); w = prev.vel(np.stack([gx.vec.FV().NumPy(), gy.vec.FV().NumPy()], 1)); wx.vec.FV().NumPy()[:] = w[:, 0]; wy.vec.FV().NumPy()[:] = w[:, 1]; v = f.X.TestFunction()[0]; l = ng.LinearForm(f.X); l += al*(wx*v[0]+wy*v[1])*dx(intrules=r); l.Assemble()
        Lf = [f.lift(w) for w in np.eye(m)]; f.Lf = Lf; un = list(range(m)) if cs.free else [m-1]; s.G = np.zeros((m, m)); s.g0 = np.zeros(m); s.sol = {}
        for j in un: u = f.solve(np.eye(m)[j]); s.sol[j] = u; s.G[:, j] = -f.force(u)
        s.hist = None
        if al: s.hist = f.solve(None, l); s.g0 = -f.force(s.hist, l)
        s.nun = f.n; s.nadd = 0
    def finish(s, q):
        s.q = q; u = ng.GridFunction(s.f.X); u.vec[:] = 0
        for j, z in s.sol.items(): u.vec.data += float(q[j])*z.vec
        if s.hist is not None: u.vec.data += s.hist.vec
        s.u = u; s.Q = np.array([ng.InnerProduct(l.vec, u.vec) for l in ends(s.f, len(s.sc['wall']['ends']))]); s.warn = False; s.marks = dict(leak=float(s.f.worst)); s.sol = s.hist = None
    def vel(s, X):
        o = s.f.at([s.u], X)[0]; w = s.f.own
        for b in range(s.cs.nb): m = w == b; o[m] = inner(np.asarray(X)[m], s.c[b], s.R[b], s.q[3*b:3*b+3], s.q[-1]*s.cs.sgn[b])
        return o
