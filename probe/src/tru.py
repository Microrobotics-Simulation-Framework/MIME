"""own reference: velocity degree P, pressure degree P-1 (both continuous), a new curved mesh a step, backward Euler; work rows from the residual of the discrete equations"""
import math, numpy as np, ngsolve as ng
from ngsolve import dx, InnerProduct, Grad, div, CF, x as X_, y as Y_
from ngsolve.utils import IntegrationRuleSpace
from netgen.geom2d import SplineGeometry
from netgen.meshing import MeshingParameters
ng.ngsglobals.msg_level = 0
def inner(X, c, R, q, sw): y = X-c; return np.stack([q[0]-q[2]*y[:, 1], q[1]+q[2]*y[:, 0]], 1)+y*(sw/(2*math.pi*R*R))
class Step:
    def __init__(s, cs, c, R, h, off, al, dt, prev):
        """h: mesh side over the size asked for by the gap and the radius (1: coarse, .7: fine)"""
        s.cs, s.c, s.R = cs, c.copy(), R.copy(); P = 5; g = SplineGeometry(); V = cs.room; id_ = [g.AppendPoint(*map(float, v)) for v in V]; N = len(V)
        for i in range(N):
            a, b = V[i], V[(i+1) % N]; e = any(np.hypot(*(a-z[:2]))+np.hypot(*(b-z[2:])) < 1e-9 for z in cs.ends); g.Append(['line', id_[i], id_[(i+1) % N]], bc='end' if e else 'wall', leftdomain=1, rightdomain=0)
        for k in range(cs.nb): g.AddCircle(tuple(map(float, c[k])), float(R[k]), leftdomain=0, rightdomain=1, bc='b%d' % k)
        mp = MeshingParameters(maxh=.55*h, grading=.35)
        for k in range(cs.nb):
            t = np.arange(240)*2*math.pi/240; n = np.stack([np.cos(t), np.sin(t)], 1); X = c[k]+R[k]*n; o = [j for j in range(cs.nb) if j != k]; d = cs.dist(X, c[o], R[o]); z = np.minimum(.45*R[k], np.maximum(1.2*d, .1*R[k]*0+1e-9)); z = np.minimum(z, .35)*h
            for x, q, e, m in zip(X, z, d, n): 
                mp.RestrictH(x=float(x[0]), y=float(x[1]), z=0, h=float(q))
                if e < .3*R[k]: y = x+m*e; mp.RestrictH(x=float(y[0]), y=float(y[1]), z=0, h=float(q))
        for v in V: mp.RestrictH(x=float(v[0]), y=float(v[1]), z=0, h=.2*h)
        if cs.blocks: from_ = V[[np.hypot(*(v-np.mean(V, 0))).item() for v in V].index(min(np.hypot(*(v-np.mean(V, 0))) for v in V))]; mp.RestrictH(x=float(from_[0]), y=float(from_[1]), z=0, h=.02*h)
        M = s.M = ng.Mesh(g.GenerateMesh(mp)); M.Curve(P); d = 'wall|'+'|'.join('b%d' % k for k in range(cs.nb)); U = ng.VectorH1(M, order=P, dirichlet=d); Q = ng.H1(M, order=P-1); W = U*Q*ng.NumberSpace(M) if not cs.ends else U*Q; T, Z = W.TnT(); u, p = T[0], T[1]; v, w = Z[0], Z[1]
        D = lambda a: (Grad(a)+Grad(a).trans)*.5
        a = ng.BilinearForm(W, symmetric=False); a += (2*InnerProduct(D(u), D(v))+al*u*v-p*div(v)-w*div(u))*dx
        if not cs.ends: a += (T[2]*w+Z[2]*p)*dx
        a.Assemble(); f = ng.LinearForm(W)
        if al:
            I = IntegrationRuleSpace(M, order=2*P+2); r = I.GetIntegrationRules(); G = [ng.GridFunction(I) for _ in range(4)]; G[0].Interpolate(X_); G[1].Interpolate(Y_); w0 = prev.vel(np.stack([G[0].vec.FV().NumPy(), G[1].vec.FV().NumPy()], 1)); G[2].vec.FV().NumPy()[:] = w0[:, 0]; G[3].vec.FV().NumPy()[:] = w0[:, 1]; f += al*(G[2]*v[0]+G[3]*v[1])*dx(intrules=r)
        f.Assemble(); inv = a.mat.Inverse(W.FreeDofs(), inverse='umfpack'); s.L = []
        for j in range(cs.m):
            l = ng.GridFunction(W); l.vec[:] = 0; e = np.zeros(cs.m); e[j] = 1; val = {}
            for k in range(cs.nb): q = e[3*k:3*k+3]; z = e[-1]*cs.sgn[k]/(2*math.pi*R[k]**2); val['b%d' % k] = CF((q[0]-q[2]*(Y_-c[k][1])+z*(X_-c[k][0]), q[1]+q[2]*(X_-c[k][0])+z*(Y_-c[k][1])))
            l.components[0].Set(M.BoundaryCF(val, default=CF((0, 0))), definedon=M.Boundaries(d)); s.L.append(l)
        s.G = np.zeros((cs.m, cs.m)); s.g0 = np.zeros(cs.m); s.U = {}; un = list(range(6 if cs.tgt else 3)) if cs.free else []; t = f.vec.CreateVector()
        for j in un+[cs.m-1]:
            x = ng.GridFunction(W); x.vec.data = s.L[j].vec; t.data = -1*(a.mat*x.vec); x.vec.data += inv*t; t.data = -1*(a.mat*x.vec); x.vec.data += inv*t; s.U[j] = x; t.data = a.mat*x.vec
            for k in range(cs.m): s.G[k, j] = ng.InnerProduct(s.L[k].vec, t)
        s.H = None
        if al:
            x = s.H = ng.GridFunction(W); x.vec.data = inv*f.vec; t.data = f.vec-a.mat*x.vec; x.vec.data += inv*t; t.data = a.mat*x.vec-f.vec
            for k in range(cs.m): s.g0[k] = ng.InnerProduct(s.L[k].vec, t)
        s.nun = W.ndof; s.W = W; s.L = None
    def finish(s, q):
        s.q = q; x = s.x = ng.GridFunction(s.W); x.vec[:] = 0
        for j, z in s.U.items(): x.vec.data += float(q[j])*z.vec
        if s.H: x.vec.data += s.H.vec
        s.U = s.H = None; u = x.components[0]; s.warn = False; s.marks = dict(div=float(ng.sqrt(ng.Integrate(div(u)**2, s.M)/max(ng.Integrate(InnerProduct(Grad(u), Grad(u)), s.M), 1e-300))))
    def vel(s, X):
        X = np.asarray(X, float).copy(); o = np.zeros((len(X), 2)); left = np.ones(len(X), bool)
        for k in range(s.cs.nb):
            m = left & (np.hypot(*(X-s.c[k]).T) <= s.R[k]*(1+1e-7)); o[m] = inner(X[m], s.c[k], s.R[k], s.q[3*k:3*k+3], s.q[-1]*s.cs.sgn[k]); left &= ~m
        for t in range(3):
            i = np.flatnonzero(left)
            if not len(i): break
            z = s.M(X[i, 0], X[i, 1]); ok = z['nr'] >= 0; 
            if ok.any(): o[i[ok]] = s.x.components[0](z[ok])
            left[i[ok]] = False; b = i[~ok]
            for k in range(s.cs.nb): y = X[b]-s.c[k]; r = np.hypot(*y.T); m = r < s.R[k]*(1+1e-3); X[b[m]] = s.c[k]+y[m]*((s.R[k]*(1+10.**(t-6)))/r[m])[:, None]
        s.lost = int(left.sum()); return o
