"""Second method for the cube held in a stream: fitted tetrahedra, quarter of the flow, order p speed / p-1 pressure, steady, Newton. Half side 1, stream 1 along x, far edges R away (sides, front: stream; back: no load).
# NOTE: the logs of launch k0 were printed with a drag number half as large (divided by 2 Re, not Re): double them
python cube3.py R H LAY EPS p Re Re ...   H far cell, LAY cell on the cube, EPS cell on its edges -> drag number by side"""
import sys, time, numpy as np, ngsolve as ng
from ngsolve import dx, InnerProduct as IP, Grad, Sym, div
from netgen.occ import Box, Pnt, OCCGeometry
R, H, LAY, EPS = map(float, sys.argv[1:5]); p = int(sys.argv[5]); Re = [float(v) for v in sys.argv[6:]]; t0 = time.time()
D = Box(Pnt(-R, 0, 0), Pnt(1.5*R, R, R)); C = Box(Pnt(-1, -2, -2), Pnt(1, 1, 1))
F = D-C
for f in F.faces:
    c = f.center; q = (c.x, c.y, c.z)
    if abs(q[1]) < 1e-9: f.name = 'symy'
    elif abs(q[2]) < 1e-9: f.name = 'symz'
    elif max(abs(q[0]), abs(q[1]), abs(q[2])) < 1.01: f.name = 'body'; f.maxh = LAY
    elif abs(q[0]-1.5*R) < 1e-9: f.name = 'out'
    else: f.name = 'far'
for e in F.edges:
    c = e.center
    if max(abs(c.x), abs(c.y), abs(c.z)) < 1.01 and sum(abs(abs(v)-1) < 1e-9 for v in (c.x, c.y, c.z)) == 2: e.maxh = EPS
m = ng.Mesh(OCCGeometry(F).GenerateMesh(maxh=H, grading=.3))
V = ng.VectorH1(m, order=p, dirichletx='body|far', dirichlety='body|far|symy', dirichletz='body|far|symz'); Q = ng.H1(m, order=p-1); X = V*Q; (u, r), (v, q) = X.TnT()
print('cells', m.ne, 'unknowns', X.ndof, flush=True)
g = ng.GridFunction(X); w = g.components[0]; w.Set(ng.CF((1, 0, 0)), definedon=m.Boundaries('far')); tst = ng.GridFunction(X); tst.components[0].Set(ng.CF((1, 0, 0)), definedon=m.Boundaries('body'))
rho = ng.Parameter(0.); a = ng.BilinearForm(X); a += (2*IP(Sym(Grad(u)), Sym(Grad(v)))-r*div(v)-q*div(u)+rho*IP(Grad(u)*u, v))*dx(bonus_intorder=1)
res, d = g.vec.CreateVector(), g.vec.CreateVector()
for k in [0.]+Re:
    rho.Set(k/2)
    for it in range(12):
        a.Apply(g.vec, res); a.AssembleLinearization(g.vec); d.data = a.mat.Inverse(X.FreeDofs(), inverse='umfpack')*res; g.vec.data -= d; n = max(abs(np.array(d.FV().NumPy()[:V.ndof])))
        if n < 1e-7: break
    a.Apply(g.vec, res); f = -4*ng.InnerProduct(res, tst.vec)
    print('Re', k, 'drag number' if k else 'force / (6 pi mu U side)', round(f/k if k else f/(12*np.pi), 5), 'rounds', it+1, round(time.time()-t0), 's', flush=True)
