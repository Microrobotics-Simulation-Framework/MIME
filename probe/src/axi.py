"""Ball moving straight towards the floor of a round can of water, with inertia: ring by ring (2-D in radius and height), fitted moving mesh, public library ngsolve.
usage: axi.py '{"rho":100,"dt":0.0125,...}' out.json"""
import sys, json, time
import numpy as np
from ngsolve import *
from netgen.occ import *
P = dict(rho=100., mu=1., dt=.0125, k=4, h=.5, hb=.1, lay=.02, R=3., H=5., gap=None, T=1., order=3); P.update(json.loads(sys.argv[1])); rho, mu, dt, k = P['rho'], P['mu'], P['dt'], P['k']; SetNumThreads(4); t0 = time.time()
def way(t): z = np.clip(t / .25, 0, 1); return .25 * (z ** 3 - z ** 4 / 2) + max(t - .25, 0)
def rate(t): z = np.clip(t / .25, 0, 1); return z * z * (3 - 2 * z)
slow = P['gap'] is not None; zs = 1.45 if not slow else 1 + max(P['gap'], .3); wp = WorkPlane(Axes((0, 0, 0), Z, X))
big = wp.MoveTo(0, 0).Rectangle(P['R'], P['H']).Face(); box = big
ball = WorkPlane(Axes((0, zs, 0), Z, X)).Circle(0, 0, 1).Face(); sh = WorkPlane(Axes((0, zs, 0), Z, X)).Circle(0, 0, 1 + 4 * P['lay']).Face()      # a thin band of fine cells round the ball
fl = WorkPlane(Axes((0, 0, 0), Z, X)).Rectangle(P['R'], 4 * P['lay']).Face(); f1 = (box * sh) - ball; f2 = fl * box; f3 = box - sh - fl; f1.faces.maxh = P['lay'] * 2; f2.faces.maxh = P['lay'] * 3; f3.faces.maxh = P['h']
g = Glue([f1, f2, f3]) ; 
for e in g.edges:
    c = e.center; bb = e.bounding_box
    if abs(bb[0].x) < 1e-5 and abs(bb[1].x) < 1e-5: e.name = 'axis'
    elif abs(bb[0].y) < 1e-5 and abs(bb[1].y) < 1e-5: e.name = 'floor'
    elif abs(bb[0].y - P['H']) < 1e-5: e.name = 'top'
    elif abs(bb[0].x - P['R']) < 1e-5: e.name = 'can'
    elif all(abs(np.hypot(w.x, w.y - zs) - 1) < 1e-6 for w in (e.start, e.end)): e.name = 'ball'
    else: e.name = 'in'
m = Mesh(OCCGeometry(g, dim=2).GenerateMesh(maxh=P['h'], grading=.3)); m.Curve(k); VD = VectorH1(m, order=2); D, D1, D2, D3, W = [GridFunction(VD) for _ in range(5)]; m.SetDeformation(D); HD = H1(m, order=2, dirichlet='ball|floor|top')
here = zs
def moveto(znew):
    global here
    if abs(znew - here) < 1e-15: return
    q = GridFunction(HD); q.Set(znew - here, definedon=m.Boundaries('ball')); u, v = HD.TnT(); a = BilinearForm(HD); a += grad(u) * grad(v) * dx; a.Assemble(); r = q.vec.CreateVector(); r.data = -(a.mat * q.vec); q.vec.data += a.mat.Inverse(HD.FreeDofs(), inverse='sparsecholesky') * r; D.components[1].vec.data += q.vec; here = znew
goal = 1 + P['gap'] if slow else 1.975; s0 = here
for j in range(1, 21): moveto(s0 + (goal - s0) * j / 20)
VR = H1(m, order=k, dirichlet='ball|floor|top|can|axis'); VZ = H1(m, order=k, dirichlet='ball|floor|top|can'); Q = H1(m, order=k - 1); N_ = VR * VZ * Q; (ur, uz, p), (vr, vz, q) = N_.TnT(); G = [GridFunction(N_) for _ in range(4)]; free = N_.FreeDofs(); dI = dx(bonus_intorder=4); al = Parameter(0); hr, hz = GridFunction(VR), GridFunction(VZ); cr, cz = GridFunction(VR), GridFunction(VZ)
A = BilinearForm(N_); d = lambda f: grad(f)
A += (2 * mu * (d(ur)[0] * d(vr)[0] + d(uz)[1] * d(vz)[1] + ur * vr / x ** 2 + .5 * (d(ur)[1] + d(uz)[0]) * (d(vr)[1] + d(vz)[0])) + al * (ur * vr + uz * vz) - p * (d(vr)[0] + vr / x + d(vz)[1]) - q * (d(ur)[0] + ur / x + d(uz)[1]) - 1e-10 / max(rho, mu) * p * q) * x * dI
if not slow: A += rho * ((cr - W[0]) * d(ur)[0] + (cz - W[1]) * d(ur)[1]) * vr * x * dI + rho * ((cr - W[0]) * d(uz)[0] + (cz - W[1]) * d(uz)[1]) * vz * x * dI
L = LinearForm(N_); L += (hr * vr + hz * vz) * x * dI; wb = GridFunction(N_); wb.components[1].Set(1, definedon=m.Boundaries('ball'))
def solve(V):
    A.Assemble(); L.Assemble(); g = G[0]; g.vec[:] = 0; g.vec.data = V * wb.vec; r = L.vec.CreateVector(); r.data = L.vec - A.mat * g.vec; inv = A.mat.Inverse(free, inverse='pardiso'); g.vec.data += inv * r; r.data = L.vec - A.mat * g.vec; g.vec.data += inv * r; r.data = A.mat * g.vec - L.vec; return 2 * np.pi * InnerProduct(wb.vec, r)
out = dict(P=P, ne=m.ne, ndof=N_.ndof, t=[0.], F=[0.], E=[0.], loss=[0.])
def en(): u = G[0].components; return 2 * np.pi * .5 * rho * Integrate((u[0] ** 2 + u[1] ** 2) * x, m, order=12), 2 * np.pi * mu * 2 * Integrate((d(u[0])[0] ** 2 + d(u[1])[1] ** 2 + (u[0] / x) ** 2 + .5 * (d(u[0])[1] + d(u[1])[0]) ** 2) * x, m, order=12)
if slow: F = solve(-1.); print('elements', m.ne, 'F', -F / 6 / np.pi, 'x 6 pi'); out['F'] = [F]
else:
    n = round(P['T'] / dt); co = {2: (1.5, -2, .5, 0), 3: (11 / 6, -3, 1.5, -1 / 3)}[P['order']]; ex = {2: (2, -1, 0), 3: (3, -3, 1)}[P['order']]
    for q_ in (D1, D2, D3): q_.vec.data = D.vec
    al.Set(rho * co[0] / dt)
    for j in range(1, n + 1):
        t = j * dt; moveto(1.975 - way(t)); W.vec.data = co[0] / dt * D.vec + co[1] / dt * D1.vec + co[2] / dt * D2.vec + co[3] / dt * D3.vec
        for c, h_, i in ((cr, hr, 0), (cz, hz, 1)): c.vec.data = ex[0] * G[1].components[i].vec + ex[1] * G[2].components[i].vec + ex[2] * G[3].components[i].vec; h_.vec.data = -rho / dt * (co[1] * G[1].components[i].vec + co[2] * G[2].components[i].vec + co[3] * G[3].components[i].vec)
        F = solve(-rate(t)); e, l = en(); out['t'].append(t); out['F'].append(F); out['E'].append(e); out['loss'].append(l)
        for i in (3, 2, 1): G[i].vec.data = G[i - 1].vec
        D3.vec.data = D2.vec; D2.vec.data = D1.vec; D1.vec.data = D.vec
        if j % max(1, n // 20) == 0: print(f'{t:.4f} {F:.5f} {e:.5f} {l:.4f} {time.time() - t0:.0f}', flush=True)
json.dump(out, open(sys.argv[2], 'w')); print('elements', m.ne, 'unknowns', N_.ndof, 'seconds', round(time.time() - t0))
