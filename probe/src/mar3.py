"""Second reference for the moving cube: bricks graded to the cube's edges, speed order p, pressure p-1, a quarter of the flow (y and z mirrors), mesh stretched along x as the cube moves (its planes stay on the cube),
second order backward steps, carrying taken with the speed foretold from the two last steps, one linear solve a step. Cube side 2 in the room 5.6 x 3.8 x 3.8 from x = 2.2, speed 1 (soft start .4).
python mar3.py OUT.npz RHO DT T P N Q [carry=1] [start=soft|sudden]    force = weak residual on the cube, x 4"""
import resource
import sys
import time

import netgen.meshing as nm
import ngsolve as ng
import numpy as np
from netgen.csg import Pnt
from ngsolve import dx, div, Grad, InnerProduct as IP, Sym

out, rho, dt, T, p, N, q = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), float(sys.argv[7])
opt = dict(z.split("=") for z in sys.argv[8:])
carry = float(opt.get("carry", 1))
L, W, T0, c0 = 5.6, 1.9, .4, 2.2
way = (lambda t: (t / 2 - T0 / 2 / np.pi * np.sin(np.pi * t / T0), np.sin(np.pi * t / T0 / 2) ** 2) if t < T0 else (t - T0 / 2, 1.))
cm = 2.6                                                            # the mesh is made with the cube here
g = [q ** k for k in range(N, 0, -1)]
half = np.array(sorted({0., 1., W} | {1 - d for d in g} | {1 + d for d in g if d < .7 * (W - 1)} | {1 + .55 * (W - 1)}))
left, right = cm - 1, L - cm - 1
side = lambda D: [d for d in g if d < .7 * D] + [D * z for z in (.3, .6) if D * z > g[-1] * 1.4]
xs = np.array(sorted({0., L, cm - 1, cm + 1, cm} | {cm - 1 + d for d in g} | {cm + 1 - d for d in g} | {cm - 1 - d for d in side(left)} | {cm + 1 + d for d in side(right)}))
X = [xs, half, half]
m = nm.Mesh(3)
for i, z in enumerate(["body", "wall", "symy", "symz"]):
    m.Add(nm.FaceDescriptor(surfnr=i + 1, domin=1, bc=i + 1))
    m.SetBCName(i, z)
m.SetMaterial(1, "flow")
P, n = {}, [len(x) for x in X]


def pt(i, j, k):
    if (i, j, k) not in P:
        P[i, j, k] = m.Add(nm.MeshPoint(Pnt(X[0][i], X[1][j], X[2][k])))
    return P[i, j, k]


mid = [(x[1:] + x[:-1]) / 2 for x in X]
solid = lambda i, j, k: abs(mid[0][i] - cm) < 1 and mid[1][j] < 1 and mid[2][k] < 1
for i in range(n[0] - 1):
    for j in range(n[1] - 1):
        for k in range(n[2] - 1):
            if solid(i, j, k):
                continue
            m.Add(nm.Element3D(1, [pt(i, j, k), pt(i + 1, j, k), pt(i + 1, j + 1, k), pt(i, j + 1, k), pt(i, j, k + 1), pt(i + 1, j, k + 1), pt(i + 1, j + 1, k + 1), pt(i, j + 1, k + 1)]))
            c = (i, j, k)
            for a in range(3):
                for s in (0, 1):
                    w = list(c)
                    w[a] += 1 if s else -1
                    f = (2 if a == 0 else 2 + a) if w[a] < 0 else 2 if w[a] > n[a] - 2 else 1 if solid(*w) else 0
                    if not f:
                        continue
                    b1, b2, v = (a + 1) % 3, (a + 2) % 3, []
                    for u1, u2 in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        e = list(c)
                        e[a] += s
                        e[b1] += u1
                        e[b2] += u2
                        v.append(pt(*e))
                    m.Add(nm.Element2D(f, v if s else v[::-1]))
M = ng.Mesh(m)
V = ng.VectorH1(M, order=p, dirichletx="body|wall", dirichlety="body|wall|symy", dirichletz="body|wall|symz")
S = V * ng.H1(M, order=p - 1)
(u, r), (v, s) = S.TnT()
print("planes", [np.round(x, 3).tolist() for x in X], "cells", M.ne, "unknowns", S.ndof, "coupled", sum(S.FreeDofs(True)), flush=True)
D = ng.VectorH1(M, order=1)
shift, wm = ng.GridFunction(D), ng.GridFunction(D)
x = ng.x
hat = ng.IfPos(cm - 1 - x, x / (cm - 1), ng.IfPos(x - cm - 1, (L - x) / (L - cm - 1), 1))      # share of the cube's way
gh = ng.GridFunction(D)
gh.Set(ng.CF((hat, 0, 0)))
u0, u1, us = (ng.GridFunction(S) for _ in range(3))
now = ng.GridFunction(S)
tst = ng.GridFunction(S)
tst.components[0].Set(ng.CF((1, 0, 0)), definedon=M.Boundaries("body"))
one = ng.GridFunction(S)
one.components[0].Set(ng.CF((1, 0, 0)), definedon=M.Boundaries("body"))
a0, a1, a2 = ng.Parameter(0), ng.Parameter(0), ng.Parameter(0)
speed = us.components[0] - wm
A = ng.BilinearForm(S, condense=True)
A += (2 * IP(Sym(Grad(u)), Sym(Grad(v))) - r * div(v) - s * div(u) - 1e-10 * r * s + rho * a0 * u * v + rho * carry * IP(Grad(u) * speed, v)) * dx
f = ng.LinearForm(S)
f += -rho * (a1 * u1.components[0] + a2 * u0.components[0]) * v * dx
rows, t, t0 = [(0., 0., c0)], 0., time.time()
for k in range(1, int(round(T / dt)) + 1):
    t = k * dt
    way_, V1 = way(t)
    shift.vec.data = (c0 + way_ - cm) * gh.vec
    wm.vec.data = V1 * gh.vec
    if k == 1:
        a0.Set(1 / dt), a1.Set(-1 / dt), a2.Set(0)
        us.vec.data = u1.vec
    else:
        a0.Set(1.5 / dt), a1.Set(-2 / dt), a2.Set(.5 / dt)
        us.vec.data = 2 * u1.vec - u0.vec
    M.SetDeformation(shift)
    A.Assemble()
    f.Assemble()
    now.vec.data = V1 * one.vec
    res = f.vec.CreateVector()
    res.data = f.vec - A.mat * now.vec
    res.data += A.harmonic_extension_trans * res
    now.vec.data += A.mat.Inverse(S.FreeDofs(True), inverse="umfpack") * res
    now.vec.data += A.harmonic_extension * now.vec
    now.vec.data += A.inner_solve * res if False else A.inner_solve * f.vec
    # push: residual of the full equations against 1 on the cube's nodes
    U, R_ = now.components
    y = tst.components[0]
    I = lambda z: ng.Integrate(z, M, order=3 * p)
    dU = a0 * U + a1 * u1.components[0] + a2 * u0.components[0]
    F = 4 * I(2 * IP(Sym(Grad(U)), Sym(Grad(y))) - R_ * div(y) + rho * dU * y + rho * carry * IP(Grad(U) * speed, y))
    M.UnsetDeformation()
    u0.vec.data, u1.vec.data = u1.vec, now.vec
    rows.append((t, F, c0 + way_))
    np.savez(out, rows=np.array(rows), args=sys.argv[1:])
    if k < 4 or k % 4 == 0:
        print("t %.4f F %.4f sec %.0f mem %.1f" % (t, F, time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6), flush=True)
