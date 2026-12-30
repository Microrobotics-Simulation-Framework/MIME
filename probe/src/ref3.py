"""Exact-as-possible linear reference: cube (half side 1) in the middle of a closed box room, an eighth of the flow, brick cells graded to the edges, speed order p, pressure p-1.
least of int 2 D:D + beta |u|^2, div u = 0, cube speed 1 along x. python ref3.py OUT.json A,B,C P N Q beta,beta,...  [far=RATIO] [trim=1]
A,B,C half sides of the room; N graded cells towards the cube's planes on each side, factor Q; far: growth of the cells away from the cube. Prints force = 8 x the least."""
import json
import resource
import sys
import time

import netgen.meshing as nm
import ngsolve as ng
import numpy as np
from netgen.csg import Pnt
from ngsolve import dx, div, Grad, InnerProduct as IP, Sym

out = sys.argv[1]
H = [float(v) for v in sys.argv[2].split(",")]
p, N, q = int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
betas = [float(v) for v in sys.argv[6].split(",")]
far = next((float(z[4:]) for z in sys.argv if z.startswith("far=")), 2.)
INV = next((z[4:] for z in sys.argv if z.startswith("inv=")), "sparsecholesky")
t0 = time.time()


def axis(L):
    g = [q ** k for k in range(N, 0, -1)]                       # distances from the plane at 1
    inn = [1 - d for d in g[::-1]]
    up, s = [1 + d for d in g if 1 + d < 1 + .7 * (L - 1)], q
    x = 1 + q
    if L - 1 <= 1.5:
        up += [] if up and up[-1] > 1 + .45 * (L - 1) else [1 + .5 * (L - 1)]
    else:
        d = max(q, .3)
        while (d := d * far) < (L - 1) / 1.3:
            up.append(1 + d)
    return np.array(sorted({0., 1., L} | set(inn) | set(up)))


X = [axis(v) for v in H]
n = [len(x) for x in X]
m = nm.Mesh(3)
names = ["body", "wall", "symx", "symy", "symz"]
for i, z in enumerate(names):
    m.Add(nm.FaceDescriptor(surfnr=i + 1, domin=1, bc=i + 1))
    m.SetBCName(i, z)
m.SetMaterial(1, "flow")
P = {}


def pt(i, j, k):
    if (i, j, k) not in P:
        P[i, j, k] = m.Add(nm.MeshPoint(Pnt(X[0][i], X[1][j], X[2][k])))
    return P[i, j, k]


one = [int(np.argmin(abs(x - 1))) for x in X]
solid = lambda i, j, k: i < one[0] and j < one[1] and k < one[2]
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
                    if w[a] < 0:
                        f = 3 + a
                    elif w[a] > n[a] - 2:
                        f = 2
                    elif solid(*w):
                        f = 1
                    else:
                        continue
                    b1, b2 = (a + 1) % 3, (a + 2) % 3
                    v = []
                    for u1, u2 in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        e = list(c)
                        e[a] += s
                        e[b1] += u1
                        e[b2] += u2
                        v.append(pt(*e))
                    m.Add(nm.Element2D(f, v if s else v[::-1]))
M = ng.Mesh(m)
V = ng.VectorH1(M, order=p, dirichletx="body|wall", dirichlety="body|wall|symx|symy", dirichletz="body|wall|symx|symz")
W = ng.H1(M, order=p - 1)
S = V * W
(u, r), (v, s) = S.TnT()
print("planes", [np.round(x, 4).tolist() for x in X], "cells", M.ne, "unknowns", S.ndof, "coupled", sum(S.FreeDofs(True)), flush=True)
rows = []
for be in betas:
    a = ng.BilinearForm(S, symmetric=True, condense=True)
    a += (2 * IP(Sym(Grad(u)), Sym(Grad(v))) + be * u * v - r * div(v) - s * div(u) - 1e-10 * r * s) * dx
    a.Assemble()
    g = ng.GridFunction(S)
    g.components[0].Set(ng.CF((1, 0, 0)), definedon=M.Boundaries("body"))
    res = g.vec.CreateVector()
    inv = a.mat.Inverse(S.FreeDofs(True), inverse=INV)
    for it in range(2):                                         # a second round takes the roundoff off
        full = -a.mat * g.vec if it == 0 else None
        res.data = -a.mat * g.vec if it == 0 else -a.mat * g.vec
        res.data += a.harmonic_extension_trans * res
        g.vec.data += inv * res
        g.vec.data += a.harmonic_extension * g.vec
        break
    w = g.components[0]
    d = Grad(w)
    I = lambda f: ng.Integrate(f, M, order=2 * p + 2)
    E = 8 * I(2 * IP(Sym(d), Sym(d)) + be * IP(w, w))
    dv = (I(div(w) ** 2) / I(IP(d, d))) ** .5
    loss = 8 * I(2 * IP(Sym(d), Sym(d)))
    rows.append(dict(beta=be, F=E, loss=loss, div=dv, cells=M.ne, unknowns=S.ndof, p=p, N=N, q=q, room=H, sec=time.time() - t0, mem=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6))
    print("beta %g F %.6f loss %.6f  F/6pi %.6f  div %.1e  sec %.0f mem %.1f" % (be, E, loss, E / 6 / np.pi, dv, time.time() - t0, rows[-1]["mem"]), flush=True)
    json.dump(rows, open(out, "w"))
