"""Reference: fitted curved triangles graded to edges and gaps, velocity order p, pressure order p - 1, direct solve."""
import numpy as np
from netgen.geom2d import SplineGeometry
from netgen.meshing import MeshingParameters
from ngsolve import *
from geom import segdist


def mesh(sc, hmax=.5, eps=.02, gapel=1., fac=1., alpha=0.):
    """sc: Scene whose solids are simple closed outlines or discs (solid 0: the cavity's rim, fluid inside)."""
    g = SplineGeometry(); S = []; sid = []
    for k, q in enumerate(sc.solids):
        a = q.segs(); S.append(a); sid += [k] * len(a)
    S = np.vstack(S); sid = np.array(sid); circ = [(c, k) for k, q in enumerate(sc.solids) for c in q.circ]
    for k, q in enumerate(sc.solids):
        for p in q.outline:
            A = .5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]); p = p if A > 0 else p[::-1]
            i = [g.AppendPoint(*map(float, v)) for v in p]
            for a in range(len(i)): g.Append(['line', i[a], i[(a + 1) % len(i)]], leftdomain=int(k == 0), rightdomain=int(k > 0), bc='s%d' % k)
        for c in q.circ: g.AddCircle((c[0], c[1]), c[2], leftdomain=0, rightdomain=1, bc='s%d' % k)
    mp = MeshingParameters(maxh=hmax, grading=.3); R = lambda p, h: mp.RestrictH(x=float(p[0]), y=float(p[1]), z=0, h=float(h))

    lay = 1.5 / alpha ** .5 if alpha else 1e300

    def gap(p, k, e):
        """distance to other solids and to the solid's own sides that are not next to side e."""
        o = 1e300; m = sid != k
        if m.any(): o = segdist(p, S[m]).min()
        own = [j for j in range(len(S)) if sid[j] == k and j != e and np.abs(S[j, :2] - S[e, 2:]).max() > 1e-12 and np.abs(S[j, 2:] - S[e, :2]).max() > 1e-12] if e is not None else []
        if own: o = min(o, segdist(p, S[own]).min())
        for c, kk in circ:
            if kk != k: o = min(o, abs(np.hypot(p[0] - c[0], p[1] - c[1]) - c[2]))
        return o
    for e in range(len(S)):
        a, b = S[e, :2], S[e, 2:]; L = np.hypot(*(b - a)); t = 0.
        while t < L:
            p = a + (b - a) * t / L; d = gap(p, sid[e], e); st = min(max(gapel * d, 1e-5), hmax, lay if sid[e] else hmax)
            if st < hmax: R(p, st)
            t += st / 2
        for p, q, s in ((a, b, 1), (b, a, 1)):
            z = min(gap(p + 1e-9 * (q - p), sid[e], e), hmax) * eps * fac; t = 0.; n = 0
            while t < min(L, hmax) and n < 60:
                R(p + (q - p) * t / L, max(min(z, lay), min(.5 * t, lay)) if sid[e] else max(z, .5 * t)); t += max(z, .5 * t) / 2; n += 1
    for c, k in circ:
        a = 0.
        while a < 2 * np.pi:
            p = np.array([c[0] + c[2] * np.cos(a), c[1] + c[2] * np.sin(a)]); st = min(gapel * gap(p, k, None), hmax, lay, .5 * c[2]); R(p, st); a += st / 2 / c[2]
    return g.GenerateMesh(mp)


def resist(sc, p=5, probe=None, alpha=0., **kw):
    m = Mesh(mesh(sc, alpha=alpha, **kw)); m.Curve(p + 1); nb = max(q.body for q in sc.solids) + 1
    X = VectorH1(m, order=p, dirichlet='.*') * H1(m, order=p - 1) * NumberSpace(m); (u, q, n), (v, r, k) = X.TnT()
    a = BilinearForm(X, symmetric=True)
    a += (2 * InnerProduct(Sym(Grad(u)), Sym(Grad(v))) - div(u) * r - div(v) * q + n * r + k * q + alpha * u * v) * dx
    a.Assemble(); inv = a.mat.Inverse(X.FreeDofs(), inverse='umfpack'); G = []; f = LinearForm(X).Assemble()
    for b in range(nb):
        cx, cy = sc.centres[b]
        for w in (CF((1, 0)), CF((0, 1)), CF((-(y - cy), x - cx))):
            s = GridFunction(X); s.components[0].Set(m.BoundaryCF({'s%d' % i: w for i, o in enumerate(sc.solids) if o.body == b}, default=CF((0, 0))), definedon=m.Boundaries('.*'))
            r_ = s.vec.CreateVector()
            for _ in range(2): r_.data = -1. * (a.mat * s.vec); s.vec.data += inv * r_
            G.append(s)
    E = lambda s: Sym(Grad(s.components[0])); n = len(G)
    R = np.array([[Integrate(2 * InnerProduct(E(G[i]), E(G[j])) + alpha * InnerProduct(G[i].components[0], G[j].components[0]), m, order=2 * p) for j in range(n)] for i in range(n)])
    dv = max(Integrate(div(s.components[0]) ** 2, m) ** .5 for s in G)
    return (R, X.ndof, dv) if probe is None else (R, X.ndof, dv, [[s.components[0](m(*q)) for q in probe] for s in G])
