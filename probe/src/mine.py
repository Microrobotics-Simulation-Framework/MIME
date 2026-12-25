"""Second, separate fitted solver for slow plane flow at rest. Continuous velocity of order p, element-wise pressure of order p - 2 (volume kept in every element), NO pressure penalty:
one pressure number of each closed room is pinned instead. Outline by solid modelling, own size rule. Forces from the energy, not from boundary reactions."""
import numpy as np, scipy.sparse as sp, ngsolve as ng
from netgen.occ import WorkPlane, OCCGeometry, Circle, Axes, Face, Pnt, Glue
from netgen.meshing import MeshingParameters
from iface import *
ng.ngsglobals.msg_level = 0


def rest(sc, h=.5, off=None, t=0., pts=None, p=5, gapel=1.2, eps=.03):
    S = placed(sc, pose(sc, t)); nb = nbody(sc); ne = nend(sc)
    def face(q):
        q = np.asarray(q, float); w = WorkPlane().MoveTo(*q[0])
        for a in q[1:]: w = w.LineTo(*a)
        return w.Close().Face()
    F = None
    for r in sc['wall']['rooms']:
        f = face(r if area(r) > 0 else r[::-1]); F = f if F is None else F+f
    for s in S:
        if s['disc']: F = F-WorkPlane().MoveTo(s['disc'][0], s['disc'][1]).Circle(s['disc'][2]).Face()
        else:
            q = face(s['rim'][0] if area(s['rim'][0]) > 0 else s['rim'][0][::-1])
            for z in s['rim'][1:]: q = q-face(z if area(z) > 0 else z[::-1])
            F = F-q
    # outline as fine segments, for sizes and for naming
    A = []; B = []; own = []; J = []
    def add(P, o, c):
        P = np.asarray(P, float); Q = np.roll(P, -1, 0)
        for i in range(len(P)): A.append(P[i]); B.append(Q[i]); own.append(o); J.append(c)
    for r in sc['wall']['rooms']: add(r, -1, 0)
    for s in S:
        for r in (s['rim'] or [_o(s)]): add(r, s['body'], 1 if s['disc'] else 0)
    A, B, own, J = map(np.array, (A, B, own, J)); L = np.hypot(*(B-A).T)
    mp = MeshingParameters(maxh=h, grading=.3)
    for i in range(len(A)):
        if L[i] < 1e-12: continue
        near = np.array([min(np.hypot(*(u-v)) for u in (A[i], B[i]) for v in (A[j], B[j])) < 1e-10 or (J[i] and own[j] == own[i]) for j in range(len(A))]); near = near.astype(bool); O = ~near; u = 0.
        while u <= 1.:
            x = A[i]+u*(B[i]-A[i]); d = segd(x[None], A[O], B[O])[0].min() if O.any() else h; z = min(h, gapel*d)
            if not J[i]: c = min(np.hypot(*(x-A[i])), np.hypot(*(x-B[i]))); z = min(z, max(eps*min(h, L[i]), .6*c))
            mp.RestrictH(x=float(x[0]), y=float(x[1]), z=0, h=float(z)); 
            if u == 1.: break
            u = min(1., u+.5*z/L[i])
    def who(c, tol=1e-6):
        for k, e in enumerate(sc['wall']['ends']):
            if segd(np.array(c)[None], [e[:2]], [e[2:]])[0, 0] < tol: return 'e%d' % k
        return None
    for e in F.edges:
        a, b = e.vertices[0].p if len(e.vertices) else None, None; m = e.parameter_interval; x = e.Value(.5*(m[0]+m[1])); x = np.array([x.x, x.y]); n = who(x)
        if n is None:
            n = None
            for s in S:
                if s['disc']:
                    if abs(np.hypot(*(x-s['disc'][:2]))-s['disc'][2]) < 1e-8: n = s['body']
                elif min(segd(x[None], *sides(s['rim']))[0]) < 1e-9: n = s['body']
            n = 'w' if n is None or n < 0 else 'b%d' % n
        e.name = n
    M = ng.Mesh(OCCGeometry(F, dim=2).GenerateMesh(mp)); M.Curve(p); fix = '|'.join(['w']+['b%d' % k for k in range(nb)])
    V = ng.VectorH1(M, order=p, dirichlet=fix); Q = ng.L2(M, order=p-2); X = V*Q; (u, q), (v, r) = X.TnT(); E = 2*ng.InnerProduct(ng.Sym(ng.Grad(u)), ng.Sym(ng.Grad(v)))
    K = ng.BilinearForm(X, symmetric=False); K += (E-ng.div(u)*r-ng.div(v)*q)*ng.dx(bonus_intorder=2); K.Assemble(); D = ng.BilinearForm(X); D += E*ng.dx(bonus_intorder=2); D.Assemble()
    el = np.array([[z.nr for z in e.vertices] for e in M.Elements(ng.VOL)]); n = M.nv; nr, c = sp.csgraph.connected_components(sp.csr_matrix((np.ones(2*len(el)), (el[:, [0, 1]].ravel(), el[:, [1, 2]].ravel())), (n, n)), directed=False); op = {c[b.vertices[0].nr] for b in M.Elements(ng.BND) if b.mat[0] == 'e'}
    fr = ng.BitArray(X.FreeDofs()); room = c[el[:, 0]]
    for k in range(nr):
        if k not in op: fr.Clear(V.ndof+Q.GetDofNrs(ng.ElementId(ng.VOL, int(np.flatnonzero(room == k)[0])))[0])
    inv = K.mat.Inverse(fr, inverse='umfpack'); G = []; m = 3*nb+ne; nn = ng.specialcf.normal(2); fl = []
    for i in range(ne): l = ng.LinearForm(X); l += -(v*nn)*ng.ds('e%d' % i); l.Assemble(); fl.append(l)
    for j in range(m):
        g = ng.GridFunction(X); rhs = g.vec.CreateVector(); rhs[:] = 0
        if j < 3*nb:
            k = j//3; w = np.eye(3)[j % 3]; c0 = [z['ref'] for z in S if z['body'] == k][0]; g.components[0].Set(M.BoundaryCF({'b%d' % k: ng.CF((w[0]-w[2]*(ng.y-c0[1]), w[1]+w[2]*(ng.x-c0[0])))}, default=ng.CF((0, 0))), definedon=M.Boundaries(fix))
        else: rhs.data = fl[j-3*nb].vec
        for it in range(3): d = g.vec.CreateVector(); d.data = rhs-K.mat*g.vec; g.vec.data += inv*d
        G.append(g)
    R = np.zeros((m, m)); y = G[0].vec.CreateVector()
    for j in range(m):
        y.data = D.mat*G[j].vec; x = [ng.InnerProduct(y, g.vec) for g in G]; R[:3*nb, j] = x[:3*nb]
        for i in range(ne): R[3*nb+i, j] = ng.InnerProduct(fl[i].vec, G[j].vec)
        if j >= 3*nb: R[:3*nb, j] = 0
    for i in range(3*nb):
        for j in range(ne): R[i, 3*nb+j] = -R[3*nb+j, i]        # reciprocity
    U = np.zeros((m, 0, 2))
    if pts is not None and len(pts):
        z = M(np.asarray(pts)[:, 0], np.asarray(pts)[:, 1]); U = np.stack([g.components[0](z) for g in G])
    return dict(R=R, u=U, n=X.ndof, dv=max(float(ng.Integrate(ng.div(g.components[0])**2, M))**.5 for g in G))


def _o(s): z = np.arange(180)*2*np.pi/180; return np.array(s['disc'][:2])+s['disc'][2]*np.stack([np.cos(z), np.sin(z)], 1)
