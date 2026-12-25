"""Slow flow between rigid bodies in a round room, tetrahedra fitted to the shapes: velocity of order p, continuous pressure of order p - 1, curved elements, sides graded into edges and narrow places. Resistance by energies; velocity at points."""
import numpy as np, scipy.sparse as sp, ngsolve as ng
from netgen.occ import Sphere, Cylinder, Pnt, Vec, gp_Trsf, gp_Ax1, Dir, OCCGeometry, Glue, WorkPlane, Axes, Axis, Face, Wire, Segment, HalfSpace, Edge
from ngsolve import dx, InnerProduct, Sym, Grad, div, CF, x as X_, y as Y_, z as Z_
def solid(s):
    P = lambda v: Pnt(*map(float, v))
    if s[0] == 'ball': return Sphere(P(s[1]), s[2])
    if s[0] == 'capsule': p, q = np.array(s[1], float), np.array(s[2], float); L = np.linalg.norm(q - p); return Cylinder(P(p), Dir(*map(float, (q - p) / L)), s[3], L) + Sphere(P(p), s[3]) + Sphere(P(q), s[3])
    c, R = np.array(s[1], float), np.asarray(s[3], float); V, hz = (np.array(s[4], float), s[2]) if s[0] == 'prism' else (np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)]) * np.array(s[2])[:2], s[2][2])
    z = [c + R @ np.array([*v, -hz]) for v in V]; w = Wire([Segment(P(z[k]), P(z[(k + 1) % len(z)])) for k in range(len(z))]); return Face(w).Extrude(Vec(*map(float, 2 * hz * R[:, 2])))
class Flow3:
    def __init__(f, B, cen, o, RC, p=3, h=1.2, he=.08, near=None, grade=.4, most=18000, round_=1.):
        """cen: points the spins are taken about; he: side at sharp edges; near: list of (point, side)"""
        from netgen.meshing import MeshingParameters
        def mesh(x):
            """every wanted side times x"""
            room = Sphere(Pnt(*map(float, o)), RC); room.faces.name = 'w'; g = room
            for k, s in enumerate(B): q = solid(s); q.faces.name = 'b%d' % k; z = round_ * s[-1] if s[0] in ('capsule', 'ball') else he; q.edges.maxh = x * z; q.faces.maxh = x * (min(1.3 * z, h * .5) if s[0] == 'capsule' else h * .5); g = g - q
            mp = MeshingParameters(maxh=x * h, grading=grade)
            for y, z in near or []: mp.RestrictH(x=float(y[0]), y=float(y[1]), z=float(y[2]), h=float(x * z))
            return OCCGeometry(g).GenerateMesh(mp=mp)
        f.scale = 1.; m = mesh(1.)
        for _ in range(6):                                  # to about `most` tetrahedra, no more
            e = m.Elements3D(); q = len(e) / most
            if .7 <= q <= 1.03 or f.scale > 3 and q < 1.3: break
            f.scale *= min(max(q**.45, .6), 2.) * (1.02 if q > 1 else 1.); m = mesh(f.scale)
        f.m = M = ng.Mesh(m); M.Curve(p); f.nb = len(B); f.p = p; nt = 6 * f.nb; f.B = B
        V = ng.VectorH1(M, order=p, dirichlet='|'.join(['w'] + ['b%d' % k for k in range(f.nb)])); Q = ng.H1(M, order=p - 1); (u, v), (q, r) = V.TnT(), Q.TnT(); io = dict(bonus_intorder=2)
        a = ng.BilinearForm(V); a += 2 * InnerProduct(Sym(Grad(u)), Sym(Grad(v))) * dx(**io); a.Assemble(); b = ng.BilinearForm(trialspace=V, testspace=Q); b += -div(u) * r * dx(**io); b.Assemble(); mm = ng.BilinearForm(Q); mm += q * r * dx; mm.Assemble()
        csr = lambda A: sp.csr_matrix(tuple(A.mat.CSR())[:3] if 0 else (np.array(A.mat.CSR()[0]), np.array(A.mat.CSR()[1]), np.array(A.mat.CSR()[2])), (A.mat.height, A.mat.width)); A, D, Mp = csr(a), csr(b), csr(mm)
        F = np.flatnonzero(np.array(V.FreeDofs())); n, nq = A.shape[0], D.shape[0]; U = np.zeros((n, nt)); f.G = []
        for j in range(nt):
            k, c = divmod(j, 6); e = np.eye(3)[c % 3]; x = np.array(cen[k]); s = ng.GridFunction(V); vel = CF(tuple(map(float, e))) if c < 3 else CF((float(e[1]) * (Z_ - x[2]) - float(e[2]) * (Y_ - x[1]), float(e[2]) * (X_ - x[0]) - float(e[0]) * (Z_ - x[2]), float(e[0]) * (Y_ - x[1]) - float(e[1]) * (X_ - x[0])))
            s.Set(M.BoundaryCF({'b%d' % k: vel}, default=CF((0., 0., 0.))), definedon=M.Boundaries('w|' + '|'.join('b%d' % q for q in range(f.nb)))); U[:, j] = s.vec.FV().NumPy(); f.G.append(s)
        from pypardiso import PyPardisoSolver
        e = 1e-9; sc = 1 / np.sqrt(A.diagonal()[F]); sq = 1 / np.sqrt(Mp.diagonal()); S, T = sp.diags(sc), sp.diags(sq); K = (S @ A[F][:, F] @ S).tocsr(); C = (T @ D[:, F] @ S).tocsr(); mpp = (T @ Mp @ T).tocsr(); f.n = len(F) + nq; f.ne = M.ne
        up = sp.triu(sp.bmat([[K, C.T], [C, -e * mpp]], format='csr'), format='csr'); up.sort_indices(); up.indices = up.indices.astype(np.int32); up.indptr = up.indptr.astype(np.int32); P = PyPardisoSolver(mtype=-2)
        for i, v_ in ((1, 1), (2, 2), (8, 0), (10, 13), (11, 1), (13, 1), (21, 1), (24, 0)): P.set_iparm(i, v_)
        P.factorize(up); nf = len(F); z = np.zeros((nf + nq, nt)); rhs = np.concatenate([-sc[:, None] * (A[F] @ U), -sq[:, None] * (D @ U)]); f.res = []
        for it in range(6):
            r_ = rhs - np.concatenate([K @ z[:nf] + C.T @ z[nf:], C @ z[:nf]]); f.res.append(float(abs(r_).max() / abs(rhs).max()))
            if f.res[-1] < 1e-11 or it > 2 and f.res[-1] > .5 * f.res[-2]: break
            z += P.solve(up, np.asfortranarray(r_))
        P.free_memory(everything=True); U[F] += sc[:, None] * z[:nf]; f.R = U.T @ (A @ U)
        for j in range(nt): f.G[j].vec.FV().NumPy()[:] = U[:, j]
        f.div = float(max(ng.Integrate(div(s)**2, M) for s in f.G)**.5); f.vol = float(ng.Integrate(CF(1), M))
    def at(f, x):
        """velocity (n, 3, motions); f.miss: points in no element (their value: 0)"""
        out = np.zeros((len(x), 3, len(f.G))); f.miss = 0
        for a in range(0, len(x), 100000):
            y = x[a:a + 100000]; mp = f.m(y[:, 0], y[:, 1], y[:, 2]); g = np.array(mp['nr']) >= 0; f.miss += int((~g).sum()); i = a + np.flatnonzero(g)
            for j, s in enumerate(f.G): out[i, :, j] = s(mp[g])
        return out
