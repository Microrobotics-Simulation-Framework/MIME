"""3-D: the boundary of one cut cell as ONE closed body, built from numbers owned by edges, faces and the cell.
Cell [0,h]^3 (its own corner is the origin), one sphere (centre c, radius R). sigma = +1: fluid outside the sphere
(a body); sigma = -1: fluid inside (a cavity).
  edge : the places where the wall crosses a lattice edge (one list an edge).
  face : the wall's trace between two such places: the polynomial of degree d through d + 1 trace points (ends = the edge's numbers).
  cell : the wall inside the cell: a fan of patches from one wall point to every trace arc, each the tensor polynomial
         of degree d through (d + 1)^2 wall points; the patch edge on a face IS the face's arc, the spokes are shared.
Every integral below is exact for this body (Gauss with enough points); volume and moments are DEFINED from the boundary."""
import numpy as np
from c2 import gauss01, lobatto01, interp_mats


def mono2(X):
    """1, x, y, z, and the six products: (n, 10)."""
    x, y, z = X[:, 0], X[:, 1], X[:, 2]
    return np.stack([np.ones(len(X)), x, y, z, x * x, y * y, z * z, x * y, y * z, z * x], 1)


class Cell:
    def __init__(self, c, R, sigma, h=1.0, d=8, shift=None):
        """shift = ('fan' | 'arc', index, vector): the planted error: one wall number moved in ONE of its two uses."""
        self.c, self.R, self.sg, self.h, self.d = np.asarray(c, float), float(R), sigma, h, d
        self.ng = 2 * d + 1
        self.sn = lobatto01(d)
        self.g, self.wg = gauss01(self.ng)
        self.I, self.D = interp_mats(self.sn, self.g)
        self.shift = shift
        self.edges()
        self.faces()
        self.fans()

    def wet(self, p):
        return self.sg * (((np.asarray(p) - self.c)**2).sum(-1) - self.R**2) > 0

    def edges(self):
        c, R, h = self.c, self.R, self.h
        self.E = {}
        for k in range(3):
            a, b = (k + 1) % 3, (k + 2) % 3
            for ia in (0, 1):
                for ib in (0, 1):
                    q = R**2 - (ia * h - c[a])**2 - (ib * h - c[b])**2
                    ts = [] if q <= 0 else [t for t in (c[k] - np.sqrt(q), c[k] + np.sqrt(q)) if 0 < t < h]
                    self.E[k, ia, ib] = ts

    def edge_pts(self, d, side, ua, va):
        """crossings on the four edges of a face, as (u, v, edge 0..3); edges: v=0, u=h, v=h, u=0."""
        out, h = [], self.h

        def key(k, fixed):                                         # fixed: {axis: side index}
            a, b = (k + 1) % 3, (k + 2) % 3
            return (k, fixed[a], fixed[b])
        for e, (ax, oth, s) in enumerate(((ua, va, 0), (va, ua, 1), (ua, va, 1), (va, ua, 0))):
            for t in self.E[key(ax, {d: side, oth: s})]:
                out.append((t, s * h, e) if ax == ua else (s * h, t, e))
        return out

    def faces(self):
        c, R, h, d_, sg = self.c, self.R, self.h, self.d, self.sg
        self.arcs, self.F = [], []                                  # arcs: (face index, nodes (d+1, 3) along the wet region's boundary)
        for d in range(3):
            for side in (0, 1):
                ua, va = ((d + 1) % 3, (d + 2) % 3) if side else ((d + 2) % 3, (d + 1) % 3)
                pl = side * h

                def X3(u, v, d=d, ua=ua, va=va, pl=pl):
                    P = np.empty((len(u), 3))
                    P[:, d], P[:, ua], P[:, va] = pl, u, v
                    return P
                cu, cv, r2 = c[ua], c[va], R**2 - (pl - c[d])**2
                pts = self.edge_pts(d, side, ua, va)
                fa = []
                if r2 > 0:
                    rho = np.sqrt(r2)
                    if pts:
                        th = np.array([np.arctan2(p[1] - cv, p[0] - cu) for p in pts])
                        o = np.argsort(th)
                        for i in range(len(o)):
                            p1, p2 = pts[o[i]], pts[o[(i + 1) % len(o)]]
                            t1, t2 = th[o[i]], th[o[(i + 1) % len(o)]]
                            if t2 <= t1:
                                t2 += 2 * np.pi
                            tm = 0.5 * (t1 + t2)
                            um, vm = cu + rho * np.cos(tm), cv + rho * np.sin(tm)
                            if not (0 < um < h and 0 < vm < h):
                                continue
                            t = t1 + (t2 - t1) * self.sn
                            u, v = cu + rho * np.cos(t), cv + rho * np.sin(t)
                            u[0], v[0], u[-1], v[-1] = p1[0], p1[1], p2[0], p2[1]
                            fa.append((u, v))
                    elif 0 < cu - rho and cu + rho < h and 0 < cv - rho and cv + rho < h:
                        for i in range(3):                           # a closed trace: three arcs
                            t = 2 * np.pi * (i + self.sn) / 3
                            u, v = cu + rho * np.cos(t), cv + rho * np.sin(t)
                            u[0], v[0] = cu + rho * np.cos(2 * np.pi * i / 3), cv + rho * np.sin(2 * np.pi * i / 3)
                            u[-1], v[-1] = cu + rho * np.cos(2 * np.pi * ((i + 1) % 3) / 3), cv + rho * np.sin(2 * np.pi * ((i + 1) % 3) / 3)
                            fa.append((u, v))
                if sg > 0:                                          # fluid outside the disc: its boundary runs the other way
                    fa = [(u[::-1].copy(), v[::-1].copy()) for u, v in fa]
                # wet stretches of the edge u = h
                br = sorted([0.0] + [p[1] for p in pts if p[2] == 1] + [h])
                seg = [(a, b) for a, b in zip(br[:-1], br[1:]) if b > a and self.wet(X3(np.array([h]), np.array([0.5 * (a + b)])))[0]]
                fi = len(self.F)
                self.F.append(dict(d=d, side=side, ua=ua, va=va, pl=pl, X3=X3, arcs=fa, seg=seg))
                for u, v in fa:
                    self.arcs.append((fi, X3(u, v)))

    def face_int(self, f, fun, arc_shift=None):
        """integral over the wet part of face f of fun (rows of values), by Green's theorem from its edges and arcs."""
        g, wg, h = self.g, self.wg, self.h
        gq, wq = gauss01(4)

        def G(u, v):                                               # antiderivative in u from 0, exact for degree <= 7
            out = 0
            for t, w in zip(gq, wq):
                out = out + w * fun(f['X3'](u * t, v))
            return out * u[:, None]
        tot = 0
        for a, b in f['seg']:
            v = a + (b - a) * g
            tot = tot + ((b - a) * wg) @ G(np.full(len(v), h), v)
        for i, (u, v) in enumerate(f['arcs']):
            if arc_shift is not None and arc_shift[0] == i:
                u, v = u.copy(), v.copy()
                j = 1 + arc_shift[1] % (self.d - 1)
                u[j] += arc_shift[2][0]
                v[j] += arc_shift[2][1]
            tot = tot + (wg * (self.D @ v)) @ G(self.I @ u, self.I @ v)
        return tot

    def fans(self):
        c, R, h, d, sn = self.c, self.R, self.h, self.d, self.sn
        self.fan = []
        if not self.arcs:
            return
        # arcs that share an end form one loop; every loop has its own centre: the wall point under the mean of its trace points
        par = list(range(len(self.arcs)))

        def find(i):
            while par[i] != i:
                par[i] = par[par[i]]
                i = par[i]
            return i
        ends = {}
        for n, (_, A) in enumerate(self.arcs):
            for e in (tuple(A[0]), tuple(A[-1])):
                if e in ends:
                    par[find(n)] = find(ends[e])
                ends[e] = n
        grp = [find(n) for n in range(len(self.arcs))]
        apex = {}
        for g_ in set(grp):
            m = np.mean([A.mean(0) for n, (_, A) in enumerate(self.arcs) if grp[n] == g_], 0)
            apex[g_] = c + R * (m - c) / np.linalg.norm(m - c)
        self.nloop = len(apex)
        for n, (fi, A) in enumerate(self.arcs):
            ap = apex[grp[n]]
            X = ap[None, None, :] + sn[:, None, None] * (A[None, :, :] - ap[None, None, :])
            r = np.linalg.norm(X - c, axis=2, keepdims=True)
            X = c + R * (X - c) / r
            X[-1] = A                                               # the rim is the face's arc, number for number
            X[0] = ap
            if self.shift is not None and self.shift[0] == 'fan' and self.shift[1] % len(self.arcs) == n:
                i, j = 1 + self.shift[2] % (d - 1), 1 + (self.shift[2] // 64) % (d - 1)
                X[i, j] += self.shift[3]
            self.fan.append(X)

    def boundary(self, origin, L):
        """sums over the whole boundary of g n (10 functions x 3 components) in the coordinates (x - origin) / L,
        the boundary's area, and the wall's share."""
        fun = lambda X: mono2((X - origin) / L)
        S, area = np.zeros((10, 3)), 0.0
        ash = self.shift if self.shift is not None and self.shift[0] == 'arc' else None
        na = 0
        for fi, f in enumerate(self.F):
            sh = None
            if ash is not None and na <= ash[1] % max(len(self.arcs), 1) < na + len(f['arcs']):
                sh = (ash[1] % len(self.arcs) - na, ash[2], ash[3])
            na += len(f['arcs'])
            v = self.face_int(f, fun, sh)
            if np.ndim(v) == 0:
                continue
            S[:, f['d']] += (2 * f['side'] - 1) * v
            area += v[0]
        wall = 0.0
        w2 = (self.wg[:, None] * self.wg[None, :]).ravel()
        for X in self.fan:
            Fv = np.einsum('ai,ijk,bj->abk', self.I, X, self.I).reshape(-1, 3)
            Fr = np.einsum('ai,ijk,bj->abk', self.D, X, self.I).reshape(-1, 3)
            Ft = np.einsum('ai,ijk,bj->abk', self.I, X, self.D).reshape(-1, 3)
            N = np.cross(Ft, Fr) * w2[:, None]
            S += fun(Fv).T @ N
            wall += np.linalg.norm(N, axis=1).sum()
        return S, area + wall, wall

    def box(self):
        """the piece's own box: wet vertices, crossings, arc and fan points."""
        h = self.h
        P = [np.array([[i * h, j * h, k * h]]) for i in (0, 1) for j in (0, 1) for k in (0, 1) if self.wet([i * h, j * h, k * h])]
        P += [A for _, A in self.arcs] + [X.reshape(-1, 3) for X in self.fan]
        if not P:
            return None
        P = np.concatenate(P)
        return P.min(0), P.max(0)

    def numbers(self):
        """closure sums over the boundary's area: degree 0 (area vector), degree 1 (x_i n_j against the volume),
        degree 2 (x_i x_k n_j against the first moments); volume and centroid as the boundary defines them."""
        bx = self.box()
        if bx is None:
            return None
        lo, hi = bx
        L = np.linalg.norm(hi - lo)
        S, area, wall = self.boundary(lo, L)
        M = S[1:4]                                                  # M[i, j] = sum xi_i n_j
        V = np.trace(M) / 3
        c0 = np.abs(S[0]).max() / area
        c1 = np.abs(M - V * np.eye(3)).max() / area
        mom = np.array([S[4, 0], S[5, 1], S[6, 2]]) / 2            # integral of xi_i, from xi_i^2 n_i / 2
        T = np.zeros((6, 3))
        for i in range(3):
            T[i, i] = 2 * mom[i]
        for q, (i, k) in enumerate(((0, 1), (1, 2), (2, 0))):
            T[3 + q, i] += mom[k]
            T[3 + q, k] += mom[i]
        c2 = np.abs(S[4:] - T).max() / area
        return dict(L=float(L), area=float(area), wall=float(wall), V=float(V * L), mom=(mom * L**2).tolist(), lo=lo.tolist(),
                    cl=[float(c0), float(c1), float(c2)], narc=len(self.arcs), apex_in=self.nloop if self.arcs else None)
