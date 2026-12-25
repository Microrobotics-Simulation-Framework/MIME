"""Exact 3-D reference for a closed surface of flat triangles cut by the unit lattice (rational arithmetic).

Wall numbers: each triangle is clipped to the cells exactly.  Dry face areas are taken another way than in w3:
from the cross-section ON each lattice plane (the segments where triangles cross it), clipped to the face's square.
Cells are half-open (a point on a plane belongs to the upper cell); a face is its plane approached from below.
"""
from fractions import Fraction as Fr
import math
import numpy as np


def clipF(p, axis, X, ge):
    d = [v[axis] - X for v in p]
    ins = [(x >= 0) if ge else (x < 0) for x in d]
    if all(ins):
        return p
    if not any(ins):
        return []
    out = []; n = len(p)
    for k in range(n):
        a, b = p[k], p[(k + 1) % n]
        if ins[k]:
            out.append(a)
        if ins[k] != ins[(k + 1) % n]:
            t = (X - a[axis]) / (b[axis] - a[axis])
            q = [a[m] + t * (b[m] - a[m]) for m in range(3)]; q[axis] = Fr(X)
            out.append(tuple(q))
    return out


def slabsF(p, axis):
    r = [v[axis] for v in p]
    lo, hi = math.floor(min(r)), math.floor(max(r))
    for i in range(lo, hi + 1):
        q = p
        if i > lo:
            q = clipF(q, axis, i, True)
        if i < hi and q:
            q = clipF(q, axis, i + 1, False)
        if len(q) >= 3:
            yield i, q


def cr(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def clampint(y0, y1, z0, z1, j, k):
    """Integral over z in [z0, z1] cut to [k, k+1] of clamp(y(z) - j, 0, 1), y linear from y0 to y1.  z0 < z1."""
    a, b = max(z0, Fr(k)), min(z1, Fr(k + 1))
    if b <= a:
        return Fr(0)
    sl = (y1 - y0) / (z1 - z0)
    y = lambda z: y0 + sl * (z - z0)
    br = [a, b]
    if sl != 0:
        for Y in (j, j + 1):
            zc = z0 + (Y - y0) / sl
            if a < zc < b:
                br.append(zc)
    br.sort(); tot = Fr(0)
    for u, v in zip(br[:-1], br[1:]):
        m = y((u + v) / 2)
        if m <= j:
            continue
        if m >= j + 1:
            tot += v - u
        else:
            tot += (v - u) * (m - j)
    return tot


class Ref3:
    def __init__(self, x, f, N=14):
        """x: (nv, 3) doubles (the lattice-frame vertices exactly as the code under test holds them), f: triangles."""
        self.N = N
        V = [tuple(Fr(float(c)) for c in p) for p in x]
        z = lambda *s: np.full(s, Fr(0), dtype=object)
        self.S = z(N, N, N, 3); self.Md = z(N, N, N, 3); self.wall = np.zeros((N, N, N), bool)
        self.dry = [z(N, N, N) for _ in range(3)]
        for (ia, ib, ic) in f:
            tri = [V[ia], V[ib], V[ic]]
            nrm = cr(sub(tri[1], tri[0]), sub(tri[2], tri[0]))
            for i, px in slabsF(tri, 0):
                for j, py in slabsF(px, 1):
                    for k, pz in slabsF(py, 2):
                        for q in range(1, len(pz) - 1):
                            a = cr(sub(pz[q], pz[0]), sub(pz[q + 1], pz[0]))
                            g = [(pz[0][m] + pz[q][m] + pz[q + 1][m]) / 3 for m in range(3)]
                            for m in range(3):
                                self.S[i, j, k, m] += a[m] / 2
                                self.Md[i, j, k, m] += g[m] * a[m] / 2
                            if a != (0, 0, 0):
                                self.wall[i, j, k] = True
            # cross-sections on the lattice planes
            for ax in range(3):
                o1, o2 = (ax + 1) % 3, (ax + 2) % 3           # the face's square is [j, j+1] x [k, k+1] in (o1, o2)
                sg = (nrm[o1] > 0) - (nrm[o1] < 0)
                if sg == 0:
                    continue
                r = [v[ax] for v in tri]
                for X in range(math.floor(min(r)) + 1, math.floor(max(r)) + 1):
                    pts = []
                    for e in range(3):
                        a, b = tri[e], tri[(e + 1) % 3]
                        if (a[ax] >= X) != (b[ax] >= X):
                            t = (X - a[ax]) / (b[ax] - a[ax])
                            pts.append((a[o1] + t * (b[o1] - a[o1]), a[o2] + t * (b[o2] - a[o2])))
                    if len(pts) != 2:
                        continue
                    (y0, z0), (y1, z1) = pts
                    if z0 > z1:
                        y0, z0, y1, z1 = y1, z1, y0, z0
                    if z0 == z1:
                        continue
                    for k in range(math.floor(z0), math.floor(z1) + 1):
                        if not 0 <= k < N:
                            continue
                        a_, b_ = max(z0, Fr(k)), min(z1, Fr(k + 1))
                        if b_ <= a_:
                            continue
                        ya, yb = y0 + (y1 - y0) * (a_ - z0) / (z1 - z0), y0 + (y1 - y0) * (b_ - z0) / (z1 - z0)
                        jtop = min(N - 1, math.floor(max(ya, yb)))
                        for j in range(0, jtop + 1):
                            v = sg * clampint(y0, y1, z0, z1, j, k)
                            idx = [0, 0, 0]; idx[ax] = X; idx[o1] = j; idx[o2] = k
                            if X < N:
                                self.dry[ax][tuple(idx)] += v
        self.V = []
        for ax in range(3):
            Vx = z(N, N, N)
            for i in range(N):
                for j in range(N):
                    for k in range(N):
                        idx = [i, j, k]; up = list(idx); up[ax] += 1
                        own = self.Md[i, j, k, ax] - idx[ax] * self.S[i, j, k, ax]
                        Vx[i, j, k] = own + (self.dry[ax][tuple(up)] if up[ax] < N else 0)
            self.V.append(Vx)


def diff(w, r):
    out = np.empty(r.shape)
    for idx in np.ndindex(r.shape):
        out[idx] = float(Fr(float(w[idx])) - r[idx])
    return out


def fl(r):
    out = np.empty(r.shape)
    for idx in np.ndindex(r.shape):
        out[idx] = float(r[idx])
    return out
