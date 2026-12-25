"""Complex-safe copy of geom.py: decisions by real parts, values analytic. Spheres, lattice, regions, quadrature, weight, lift, exact drag. numpy only."""
import csv
import math
import os
import numpy as np

A, Bb = 3.0, 7.0
GUARD = 1e-15
re = np.real


def zeros_like_c(x):
    return np.zeros(np.shape(x), complex)


def gauss01(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1), 0.5 * w


G4, W4 = gauss01(4)
G8, W8 = gauss01(8)


class Rig:
    def __init__(self, off, d, ecc, h=1.0, L=3, m=3.0):
        self.off, self.d, self.ecc = np.array(off, float), np.array(d, float), ecc
        self.C1 = self.off.copy()
        self.C0 = self.off + ecc * self.d
        self.h, self.L, self.m = h, L, m
        self.org = np.array([-8.0, -8.0, -8.0])
        self.n0 = int(round(16 / h))
        self.o, self.n = [np.zeros(3, int)], [self.n0]
        mid = self.off + (ecc + 3 + (4 - ecc) / 2) * self.d
        for k in range(1, L + 1):
            hw, hp = m * h / 2**k, h / 2**(k - 1)
            lo = np.floor((mid - hw - self.org) / hp).astype(int)
            hi = np.ceil((mid + hw - self.org) / hp).astype(int)
            M = min(int((hi - lo).max()), self.n[k - 1])
            lo = np.clip(lo, self.o[k - 1], self.o[k - 1] + self.n[k - 1] - M)
            self.o.append(2 * lo)
            self.n.append(2 * M)

    def hk(self, k):
        return self.h / 2.0**k

    def in_region(self, k, I):
        """level-k cell I inside region k (k<=0: the lattice)."""
        if k <= 0:
            nk = self.n0 >> (-k)
            return all(0 <= I[d] < nk for d in range(3))
        o, n = self.o[k], self.n[k]
        return all(o[d] <= I[d] < o[d] + n for d in range(3))

    def refined(self, k, I):
        """level-k cell covered by region k+1."""
        return k < self.L and self.in_region(k + 1, (2 * I[0], 2 * I[1], 2 * I[2]))

    # ---- fields ----
    def fields(self, X):
        """w, grad w, q (body share), grad q at X (n,3)."""
        v0, v1 = X - self.C0, X - self.C1
        r0, r1 = np.sqrt((v0**2).sum(1)), np.sqrt((v1**2).sum(1))
        s0, s1 = np.where(re(r0) - A > GUARD, r0 - A, GUARD), np.where(Bb - re(r1) > GUARD, Bb - r1, GUARD)
        g0, g1 = v0 / r0[:, None], -v1 / np.where(re(r1) > 1e-300, r1, 1e-300)[:, None]     # grad s0, grad s1
        h = self.h
        den = s0 * s1 + h * (s0 + s1)
        w = s0 * s1 / den
        # dw = h (s1^2 ds0 + s0^2 ds1) / den^2
        gw = (h * s1**2 / den**2)[:, None] * g0 + (h * s0**2 / den**2)[:, None] * g1
        S = s0 + s1
        q = s1 / S
        gq = (s0 / S**2)[:, None] * g1 - (s1 / S**2)[:, None] * g0
        return w, gw, q, gq

    def V(self, X):
        """six motions: (n,3,6)."""
        out = np.zeros((len(X), 3, 6), complex)
        r = (X - self.C0) / A
        for t in range(3):
            out[:, t, t] = 1
        out[:, 1, 3], out[:, 2, 3] = -r[:, 2], r[:, 1]
        out[:, 2, 4], out[:, 0, 4] = -r[:, 0], r[:, 2]
        out[:, 0, 5], out[:, 1, 5] = -r[:, 1], r[:, 0]
        return out

    def gradV(self):
        """d_i V_c for each motion: (3,3,6) constant."""
        g = np.zeros((3, 3, 6))
        # V=Om x r /A
        g[2, 1, 3], g[1, 2, 3] = -1 / A, 1 / A
        g[0, 2, 4], g[2, 0, 4] = -1 / A, 1 / A
        g[1, 0, 5], g[0, 1, 5] = -1 / A, 1 / A
        return g

    # ---- volume rule ----
    def vol_quad(self, x0, h):
        c = x0 + 0.5 * h
        r0, r1 = np.linalg.norm(re(c - self.C0)), np.linalg.norm(re(c - self.C1))
        d0, d1 = r0 - A, Bb - r1
        hd = h * math.sqrt(3) / 2
        if d0 < -hd or d1 < -hd:
            return None
        if d0 > hd and d1 > hd:
            P = np.stack(np.meshgrid(G4, G4, G4, indexing='ij'), -1).reshape(-1, 3)
            W = (W4[:, None, None] * W4[None, :, None] * W4[None, None, :]).ravel()
            return x0 + h * P, W * h**3, False
        Cs = self.C0 if abs(d0) < abs(d1) else self.C1
        k = int(np.argmax(np.abs(re(c - Cs))))
        a, b = (k + 1) % 3, (k + 2) % 3
        k0, k1, a0, a1, b0, b1 = x0[k], x0[k] + h, x0[a], x0[a] + h, x0[b], x0[b] + h
        sph = ((self.C0, A), (self.C1, Bb))
        br = [b0, b1]
        for C, R in sph:
            ink, ina = k0 < re(C[k]) < k1, a0 < re(C[a]) < a1
            rem = [R * R - (kk - C[k])**2 - (aa - C[a])**2 for kk in (k0, k1) for aa in (a0, a1)]
            if ina:
                rem += [R * R - (kk - C[k])**2 for kk in (k0, k1)]
            if ink:
                rem += [R * R - (aa - C[a])**2 for aa in (a0, a1)]
            if ina and ink:
                rem.append(R * R)
            for q in rem:
                if re(q) > 0:
                    s = np.sqrt(q)
                    br += [v for v in (C[b] - s, C[b] + s) if b0 < re(v) < b1]
        br = merge(sorted(br, key=re), 1e-12)
        lb = np.diff(br)
        bb = (br[:-1, None] + lb[:, None] * G4).ravel()
        wb = (lb[:, None] * W4).ravel()
        # a break points, one row a value of b
        cols = [np.full(len(bb), a0), np.full(len(bb), a1)]
        with np.errstate(invalid='ignore'):
            for C, R in sph:
                rem = R * R - (bb - C[b])**2
                rr = [rem - (k0 - C[k])**2, rem - (k1 - C[k])**2]
                if k0 < re(C[k]) < k1:
                    rr.append(rem)
                for q in rr:
                    s = np.sqrt(np.where(re(q) > 0, q, np.nan))
                    for v in (C[a] - s, C[a] + s):
                        cols.append(np.where((re(v) > a0) & (re(v) < a1), v, a0))
        T = np.sort(np.stack(cols, 1), 1)
        la = np.diff(T, axis=1)
        i, j = np.nonzero(re(la) > 1e-12)
        aa = (T[i, j][:, None] + la[i, j][:, None] * G4).ravel()
        wa = (la[i, j][:, None] * W4 * wb[i][:, None]).ravel()
        bb = np.repeat(bb[i], len(G4))
        cols = [np.full(len(aa), k0), np.full(len(aa), k1)]
        for C, R in sph:
            q = R * R - (aa - C[a])**2 - (bb - C[b])**2
            s = np.sqrt(np.where(re(q) > 0, q, 0))
            for v in (C[k] - s, C[k] + s):
                cols.append(np.where((re(q) > 0) & (re(v) > k0) & (re(v) < k1), v, k0))
        T = np.sort(np.stack(cols, 1), 1)
        lk = np.diff(T, axis=1)
        mid = 0.5 * (T[:, 1:] + T[:, :-1])
        ab0 = ((aa - self.C0[a])**2 + (bb - self.C0[b])**2)[:, None]
        ab1 = ((aa - self.C1[a])**2 + (bb - self.C1[b])**2)[:, None]
        ok = (re(lk) > 1e-14) & (re(ab0 + (mid - self.C0[k])**2) > A * A) & (re(ab1 + (mid - self.C1[k])**2) < Bb * Bb)
        i, j = np.nonzero(ok)
        if len(i) == 0:
            return None
        P = np.empty((len(i) * len(G4), 3), complex)
        P[:, k] = (T[i, j][:, None] + lk[i, j][:, None] * G4).ravel()
        P[:, a], P[:, b] = np.repeat(aa[i], len(G4)), np.repeat(bb[i], len(G4))
        return P, (lk[i, j][:, None] * W4 * wa[i][:, None]).ravel(), True

    # ---- face rule ----
    def face_quad(self, x0, s, d):
        """square with low corner x0 (its d-coordinate is the plane), side s. -> (wet P, W), (body P, W)"""
        E = (np.zeros((0, 3)), np.zeros(0))
        pl = x0[d]
        u, v = (d + 1) % 3, (d + 2) % 3
        c = x0 + 0.5 * s
        c[d] = pl
        q1 = Bb * Bb - (pl - self.C1[d])**2
        if re(q1) <= 0:
            return E, E
        q0 = A * A - (pl - self.C0[d])**2
        e0, e1 = abs(np.linalg.norm(re(c - self.C0)) - A), abs(np.linalg.norm(re(c - self.C1)) - Bb)
        C = self.C0 if e0 < e1 else self.C1
        i, o = (u, v) if abs(re(c[u] - C[u])) >= abs(re(c[v] - C[v])) else (v, u)
        circ = [(self.C1, q1)] + ([(self.C0, q0)] if re(q0) > 0 else [])
        i0, i1, o0, o1 = x0[i], x0[i] + s, x0[o], x0[o] + s
        br = [o0, o1]
        for C, q in circ:
            rem = [q - (i0 - C[i])**2, q - (i1 - C[i])**2] + ([q] if i0 < re(C[i]) < i1 else [])
            for r in rem:
                if re(r) > 0:
                    t = np.sqrt(r)
                    br += [z for z in (C[o] - t, C[o] + t) if o0 < re(z) < o1]
        br = merge(sorted(br, key=re), 1e-12)
        lo = np.diff(br)
        y = (br[:-1, None] + lo[:, None] * (G8**2 * (3 - 2 * G8))).ravel()
        wy = (lo[:, None] * (W8 * 6 * G8 * (1 - G8))).ravel()
        cols = [np.full(len(y), i0), np.full(len(y), i1)]
        for C, q in circ:
            r = q - (y - C[o])**2
            t = np.sqrt(np.where(re(r) > 0, r, 0))
            for z in (C[i] - t, C[i] + t):
                cols.append(np.where((re(r) > 0) & (re(z) > i0) & (re(z) < i1), z, i0))
        T = np.sort(np.stack(cols, 1), 1)
        li = np.diff(T, axis=1)
        mid = 0.5 * (T[:, 1:] + T[:, :-1])
        inb = re((mid - self.C0[i])**2 + ((y - self.C0[o])**2)[:, None] - q0) < 0
        inc = re((mid - self.C1[i])**2 + ((y - self.C1[o])**2)[:, None] - q1) < 0
        out = []
        for mask in (inc & ~inb, inb):
            r, j = np.nonzero(mask & (re(li) > 1e-14))
            P = np.empty((8 * len(r), 3), complex)
            P[:, d] = pl
            P[:, i] = (T[r, j][:, None] + li[r, j][:, None] * G8).ravel()
            P[:, o] = np.repeat(y[r], 8)
            out.append((P, (li[r, j][:, None] * W8 * wy[r][:, None]).ravel()))
        return out[0], out[1]


def merge(v, tol):
    out = [v[0]]
    for x in v[1:]:
        if re(x - out[-1]) > tol:
            out.append(x)
    if re(v[-1]) > re(out[-1]):          # keep the end itself
        if len(out) > 1:
            out[-1] = v[-1]
        else:
            out.append(v[-1])
    return np.array(out)


def near_far(x0, h, C):
    """nearest and farthest distance from C of the box."""
    lo, hi = x0 - C, x0 + h - C
    near = np.maximum(np.maximum(lo, -hi), 0)
    far = np.maximum(np.abs(lo), np.abs(hi))
    return np.linalg.norm(near), np.linalg.norm(far)


def pose(p):
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, 'poses.csv')) as f:
        for r in csv.DictReader(f):
            if int(r['pose']) == p:
                return (np.array([float(r['off_' + c]) for c in 'xyz']), np.array([float(r['d_' + c]) for c in 'xyz']))
    raise KeyError(p)


def f_exact(e, a=3, b=7):
    import mpmath as mp
    mp.mp.dps = 40
    a, b, e = mp.mpf(a), mp.mpf(b), mp.mpf(repr(e))
    z2 = (b * b - a * a + e * e) / (2 * e)
    z1 = z2 - e
    c = mp.sqrt(z1 * z1 - a * a)
    al, be = mp.asinh(c / a), mp.asinh(c / b)
    S = mp.mpf(0)
    ex = mp.exp
    for n in range(1, 5000):
        P, Q = n - mp.mpf(1) / 2, n + mp.mpf(3) / 2
        k = -(c * c / 2) * n * (n + 1) / (2 * mp.mpf(2 * n + 1)) * mp.sqrt(2)
        g = k * (2 * ex(-P * al) / (2 * n - 1) - 2 * ex(-Q * al) / (2 * n + 3))
        gp = k * (-2 * P * ex(-P * al) / (2 * n - 1) + 2 * Q * ex(-Q * al) / (2 * n + 3))

        def row(x):
            f = [ex(P * (x - al)), ex(-P * (x - be)), ex(Q * (x - al)), ex(-Q * (x - be))]
            return f, [P * f[0], -P * f[1], Q * f[2], -Q * f[3]]
        ra, rad = row(al)
        rb, rbd = row(be)
        X = mp.lu_solve(mp.matrix([ra, rad, rb, rbd]), mp.matrix([g, gp, 0, 0]))
        t = 2 * (2 * n + 1) * (X[0] * ex(-P * al) + X[2] * ex(-Q * al))
        S += t
        if n > 5 and abs(t) < mp.mpf('1e-14') * abs(S):
            break
    return float(abs(2 * mp.sqrt(2) * mp.pi * S / c))
