"""Ball in a room (six planes) or in a tube along x closed by two planes; lattice boxes a level; quadrature, weight, lift. numpy only."""
import math
import numpy as np

GUARD = 1e-15


def gauss01(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1), 0.5 * w


G4, W4 = gauss01(4)
G8, W8 = gauss01(8)


class Rig:
    def __init__(self, g):
        """g: dict of rigs.scene"""
        self.C0, self.A = np.array(g['c'], float), float(g['a'])
        self.lo, self.hi = np.array(g['lo'], float), np.array(g['hi'], float)
        self.tube = g['tube']                                          # None or (cy, cz, radius)
        self.pl = [0] if self.tube else [0, 1, 2]                      # directions with plane walls
        self.surf = [(self.C0, self.A, np.ones(3))]
        if self.tube:
            self.surf.append((np.array([0, self.tube[0], self.tube[1]]), self.tube[2], np.array([0., 1, 1])))
        self.h, self.L, self.org = g['h'], g['L'], np.array(g['org'], float)
        self.o = [np.array(o, int) for o, _ in g['boxes']]
        self.n = [np.array(n, int) for _, n in g['boxes']]
        self.tie, self.chain = g['tie'], g['chain']

    def hk(self, k):
        return self.h / 2.0**k

    def in_region(self, k, I):
        return all(self.o[k][d] <= I[d] < self.o[k][d] + self.n[k][d] for d in range(3))

    def refined(self, k, I):
        return k < self.L and self.in_region(k + 1, (2 * I[0], 2 * I[1], 2 * I[2]))

    def radial(self, x0, h, i):
        """nearest and farthest distance of a box from the centre (axis) of surface i."""
        C, _, m = self.surf[i]
        lo, hi = (x0 - C) * m, (x0 + h - C) * m
        near = np.maximum(np.maximum(lo, -hi), 0) * m
        return np.linalg.norm(near), np.linalg.norm(np.maximum(abs(lo), abs(hi)))

    def dry(self, x0, h):
        if any(x0[d] >= self.hi[d] or x0[d] + h <= self.lo[d] for d in self.pl):
            return True
        return self.radial(x0, h, 0)[1] <= self.A or (self.tube is not None and self.radial(x0, h, 1)[0] >= self.tube[2])

    def meets_body(self, x0, h):
        return self.radial(x0, h, 0)[0] < self.A

    def meets_wall(self, x0, h):
        if any(x0[d] < self.lo[d] or x0[d] + h > self.hi[d] for d in self.pl):
            return True
        return self.tube is not None and self.radial(x0, h, 1)[1] > self.tube[2]

    # ---- fields ----
    def fields(self, X):
        """w, grad w, q (body share), grad q at X (n,3). s1 is the harmonic sum of the distances to the walls."""
        v0 = X - self.C0
        r0 = np.sqrt((v0**2).sum(1))
        s0, g0 = np.maximum(r0 - self.A, GUARD), v0 / r0[:, None]
        P, gP = np.zeros(len(X)), np.zeros((len(X), 3))
        for d in self.pl:
            for t, s in ((X[:, d] - self.lo[d], 1), (self.hi[d] - X[:, d], -1)):
                t = np.maximum(t, GUARD)
                P += 1 / t
                gP[:, d] -= s / t**2
        if self.tube:
            v = (X - self.surf[1][0]) * self.surf[1][2]
            r = np.sqrt((v**2).sum(1))
            t = np.maximum(self.tube[2] - r, GUARD)
            P += 1 / t
            gP += v / (np.maximum(r, 1e-300) * t**2)[:, None]
        s1, g1 = 1 / P, -gP / (P**2)[:, None]
        h = self.h
        den = s0 * s1 + h * (s0 + s1)
        w = s0 * s1 / den
        gw = (h * s1**2 / den**2)[:, None] * g0 + (h * s0**2 / den**2)[:, None] * g1
        S = s0 + s1
        return w, gw, s1 / S, (s0 / S**2)[:, None] * g1 - (s1 / S**2)[:, None] * g0

    def V(self, X):
        out = np.zeros((len(X), 3, 6))
        r = (X - self.C0) / self.A
        for t in range(3):
            out[:, t, t] = 1
        out[:, 1, 3], out[:, 2, 3] = -r[:, 2], r[:, 1]
        out[:, 2, 4], out[:, 0, 4] = -r[:, 0], r[:, 2]
        out[:, 0, 5], out[:, 1, 5] = -r[:, 1], r[:, 0]
        return out

    def gradV(self):
        g, A = np.zeros((3, 3, 6)), self.A
        g[2, 1, 3], g[1, 2, 3] = -1 / A, 1 / A
        g[0, 2, 4], g[2, 0, 4] = -1 / A, 1 / A
        g[1, 0, 5], g[0, 1, 5] = -1 / A, 1 / A
        return g

    # ---- volume rule ----
    def clip(self, x0, x1):
        x0, x1 = x0.copy(), x1.copy()
        for d in self.pl:
            x0[d], x1[d] = max(x0[d], self.lo[d]), min(x1[d], self.hi[d])
        return x0, x1

    @staticmethod
    def stops(lines, lo, hi, tol):
        """rows of break points in [lo, hi], sorted; those outside put at lo."""
        T = np.stack([np.where((v > lo) & (v < hi), v, lo) for v in lines] + [np.full_like(lines[0], lo), np.full_like(lines[0], hi)], 1)
        T = np.sort(T, 1)
        L = np.diff(T, axis=1)
        return T, L, L > tol

    def vol_quad(self, x0, h):
        p, q = self.clip(np.asarray(x0, float), x0 + h)
        e = q - p
        if (e <= 1e-13).any():
            return None
        c, hd = 0.5 * (p + q), 0.5 * np.linalg.norm(e)
        dist = [np.linalg.norm((c - C) * m) - R for C, R, m in self.surf]
        dist[1:] = [-x for x in dist[1:]]
        if min(dist) < -hd:
            return None
        if min(dist) > hd:
            P = np.stack(np.meshgrid(G4, G4, G4, indexing='ij'), -1).reshape(-1, 3)
            W = (W4[:, None, None] * W4[None, :, None] * W4[None, None, :]).ravel()
            return p + e * P, W * e.prod(), False
        C, R, m = self.surf[int(np.argmin(np.abs(dist)))]
        k = int(np.argmax(np.abs((c - C) * m)))
        a, b = (k + 1) % 3, (k + 2) % 3
        nan = np.array([np.nan])
        with np.errstate(invalid='ignore'):
            def ends(d, given):
                """the values of x_d on the surfaces, the other two at an end, at the centre, or given"""
                out = []
                for C, R, m in self.surf:
                    if not m[d]:
                        continue
                    rest = [np.zeros(1)]
                    for i in (k, a, b):
                        if i == d:
                            continue
                        if i in given:
                            rest = [r + m[i] * (given[i] - C[i])**2 for r in rest]
                        else:
                            v = [p[i], q[i]] + ([C[i]] if p[i] < C[i] < q[i] else [])
                            rest = [r + m[i] * (x - C[i])**2 for r in rest for x in v]
                    for r in rest:
                        z = R * R - r
                        s = np.sqrt(np.where(z > 0, z, np.nan))
                        out += [C[d] - s, C[d] + s]
                return out or [nan]
            T, Lb, ok = self.stops(ends(b, {}), p[b], q[b], 1e-13)
            lb, tb = Lb[ok], T[:, :-1][ok]
            B, wB = (tb[:, None] + lb[:, None] * G4).ravel(), (lb[:, None] * W4).ravel()
            E = [np.broadcast_to(x, B.shape) for x in ends(a, {b: B})]
            T, La, ok = self.stops(E, p[a], q[a], 1e-13)
            i, j = np.nonzero(ok)
            Aa = (T[i, j][:, None] + La[i, j][:, None] * G4).ravel()
            wA = (La[i, j][:, None] * W4 * wB[i][:, None]).ravel()
            B = np.repeat(B[i], 4)
            E = [np.broadcast_to(x, B.shape) for x in ends(k, {b: B, a: Aa})]
            T, Lk, ok = self.stops(E, p[k], q[k], 1e-14)
        mid = 0.5 * (T[:, 1:] + T[:, :-1])
        for n, (C, R, m) in enumerate(self.surf):
            r2 = (m[a] * (Aa - C[a])**2 + m[b] * (B - C[b])**2)[:, None] + m[k] * (mid - C[k])**2
            ok &= (r2 >= R * R) if n == 0 else (r2 <= R * R)
        i, j = np.nonzero(ok)
        if len(i) == 0:
            return None
        P = np.empty((4 * len(i), 3))
        P[:, k] = (T[i, j][:, None] + Lk[i, j][:, None] * G4).ravel()
        P[:, a], P[:, b] = np.repeat(Aa[i], 4), np.repeat(B[i], 4)
        return P, (Lk[i, j][:, None] * W4 * wA[i][:, None]).ravel(), True

    # ---- face rule ----
    def face_quad(self, x0, s, d):
        """square with low corner x0 (its d-coordinate is the plane), side s. -> (wet P, W), (body P, W)"""
        E = (np.zeros((0, 3)), np.zeros(0))
        pl, u, v = x0[d], (d + 1) % 3, (d + 2) % 3
        if d in self.pl and not self.lo[d] <= pl <= self.hi[d]:
            return E, E
        p, q = self.clip(np.asarray(x0, float), x0 + s)
        if q[u] - p[u] <= 1e-13 or q[v] - p[v] <= 1e-13:
            return E, E
        c = 0.5 * (p + q)
        c[d] = pl
        q2 = [R * R - m[d] * (pl - C[d])**2 for C, R, m in self.surf]
        if len(q2) > 1 and q2[1] <= 0:
            return E, E
        near = [abs(np.linalg.norm((c - C) * m) - R) for C, R, m in self.surf]
        C, _, m = self.surf[int(np.argmin(near))]
        i, o = (u, v) if m[u] * abs(c[u] - C[u]) >= m[v] * abs(c[v] - C[v]) else (v, u)
        with np.errstate(invalid='ignore'):
            br = [np.array([np.nan])]
            for (C, R, m), z in zip(self.surf, q2):
                if z > 0 and m[o]:
                    for x in [p[i], q[i]] + ([C[i]] if p[i] < C[i] < q[i] else []):
                        r = z - m[i] * (x - C[i])**2
                        if r > 0:
                            br += [np.array([C[o] - math.sqrt(r)]), np.array([C[o] + math.sqrt(r)])]
            T, L, ok = self.stops(br, p[o], q[o], 0.0)
            lo, to = L[ok], T[:, :-1][ok]
            y = (to[:, None] + lo[:, None] * (G8**2 * (3 - 2 * G8))).ravel()
            wy = (lo[:, None] * (W8 * 6 * G8 * (1 - G8))).ravel()
            br = [np.full(len(y), np.nan)]
            for (C, R, m), z in zip(self.surf, q2):
                if m[i]:
                    r = z - m[o] * (y - C[o])**2
                    t = np.sqrt(np.where(r > 0, r, np.nan))
                    br += [C[i] - t, C[i] + t]
            T, L, ok = self.stops(br, p[i], q[i], 0.0)
        mid = 0.5 * (T[:, 1:] + T[:, :-1])
        ins = []
        for (C, R, m), z in zip(self.surf, q2):
            ins.append(m[i] * (mid - C[i])**2 + (m[o] * (y - C[o])**2)[:, None] < z)
        inb, inc = ins[0], ins[1] if len(ins) > 1 else True
        out = []
        for mask in (inc & ~inb, inb):
            r, j = np.nonzero(mask & ok)
            P = np.empty((8 * len(r), 3))
            P[:, d] = pl
            P[:, i] = (T[r, j][:, None] + L[r, j][:, None] * G8).ravel()
            P[:, o] = np.repeat(y[r], 8)
            out.append((P, (L[r, j][:, None] * W8 * wy[r][:, None]).ravel()))
        return out[0], out[1]
