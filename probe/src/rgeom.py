"""Any number of rigid bodies (unions of convex parts) in one convex cavity: lattice, regions, cuts, weight, lift.
All places where a surface meets the lattice come from one function, Part.line; volume, wall and face rules are built on it."""
import math
import os
import numpy as np
from rparts import Ellipsoid, Capsule, Box, Body, seam_curves, rotation

GUARD = 1e-15
DEEP, FDEEP = int(os.environ.get('DEEP', 5)), int(os.environ.get('FDEEP', 7))      # halvings allowed


def gauss01(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1), 0.5 * w


G4, W4 = gauss01(4)
RULE = {n: gauss01(n) for n in (3, 4, 6, 8, 10, 12, 16, 20, 24, 32)}


def smooth(n):
    """Gauss rule with ends flattened (t^2 (3 - 2t)): exact order kept at a square-root end."""
    g, w = RULE[n]
    return g**2 * (3 - 2 * g), w * 6 * g * (1 - g)


SMOOTH = {n: smooth(n) for n in RULE}


def merge(v, tol):
    out = [v[0]]
    for x in v[1:]:
        if x - out[-1] > tol:
            out.append(x)
    if v[-1] > out[-1]:
        if len(out) > 1:
            out[-1] = v[-1]
        else:
            out.append(v[-1])
    return np.array(out)


def near_far(x0, h, C):
    lo, hi = x0 - C, x0 + h - C
    near = np.maximum(np.maximum(lo, -hi), 0)
    far = np.maximum(np.abs(lo), np.abs(hi))
    return np.linalg.norm(near), np.linalg.norm(far)


CH = 0.5 * (1 - np.cos(np.linspace(0, math.pi, 9)))
CH[0], CH[-1] = 1e-7, 1 - 1e-7


def pair_hits(p, q, k, xy, T):
    """places u in the segments of T (rows, m) where the ends of p and q along axis k coincide.
    xy(u, row) -> the two other coordinates (k+1, k+2). returns rows, u, x_k, type."""
    A, B = T[:, :-1], T[:, 1:]
    r, j = np.nonzero(B - A > 1e-12)
    if len(r) == 0:
        return [np.zeros(0)] * 4
    U = A[r, j][:, None] + (B - A)[r, j][:, None] * CH
    R = np.repeat(r[:, None], len(CH), 1)

    def f(u, rr):
        x, y = xy(u, rr)
        l1, h1 = p.line(k, x, y)
        l2, h2 = q.line(k, x, y)
        return np.stack([l1 - l2, h1 - h2, h1 - l2, l1 - h2]), l1, h1
    with np.errstate(invalid='ignore'):
        F = f(U.ravel(), R.ravel())[0].reshape(4, *U.shape)
        ty, i, s = np.nonzero(F[:, :, :-1] * F[:, :, 1:] < 0)
        if len(ty) == 0:
            return [np.zeros(0)] * 4
        lo, hi, rr = U[i, s], U[i, s + 1], R[i, 0]
        f0 = F[ty, i, s]
        n = np.arange(len(ty))
        for _ in range(52):
            mid = 0.5 * (lo + hi)
            g = f(mid, rr)[0][ty, n]
            same = g * f0 > 0
            lo, hi = np.where(same, mid, lo), np.where(same, hi, mid)
        mid = 0.5 * (lo + hi)
        _, l1, h1 = f(mid, rr)
    return rr, mid, np.where((ty == 1) | (ty == 2), h1, l1), ty


def curve_hits(p, q):
    """points where the seams of p pass through the surface of q."""
    out, t = [], np.linspace(0, 1, 97)
    for c in seam_curves(p):
        s = q.dist(c(t))[0]
        for i in np.nonzero(s[:-1] * s[1:] < 0)[0]:
            lo, hi = t[i], t[i + 1]
            for _ in range(52):
                m = 0.5 * (lo + hi)
                if q.dist(c(np.array([m])))[0][0] * s[i] > 0:
                    lo = m
                else:
                    hi = m
            out.append(c(np.array([lo]))[0])
    return out


class Rig:
    """bodies: list of Body. cavity: a ball (Ellipsoid) or a Capsule. mid: centre of the nested regions."""

    def __init__(self, bodies, cavity, mid, h=1.0, L=3, m=3.0, half=8.0, order=None, tol=1e-11, orders=(4, 6, 10)):
        self.bodies, self.cavity, self.h, self.L, self.m = bodies, cavity, h, L, m
        assert isinstance(cavity, Capsule) or cavity.ball
        self.parts = [p for b in bodies for p in b.parts]
        self.owner = np.array([i for i, b in enumerate(bodies) for _ in b.parts])
        self.surf = self.parts + [cavity]
        self.nb, self.nt = len(bodies), 6 * len(bodies)
        self.order, self.tol, self.orders = order, tol, orders                     # order: fixed Gauss points (the first rig's rule), else raised until closed
        self.org = np.array([-half] * 3)
        self.n0 = int(round(2 * half / h))
        self.o, self.n = [np.zeros(3, int)], [self.n0]
        mid = np.asarray(mid, float)
        for k in range(1, L + 1):
            hw, hp = m * h / 2**k, h / 2**(k - 1)
            lo = np.floor((mid - hw - self.org) / hp).astype(int)
            hi = np.ceil((mid + hw - self.org) / hp).astype(int)
            M = min(int((hi - lo).max()), self.n[k - 1])
            lo = np.clip(lo, self.o[k - 1], self.o[k - 1] + self.n[k - 1] - M)
            self.o.append(2 * lo)
            self.n.append(2 * M)
        self.pairs = [(i, j) for i in range(len(self.parts)) for j in range(i) if self.owner[i] == self.owner[j]]
        self.pairs = [(i, j) for i, j in self.pairs if (self.parts[i].lo < self.parts[j].hi).all() and (self.parts[j].lo < self.parts[i].hi).all()]
        self.seam_hits = {(i, j): np.array(curve_hits(self.parts[i], self.parts[j]) + curve_hits(self.parts[j], self.parts[i])).reshape(-1, 3) for i, j in self.pairs}
        self.faces = {}
        self.stat = dict(cut=0, turned=0, raised=0, split=0, open=0, face_raised=0, face_split=0, face_open=0)

    def hk(self, k):
        return self.h / 2.0**k

    def in_region(self, k, I):
        if k <= 0:
            nk = self.n0 >> (-k)
            return all(0 <= I[d] < nk for d in range(3))
        o, n = self.o[k], self.n[k]
        return all(o[d] <= I[d] < o[d] + n for d in range(3))

    def refined(self, k, I):
        return k < self.L and self.in_region(k + 1, (2 * I[0], 2 * I[1], 2 * I[2]))

    # ---- fields ----
    def fields(self, X):
        """w, grad w, share of each body q (n,nb), grad q (n,3,nb), 1 - q (n,nb)."""
        n = len(X)
        Ph, gP = np.zeros((n, self.nb + 1)), np.zeros((n, 3, self.nb + 1))
        for i, p in enumerate(self.surf):
            s, g = p.dist(X)
            j = self.nb
            if i < len(self.parts):
                j = self.owner[i]
            else:
                s, g = -s, -g
            s = np.maximum(s, GUARD)
            Ph[:, j] += 1 / s
            gP[:, :, j] -= g / (s**2)[:, None]
        tot = Ph.sum(1)
        w = 1 / (1 + self.h * tot)
        gw = -(self.h * w**2)[:, None] * gP.sum(2)
        q, gq, cq = np.empty((n, self.nb)), np.empty((n, 3, self.nb)), np.empty((n, self.nb))
        for j in range(self.nb):
            oth = [i for i in range(self.nb + 1) if i != j]
            Po, go = Ph[:, oth].sum(1), gP[:, :, oth].sum(2)
            q[:, j], cq[:, j] = Ph[:, j] / tot, Po / tot
            gq[:, :, j] = gP[:, :, j] * (Po / tot**2)[:, None] - go * (Ph[:, j] / tot**2)[:, None]
        return w, gw, q, gq, cq

    def V(self, X, j):
        """six motions of body j: (n,3,6)."""
        out = np.zeros((len(X), 3, 6))
        r = (X - self.bodies[j].centre) / self.bodies[j].length
        for t in range(3):
            out[:, t, t] = 1
        out[:, 1, 3], out[:, 2, 3] = -r[:, 2], r[:, 1]
        out[:, 2, 4], out[:, 0, 4] = -r[:, 0], r[:, 2]
        out[:, 0, 5], out[:, 1, 5] = -r[:, 1], r[:, 0]
        return out

    def gradV(self, j):
        """d_i V_c for each motion of body j: (3,3,6) constant."""
        g, A = np.zeros((3, 3, 6)), self.bodies[j].length
        g[2, 1, 3], g[1, 2, 3] = -1 / A, 1 / A
        g[0, 2, 4], g[2, 0, 4] = -1 / A, 1 / A
        g[1, 0, 5], g[0, 1, 5] = -1 / A, 1 / A
        return g

    # ---- cuts ----
    def near(self, lo, hi):
        """indices of the surfaces that can meet the box: by bounding boxes for the parts, by distance for the cavity. None if it is dry."""
        out = [i for i, p in enumerate(self.parts) if (p.lo < hi).all() and (p.hi > lo).all()]
        c, r = 0.5 * (lo + hi), 0.5 * np.linalg.norm(hi - lo)
        s = self.cavity.dist(c[None])[0][0]
        if s > r:
            return None
        if s > -r:
            out.append(len(self.parts))
        return out

    def spans(self, k, xa, xb, idx):
        """ends along axis k of every surface of idx, (n, len(idx)) each."""
        L = [self.surf[i].line(k, xa, xb) for i in idx]
        return np.stack([l[0] for l in L], 1), np.stack([l[1] for l in L], 1)

    def split(self, k0, k1, k, xa, xb, idx):
        """cuts of the lines [k0,k1]: sorted places T (n,m), surface id of each place, wet and body-owner of each segment."""
        n, ns = len(xa), len(idx)
        T = np.empty((n, 2 + 2 * ns))
        T[:, 0], T[:, 1] = k0, k1
        if ns:
            lo, hi = self.spans(k, xa, xb, idx)
            for q, v in ((0, lo), (1, hi)):
                v = np.where((v > k0) & (v < k1), v, k0)
                T[:, 2 + q * ns:2 + (q + 1) * ns] = v
        ids = np.where((T > k0) & (T < k1), np.array([-1, -1] + list(idx) + list(idx)), -1)
        o = np.argsort(T, 1, kind='stable')
        T, ids = np.take_along_axis(T, o, 1), np.take_along_axis(ids, o, 1)
        mid = 0.5 * (T[:, 1:] + T[:, :-1])
        wet, own = np.ones(mid.shape, bool), np.full(mid.shape, -1)
        for j, i in enumerate(idx):
            with np.errstate(invalid='ignore'):
                ins = (mid > lo[:, j:j + 1]) & (mid < hi[:, j:j + 1])
            if i == len(self.parts):
                wet &= ins
            else:
                wet &= ~ins
                own[ins] = self.owner[i]
        return T, ids, wet, own

    def events_b(self, x0, h, k, a, b, idx):
        """places along the outer axis b where the cut changes kind, and whether the section has an extreme there."""
        lo, hi = x0, x0 + h
        ev, ex = [], []

        def pts(P, ax, sm):
            P = P.reshape(-1, 3)
            with np.errstate(invalid='ignore'):
                ok = (P[:, b] > lo[b]) & (P[:, b] < hi[b])
                for d in ax:
                    ok &= (P[:, d] >= lo[d]) & (P[:, d] <= hi[d])
            ev.extend(P[ok, b].tolist()), ex.extend([sm] * int(ok.sum()))
        fk, fa = np.array([lo[k], hi[k]]), np.array([lo[a], hi[a]])
        for i in idx:
            p = self.surf[i]
            l, u = p.line(b, np.repeat(fk, 2), np.tile(fa, 2)) if (b + 1) % 3 == k else p.line(b, np.tile(fa, 2), np.repeat(fk, 2))
            for v in np.concatenate([l, u]):
                if lo[b] < v < hi[b]:
                    ev.append(float(v)), ex.append(False)
            for P in p.plane_ext(b, k, fk):
                pts(P, (a,), True)
            for P in p.plane_ext(b, a, fa):
                pts(P, (k,), True)
            pts(p.space_ext(b), (a, k), True)
            for v in fk:
                pts(p.sil(k, v), (a,), False)
            pts(p.plane_seam(k, fk), (a,), False)
            pts(p.plane_seam(a, fa), (k,), False)
            pts(p.space_seam(k), (a, k), False)
        for i, j in self.pairs:
            if i not in idx or j not in idx:
                continue
            p, q = self.parts[i], self.parts[j]
            pts(self.seam_hits[i, j], (a, k), False)
            T = np.array(sorted([lo[b], hi[b]] + ev))[None]
            for v in fk:
                r, u, x, _ = pair_hits(p, q, a, lambda s, r: (s, np.full(len(s), v)), T)
                ok = (x >= lo[a]) & (x <= hi[a])
                ev.extend(u[ok].tolist()), ex.extend([False] * int(ok.sum()))
            for v in fa:
                r, u, x, _ = pair_hits(p, q, k, lambda s, r: (np.full(len(s), v), s), T)
                ok = (x >= lo[k]) & (x <= hi[k])
                ev.extend(u[ok].tolist()), ex.extend([False] * int(ok.sum()))
            # turning places of the curve where the two parts meet: the list of crossings changes along b
            br = merge(sorted([lo[b], hi[b]] + ev), 1e-12)

            def sig(bv):
                T, _ = self.events_a(x0, h, k, a, b, bv, idx, pairs=False)
                r, u, x, ty = pair_hits(p, q, k, lambda s, rr: (s, bv[rr]), T)
                ok = (x >= lo[k]) & (x <= hi[k])
                return [tuple(sorted(ty[ok & (r == n)].tolist())) for n in range(len(bv))]
            sm = (br[:-1, None] + np.diff(br)[:, None] * CH).ravel()
            S = sig(sm)
            for n in range(len(sm) - 1):
                if S[n] != S[n + 1] and sm[n + 1] - sm[n] > 1e-6 * h:
                    u, v, s0 = sm[n], sm[n + 1], S[n]
                    for _ in range(34):
                        m = 0.5 * (u + v)
                        if sig(np.array([m]))[0] == s0:
                            u = m
                        else:
                            v = m
                    ev.append(0.5 * (u + v)), ex.append(True)
        o = np.argsort(ev, kind='stable') if ev else []
        return [ev[i] for i in o], [ex[i] for i in o]

    def events_a(self, x0, h, k, a, b, bb, idx, pairs=True):
        """for each outer place: sorted places along a (rows padded with the low end) and extreme flags."""
        lo, hi, n = x0, x0 + h, len(bb)
        cols, fl = [np.full(n, lo[a]), np.full(n, hi[a])], [np.zeros(n, bool)] * 2

        def add(v, ok, f):
            with np.errstate(invalid='ignore'):
                ok = ok & (v > lo[a]) & (v < hi[a])
            if ok.any():
                cols.append(np.where(ok, v, lo[a])), fl.append(ok & f)
        for i in idx:
            p = self.surf[i]
            for v in (lo[k], hi[k]):
                for z in p.line(a, bb, np.full(n, v)):
                    add(z, np.ones(n, bool), False)
            with np.errstate(invalid='ignore'):
                for P in p.plane_ext(a, b, bb):
                    add(P[:, a], (P[:, k] >= lo[k]) & (P[:, k] <= hi[k]), True)
                for P in p.plane_seam(b, bb):
                    add(P[:, a], (P[:, k] >= lo[k]) & (P[:, k] <= hi[k]), False)
        T, F = np.stack(cols, 1), np.stack(fl, 1)
        o = np.argsort(T, 1, kind='stable')
        T, F = np.take_along_axis(T, o, 1), np.take_along_axis(F, o, 1)
        if pairs:
            new = []
            for i, j in self.pairs:
                if i in idx and j in idx:
                    r, u, x, _ = pair_hits(self.parts[i], self.parts[j], k, lambda s, rr: (s, bb[rr]), T)
                    ok = (x >= lo[k]) & (x <= hi[k])
                    new += list(zip(r[ok].astype(int), u[ok]))
            if new:
                cnt = np.zeros(n, int)
                for r, _ in new:
                    cnt[r] += 1
                E = np.full((n, cnt.max()), lo[a])
                cnt[:] = 0
                for r, u in new:
                    E[r, cnt[r]] = u
                    cnt[r] += 1
                T, F = np.concatenate([T, E], 1), np.concatenate([F, np.zeros(E.shape, bool)], 1)
                o = np.argsort(T, 1, kind='stable')
                T, F = np.take_along_axis(T, o, 1), np.take_along_axis(F, o, 1)
        return T, F

    def cut_box(self, x0, h, k, n, idx, flat=True):
        """one set of cuts of a box: volume points and weights, wall points with area vectors (out of the fluid) and surface id."""
        a, b = (k + 1) % 3, (k + 2) % 3
        g, wg = RULE[n]
        gs, ws = SMOOTH[n] if flat else RULE[n]
        ev, ex = self.events_b(x0, h, k, a, b, idx)
        bl, bh = x0[b], x0[b] + h
        br = merge([bl] + ev + [bh], 1e-12)
        xs = [v for v, e in zip(ev, ex) if e]
        sm = np.array([any(abs(v - z) < 2e-12 for z in xs) for v in br])
        lb = np.diff(br)
        f = (sm[1:] | sm[:-1])[:, None]
        bb = (br[:-1, None] + lb[:, None] * np.where(f, gs, g)).ravel()
        wb = (lb[:, None] * np.where(f, ws, wg)).ravel()
        T, F = self.events_a(x0, h, k, a, b, bb, idx)
        la = np.diff(T, axis=1)
        i, j = np.nonzero(la > 1e-12)
        f = (F[i, j] | F[i, j + 1])[:, None]
        aa = (T[i, j][:, None] + la[i, j][:, None] * np.where(f, gs, g)).ravel()
        wa = (la[i, j][:, None] * np.where(f, ws, wg) * wb[i][:, None]).ravel()
        bb = np.repeat(bb[i], n)
        T, ids, wet, own = self.split(x0[k], x0[k] + h, k, aa, bb, idx)
        lk = np.diff(T, axis=1)
        i, j = np.nonzero(wet & (lk > 1e-14))
        P = np.empty((len(i) * n, 3))
        P[:, k] = (T[i, j][:, None] + lk[i, j][:, None] * g).ravel()
        P[:, a], P[:, b] = np.repeat(aa[i], n), np.repeat(bb[i], n)
        W = (lk[i, j][:, None] * wg * wa[i][:, None]).ravel()
        # wall ends of the wet segments
        X, N, S = [], [], []
        for e, sg in ((j, -1), (j + 1, 1)):
            s = ids[i, e]
            q = s >= 0
            Y = np.empty((int(q.sum()), 3))
            Y[:, k], Y[:, a], Y[:, b] = T[i[q], e[q]], aa[i[q]], bb[i[q]]
            Nn = np.zeros_like(Y)
            for t in np.unique(s[q]):
                z = s[q] == t
                Nn[z] = self.surf[t].normal(Y[z])
            with np.errstate(divide='ignore', invalid='ignore'):
                Nn = Nn / Nn[:, k:k + 1] * (sg * wa[i[q]])[:, None]
            Nn = np.where(np.isfinite(Nn), Nn, 0)
            X.append(Y), N.append(Nn), S.append(s[q])
        ka = {(k, s): float(wa[i][(ids[i, j + s] < 0)].sum()) for s in (0, 1)}      # wet area of the faces k = const, from the same cuts
        return P, W, np.concatenate(X), np.concatenate(N), np.concatenate(S), ka

    def closing(self, x0, h, cut, side=None):
        """what is left of the six exact sums of a piece: area vector (3) / h^2 and, axis by axis, volume minus the flux of x_d (3) / h^3."""
        P, W, X, N, S, ka = cut
        c = x0 + 0.5 * h
        ar, mo = N.sum(0), ((X - c) * N).sum(0)
        for d in range(3):
            for s in (0, 1):
                y = x0.copy()
                y[d] += s * h
                A = sum(q[0][1].sum() for q in ([self.face_quad(y, h, d)] if side is None else side[d, s]))
                ar[d] += (2 * s - 1) * A
                mo[d] += 0.5 * h * A
        return ar / h**2, (mo - W.sum()) / h**3

    def axis(self, x0, h, idx):
        """the three axes, first the one the nearest surface faces most."""
        c = (x0 + 0.5 * h)[None]
        s = [abs(self.surf[i].dist(c)[0][0]) for i in idx]
        n = self.surf[idx[int(np.argmin(s))]].normal(c)[0]
        return [int(k) for k in np.argsort(-np.abs(n), kind='stable')]

    def cut_cell(self, x0, h, depth=0):
        """the rule of one box: raised, turned, then halved until its six sums close to tol."""
        idx = self.near(x0, x0 + h)
        if idx is None:
            return None
        if not idx:
            g, wg = RULE[self.order or self.orders[0]]
            P = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3)
            W = (wg[:, None, None] * wg[None, :, None] * wg[None, None, :]).ravel()
            z = np.zeros((0, 3))
            return x0 + h * P, W * h**3, z, z, np.zeros(0, int), None
        ks = self.axis(x0, h, idx)
        self.stat['cut'] += depth == 0
        if self.order:
            return self.cut_box(x0, h, ks[0], self.order, idx, flat=False)
        best = None
        for n in self.orders[1:]:
            for k in ks:
                cut = self.cut_box(x0, h, k, n, idx)
                r = max(np.abs(v).max() for v in self.closing(x0, h, cut))
                if best is None or r < best[0]:
                    best = (r, cut)
                if r < self.tol:
                    self.stat['turned'] += k != ks[0] and depth == 0
                    self.stat['raised'] += n > self.orders[1] and depth == 0
                    return cut
        if depth == DEEP:
            self.stat['open'] += 1
            return best[1]
        self.stat['split'] += depth == 0
        out = []
        for i in range(8):
            q = self.cut_cell(x0 + 0.5 * h * np.array([i >> 2, i >> 1 & 1, i & 1]), 0.5 * h, depth + 1)
            if q is not None and len(q[1]):
                out.append(q)
        if not out:
            return best[1]
        return tuple(np.concatenate([q[i] for q in out]) for i in range(5)) + (None,)

    def vol_quad(self, x0, h):
        q = self.cut_cell(x0, h)
        if q is None or len(q[1]) == 0:
            return None
        return q

    # ---- faces ----
    def face_rule(self, x0, s, d, n, idx, turn=False, flat=False):
        pl, u, v = x0[d], (d + 1) % 3, (d + 2) % 3
        c = x0 + 0.5 * s
        c[d] = pl
        E = (np.zeros((0, 3)), np.zeros(0))
        q = [abs(self.surf[i].dist(c[None])[0][0]) for i in idx]
        nr = np.abs(self.surf[idx[int(np.argmin(q))]].normal(c[None])[0])
        i, o = (u, v) if nr[u] >= nr[v] else (v, u)
        if turn:
            i, o = o, i
        lo, hi = x0, x0 + s
        ev, ex = [], []

        def add(P, sm=False):
            P = P.reshape(-1, 3)
            with np.errstate(invalid='ignore'):
                ok = (P[:, o] > lo[o]) & (P[:, o] < hi[o]) & (P[:, i] >= lo[i]) & (P[:, i] <= hi[i])
            ev.extend(P[ok, o].tolist())
            if sm:
                ex.extend(P[ok, o].tolist())
        fi, one = np.array([lo[i], hi[i]]), np.array([pl])
        for t in idx:
            p = self.surf[t]
            l, h = p.line(o, fi, np.repeat(one, 2)) if (o + 1) % 3 == i else p.line(o, np.repeat(one, 2), fi)
            ev += [float(z) for z in np.concatenate([l, h]) if lo[o] < z < hi[o]]
            for P in p.plane_ext(o, d, one):
                add(P, True)
            add(p.plane_seam(d, one))
        lin = (lambda s_, r=None: (s_, np.full(len(s_), pl))) if (i + 1) % 3 == o else (lambda s_, r=None: (np.full(len(s_), pl), s_))
        for t, r in self.pairs:
            if t in idx and r in idx:
                _, z, x, _ = pair_hits(self.parts[t], self.parts[r], i, lin, np.array(sorted([lo[o], hi[o]] + ev))[None])
                ev += z[(x >= lo[i]) & (x <= hi[i])].tolist()
        br = merge(sorted([lo[o], hi[o]] + ev), 1e-12)
        L = np.diff(br)
        g, wg = RULE[n]
        gs, ws = SMOOTH[n]
        sm = np.array([flat or any(abs(v - z) < 2e-12 for z in ex) for v in br])
        f = (sm[1:] | sm[:-1])[:, None]                         # flattened ends where the section has an extreme (flat: everywhere)
        y, wy = (br[:-1, None] + L[:, None] * np.where(f, gs, g)).ravel(), (L[:, None] * np.where(f, ws, wg)).ravel()
        T, _, wet, own = self.split(lo[i], hi[i], i, *lin(y), idx)
        li = np.diff(T, axis=1)
        out = []
        for m in [wet] + [own == j for j in range(self.nb)]:
            r, j = np.nonzero(m & (li > 1e-14))
            if len(r) == 0:
                out.append(E)
                continue
            P = np.empty((n * len(r), 3))
            P[:, d] = pl
            P[:, i] = (T[r, j][:, None] + li[r, j][:, None] * g).ravel()
            P[:, o] = np.repeat(y[r], n)
            out.append((P, (li[r, j][:, None] * wg * wy[r][:, None]).ravel()))
        return out

    def face_quad(self, x0, s, d, depth=0):
        """wet part of a square (low corner x0, side s, normal axis d), then the part inside each body: [(P, W)] of length 1 + nb.
        One rule a square, whoever asks: raised until two orders agree, then halved."""
        key = (d, s) + tuple(np.round((x0 - self.org) / self.h * 2**(self.L + 14)).astype(np.int64).tolist())
        if key in self.faces:
            return self.faces[key]
        E = (np.zeros((0, 3)), np.zeros(0))
        hi = x0 + s
        hi[d] = x0[d]
        idx = self.near(x0, hi)
        if idx is None:
            out = [E] * (1 + self.nb)
        elif not idx or self.order:
            out = self.face_rule(x0, s, d, 8, list(range(len(self.surf))) if self.order else [len(self.parts)], flat=True)
        else:
            mom = lambda q: np.array([np.concatenate([[W.sum()], ((P - x0) / s * W[:, None]).sum(0), (((P - x0) / s)**2 * W[:, None]).sum(0)]) for P, W in q]) / s**2
            old, out = None, None
            for t in (0, 1):
                rules = [self.face_rule(x0, s, d, n, idx, bool(t)) for n in (8, 12, 16)]
                M = [mom(q) for q in rules]
                for j in (0, 1):
                    if np.abs(M[j] - M[j + 1]).max() < 0.1 * self.tol:
                        out = rules[j]
                        self.stat['face_raised'] += (j or t) and depth == 0
                        break
                if out:
                    break
            if out is None and depth < FDEEP:
                self.stat['face_split'] += depth == 0
                sub = []
                for i in range(4):
                    y = x0.copy()
                    y[(d + 1) % 3] += 0.5 * s * (i >> 1)
                    y[(d + 2) % 3] += 0.5 * s * (i & 1)
                    sub.append(self.face_quad(y, 0.5 * s, d, depth + 1))
                out = [tuple(np.concatenate([q[j][c] for q in sub]) for c in (0, 1)) for j in range(1 + self.nb)]
            elif out is None:
                self.stat['face_open'] += 1
                out = rules[-1]
        self.faces[key] = out
        return out


# ---- placing bodies ----
def push_to_gap(body, cavity, d, gap):
    """move the body along the unit vector d until its least distance from the ball cavity is gap. returns body, middle of the gap."""
    C, R = cavity.c, cavity.r[0]
    lo, hi = 0.0, 4 * R
    for _ in range(200):
        t = 0.5 * (lo + hi)
        if R - body.moved(t * np.asarray(d)).farthest(C)[0] > gap:
            lo = t
        else:
            hi = t
        if hi - lo < 1e-15 * R:
            break
    out = body.moved(lo * np.asarray(d))
    f, x = out.farthest(C)
    return out, x + 0.5 * gap * (x - C) / f
