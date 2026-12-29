"""A sheet's rest box -> room for any chain of arcs and straight pieces, bent about an axis at angle beta to the sheet's edge, then turned as a whole.
q = (q1, q2, q3); a = cb q1 + sb q2, b = -sb q1 + cb q2; plane point = line(a) + q3 normal; (la, lz) and b turned back by beta; x = c + Q (...).
A chain piece: (from a, to a, a at its middle, X, Z, angle there, curvature). beta != 0 only with one piece."""
import math, numpy as np, numba as nb
import form3m as F3   # form3.py with four loops that can skip the mirror image; nothing else
from form3m import mul, comp, one, HI, PAIR, GX, GW, opt


def chain(arcs, start):
    """arcs [(curvature, length)], first begins at a = start; the line passes 0 at a = 0 along x"""
    a = start; X = Z = th = 0.; o = []
    for k, l in arcs:
        def go(X, Z, th, l): return (X + math.cos(th) * l, Z + math.sin(th) * l, th) if abs(k) < 1e-12 else (X + (math.sin(th + k * l) - math.sin(th)) / k, Z - (math.cos(th + k * l) - math.cos(th)) / k, th + k * l)
        o.append([a, a + l, a + l / 2, *go(X, Z, th, l / 2), k]); X, Z, th = go(X, Z, th, l); a += l
    i = next(j for j, s in enumerate(o) if s[0] - 1e-12 <= 0 <= s[1] + 1e-12); s = o[i]; k, l = s[6], -s[2]; X0, Z0, t0 = (s[3] + math.cos(s[5]) * l, s[4] + math.sin(s[5]) * l, s[5]) if abs(k) < 1e-12 else (s[3] + (math.sin(s[5] + k * l) - math.sin(s[5])) / k, s[4] - (math.cos(s[5] + k * l) - math.cos(s[5])) / k, s[5] + k * l)
    C, S = math.cos(t0), math.sin(t0); return np.array([[p[0], p[1], p[2], C * (p[3] - X0) + S * (p[4] - Z0), -S * (p[3] - X0) + C * (p[4] - Z0), p[5] - t0, p[6]] for p in o])


@nb.njit(**opt)
def place1(q0, q1, q2, seg, cb, sb, c, Qm, y, F):
    """room place y, rows of the inverse slope F (9), -> stretch 1 - k q3"""
    a = cb * q0 + sb * q1; b = -sb * q0 + cb * q1; i = 0
    while i < len(seg) - 1 and a > seg[i, 1]: i += 1
    k = seg[i, 6]; u = a - seg[i, 2]; t = seg[i, 5] + k * u; S, C = math.sin(t), math.cos(t)
    if abs(k) < 1e-12: la = seg[i, 3] + C * u; lz = seg[i, 4] + S * u
    else: la = seg[i, 3] + (S - math.sin(seg[i, 5])) / k; lz = seg[i, 4] - (C - math.cos(seg[i, 5])) / k
    la -= q2 * S; lz += q2 * C; p0 = cb * la - sb * b; p1 = sb * la + cb * b; m = 1 - k * q2; g = 1 / m
    # slopes of a, b, q3 in the plane frame -> of q1, q2, q3 in the unturned frame
    ga = (g * C * cb, g * C * sb, g * S); gb = (-sb, cb, 0.); g3 = (-S * cb, -S * sb, C); r = ((cb * ga[0] - sb * gb[0], cb * ga[1] - sb * gb[1], cb * ga[2] - sb * gb[2]), (sb * ga[0] + cb * gb[0], sb * ga[1] + cb * gb[1], sb * ga[2] + cb * gb[2]), g3)
    for d in range(3):
        y[d] = c[d] + Qm[d, 0] * p0 + Qm[d, 1] * p1 + Qm[d, 2] * lz
        for j in range(3): F[3 * j + d] = r[j][0] * Qm[d, 0] + r[j][1] * Qm[d, 1] + r[j][2] * Qm[d, 2]
    return m
@nb.njit(**opt)
def places(q, seg, cb, sb, c, Qm):
    o = np.empty_like(q); F = np.empty((len(q), 9)); m = np.empty(len(q)); y = np.empty(3); f = np.empty(9)
    for i in range(len(q)): m[i] = place1(q[i, 0], q[i, 1], q[i, 2], seg, cb, sb, c, Qm, y, f); o[i] = y; F[i] = f
    return o, F, m


@nb.njit(parallel=True, **opt)
def averages(x, h, seg, cb, sb, c, Qm, pat, pw, eta):
    """form3.averages with the place and its slope taken from place1; nothing else differs"""
    n = len(x); W = np.zeros((n, 10)); N = np.zeros((n, 18, 10)); cnt = np.zeros(n, np.int64); ng = len(GX)
    for i in nb.prange(n):
        st = np.empty((4000, 5)); m = 0; f = np.zeros(18); K = np.zeros(10); q = np.zeros(3); y = np.empty(3); F = np.empty(9); px, py, pz = x[i]
        for k in range(len(pat)): st[m, 0] = pat[k, 0] * pat[k, 1] + (.5 * pat[k, 1]); st[m, 1:] = pat[k, 2:]; m += 1
        while m:
            m -= 1; z = st[m, 0]; sg = 1. if z > 0 else -1.; a = int(abs(z)); u0, u1, v0, v1 = st[m, 1], st[m, 2], st[m, 3], st[m, 4]; b = (a + 1) % 3; e = (a + 2) % 3; q[a] = sg * h[a]; q[b] = .5 * (u0 + u1); q[e] = .5 * (v0 + v1)
            place1(q[0], q[1], q[2], seg, cb, sb, c, Qm, y, F)
            hu, hv = .5 * (u1 - u0), .5 * (v1 - v0); D = math.sqrt((px - y[0])**2 + (py - y[1])**2 + (pz - y[2])**2); hm = max(hu, hv)
            if hm > eta * D and m < 3990 and hm > 1e-7:
                if hu > 2 * hv: w = q[b]; st[m] = np.array([z, u0, w, v0, v1]); st[m + 1] = np.array([z, w, u1, v0, v1]); m += 2
                elif hv > 2 * hu: w = q[e]; st[m] = np.array([z, u0, u1, v0, w]); st[m + 1] = np.array([z, u0, u1, w, v1]); m += 2
                else: w, s = q[b], q[e]; st[m] = np.array([z, u0, w, v0, s]); st[m + 1] = np.array([z, w, u1, v0, s]); st[m + 2] = np.array([z, u0, w, s, v1]); st[m + 3] = np.array([z, w, u1, s, v1]); m += 4
                continue
            cnt[i] += 1; ub, vb = q[b], q[e]
            for ia in range(ng):
                q[b] = ub + hu * GX[ia]
                for ib in range(ng):
                    q[e] = vb + hv * GX[ib]; w = GW[ia] * GW[ib] * hu * hv; w *= place1(q[0], q[1], q[2], seg, cb, sb, c, Qm, y, F) * math.sqrt(F[3 * a]**2 + F[3 * a + 1]**2 + F[3 * a + 2]**2)
                    d0, d1, d2 = px - y[0], py - y[1], pz - y[2]; r2 = d0 * d0 + d1 * d1 + d2 * d2; k0 = w * r2**(-.5 * pw); k1 = -pw * k0 / r2; k2 = -(pw + 2) * k1 / r2
                    K[0] = k0; K[1] = k1 * d0; K[2] = k1 * d1; K[3] = k1 * d2; K[4] = k1 + k2 * d0 * d0; K[5] = k1 + k2 * d1 * d1; K[6] = k1 + k2 * d2 * d2; K[7] = k2 * d0 * d1; K[8] = k2 * d0 * d2; K[9] = k2 * d1 * d2
                    f[0], f[1], f[2] = -d0, -d1, -d2
                    for j in range(3): f[3 + j] = q[j]; f[6 + j] = q[j] + F[3 * j] * d0 + F[3 * j + 1] * d1 + F[3 * j + 2] * d2
                    for j in range(9): f[9 + j] = F[j]
                    for l in range(10): W[i, l] += K[l]
                    for j in range(18):
                        fj = f[j]
                        for l in range(10): N[i, j, l] += fj * K[l]
    return W, N, cnt


class Shape:
    """geometry of one body dict: half, c, arcs [(curvature, length)] along the sheet, beta, Q"""
    def __init__(s, b):
        s.h = np.array(b['half']); s.c = np.array(b['c'], float); s.Q = np.array(b.get('Q', np.eye(3)), float); be = float(b.get('beta', 0.)); s.cb, s.sb = math.cos(be), math.sin(be); s.ha = s.h[0] * abs(s.cb) + s.h[1] * abs(s.sb); s.seg = chain(b['arcs'], -s.ha if len(b['arcs']) == 1 else -s.h[0]); assert be == 0 or len(s.seg) == 1
        if len(s.seg) == 1: s.seg[0, :2] = -s.ha, s.ha
    def place(s, q): q = np.asarray(q, float); o, F, m = places(q.reshape(-1, 3).copy(), s.seg, s.cb, s.sb, s.c, s.Q); return o.reshape(q.shape), m.reshape(q.shape[:-1])
    def back(s, x, ext=0.):
        """every rest place (n, pieces, 3) of points x, nan where a piece does not hold the point (ends reach ext further)"""
        p = (np.asarray(x) - s.c) @ s.Q; la = s.cb * p[:, 0] + s.sb * p[:, 1]; b = -s.sb * p[:, 0] + s.cb * p[:, 1]; o = np.full((len(p), len(s.seg), 3), np.nan)
        for i, (a0, a1, am, X, Z, t, k) in enumerate(s.seg):
            u = math.cos(t) * (la - X) + math.sin(t) * (p[:, 2] - Z); z = -math.sin(t) * (la - X) + math.cos(t) * (p[:, 2] - Z)
            if abs(k) < 1e-12: a, q3 = am + u, z
            else: R = 1 / k; sg = np.sign(k); a = am + R * np.arctan2(sg * u, sg * (R - z)); q3 = R - sg * np.hypot(u, R - z)
            ok = (a >= a0 - (ext if i == 0 else 1e-12)) & (a < a1 + (ext if i == len(s.seg) - 1 else 0)); o[ok, i] = np.stack([s.cb * a - s.sb * b, s.sb * a + s.cb * b, q3], -1)[ok]
        return o


class Form(F3.Form):
    """form3's form; only what depends on the shape's formula is replaced, and scenes without a mirror plane are solved whole"""
    def __init__(s, scene, **kw):
        s.sh = Shape(scene['bodies'][0]); s.mir = scene['mirror']; super().__init__(scene, **kw); br = [v for v in s.sh.seg[1:, 0]] if s.sh.sb == 0 else []; P = []
        for pat in s.pats:                         # panels also end where the curvature changes
            o = []
            for a, q, u0, u1, v0, v1 in pat:
                if a == 0: o.append([a, q, u0, u1, v0, v1]); continue
                l, r = (v0, v1) if a == 1 else (u0, u1); c = [l] + [v for v in br if l + 1e-9 < v < r - 1e-9] + [r]
                for i, j in zip(c[:-1], c[1:]): o.append([a, q, u0, u1, i, j] if a == 1 else [a, q, i, j, v0, v1])
            P.append(np.array(o, float))
        s.pats = P; s.Rad = Rad(0.); s.Rad.sh = s.sh
        if not s.mir: s.tw = np.arange(s.Ns); s.sg = np.ones(s.Ns)
    def inv(s, x):
        q = s.sh.back(x, 1e-6); k = np.nanargmin(np.abs(q[:, :, 2]) , 1) if len(s.sh.seg) > 1 else np.zeros(len(x), int); y = (np.asarray(x) - s.sh.c) @ s.sh.Q; n = len(x); J = []
        for d in range(3): j = np.zeros((10, n)); j[0] = y[:, d]; j[1:4] = s.sh.Q[:, d][:, None]; J.append(j)
        cb, sb = s.sh.cb, s.sh.sb; la = cb * J[0] + sb * J[1]; b = -sb * J[0] + cb * J[1]; A = np.zeros((10, n)); Z3 = np.zeros((10, n))
        for i, (a0, a1, am, X, Z, t, kp) in enumerate(s.sh.seg):
            m = k == i
            if not m.any(): continue
            e = one(m.sum()); u = math.cos(t) * (la[:, m] - X * e) + math.sin(t) * (J[2][:, m] - Z * e); z = -math.sin(t) * (la[:, m] - X * e) + math.cos(t) * (J[2][:, m] - Z * e)
            if abs(kp) < 1e-12: A[:, m] = u + am * e; Z3[:, m] = z; continue
            R = 1 / kp; sg = np.sign(kp); u, z = sg * u, sg * (R * e - z); r2 = mul(u, u) + mul(z, z); r = comp(r2, r2[0]**.5, .5 * r2[0]**-.5, -.25 * r2[0]**-1.5); p, w = u[0], z[0]; q_ = r2[0]; o = np.zeros((10, m.sum())); o[0] = np.arctan2(p, w); fa, fb = w / q_, -p / q_; faa, fab = -2 * p * w / q_**2, (p * p - w * w) / q_**2
            for d in range(3): o[1 + d] = fa * u[1 + d] + fb * z[1 + d]
            for c, d in PAIR: h = HI[c, d]; o[h] = faa * u[1 + c] * u[1 + d] + fab * (u[1 + c] * z[1 + d] + u[1 + d] * z[1 + c]) - faa * z[1 + c] * z[1 + d] + fa * u[h] + fb * z[h]
            A[:, m] = R * o + am * e; Z3[:, m] = R * e - sg * r
        return [cb * A - sb * b, sb * A + cb * b, Z3]


class Rad(float): pass
F3.averages = lambda x, h, r, c, Qm, pat, pw, eta: averages(x, h, r.sh.seg, r.sh.cb, r.sh.sb, r.sh.c, r.sh.Q, pat, pw, eta)
