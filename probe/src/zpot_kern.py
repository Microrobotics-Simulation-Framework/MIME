"""Numba kernels: Taylor products, potentials of walls, shapes of the gap, cuts of lattice boxes, points."""
import numpy as np
from numba import njit

EX = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3)]
PR = np.array([(EX.index((EX[i][0] + EX[j][0], EX[i][1] + EX[j][1])), i, j) for i in range(10) for j in range(10) if sum(EX[i]) + sum(EX[j]) <= 3], np.int64)
PR3 = PR[np.argsort(PR[:, 0], kind='stable')]; N3 = len(PR3); N2 = int((PR3[:, 0] < 6).sum())


@njit(cache=True, fastmath=True)
def mul(a, b, c, m):
    """c = a b, Taylor coefficients (rows) at many points (columns); m = 10 or 6 rows"""
    n = a.shape[1]; c[:m] = 0.
    for q in range(N3 if m == 10 else N2):
        k = PR3[q, 0]; i = PR3[q, 1]; j = PR3[q, 2]
        for p in range(n): c[k, p] += a[i, p] * b[j, p]


@njit(cache=True, fastmath=True)
def rec(a, m):
    """1 / a"""
    n = a.shape[1]; e = np.empty((m, n)); q = np.empty((m, n)); r = np.empty((m, n))
    for p in range(n):
        f = 1 / a[0, p]; e[0, p] = 0.
        for k in range(1, m): e[k, p] = a[k, p] * f
    for k in range(m):
        for p in range(n): r[k, p] = -e[k, p]
    for p in range(n): r[0, p] += 1
    mul(e, e, q, m)
    for k in range(m):
        for p in range(n): r[k, p] += q[k, p]
    if m == 10:
        t = np.empty((m, n)); mul(q, e, t, m)
        for k in range(m):
            for p in range(n): r[k, p] -= t[k, p]
    for k in range(m):
        for p in range(n): r[k, p] /= a[0, p]
    return r


def _dx(a): return np.stack((a[1], 2 * a[3], a[4], 3 * a[6], 2 * a[7], a[8]))
def _dy(a): return np.stack((a[2], a[4], 2 * a[5], a[7], 2 * a[8], 3 * a[9]))
dx = njit(cache=True)(_dx); dy = njit(cache=True)(_dy)


@njit(cache=True, error_model='numpy')
def faces(P, F, n0, nq, T, nn):
    """(1 / pi) integral over each side of (hat function) / distance^2: (nn, 10, npts). F (sides, 4) = start, direction; its nodes n0 .. n0 + nq at places T along it"""
    n = len(P); O = np.zeros((nn, 10, n)); ip = 1 / np.pi; mq = nq.max() + 1; a1 = np.empty(mq); b1 = np.empty(mq); a2 = np.empty(mq); b2 = np.empty(mq); a3 = np.empty(mq); b3 = np.empty(mq); lg = np.empty(mq); xi = np.empty(mq); c = np.empty(10); e = np.empty(10); Lo = np.empty((mq, 10))
    for s in range(len(F)):
        ax, ay, tx, ty = F[s]; q = nq[s]; o = n0[s]
        for i in range(n):
            rx = P[i, 0] - ax; ry = P[i, 1] - ay; x = rx * tx + ry * ty; y = -rx * ty + ry * tx; sg = 1.
            if y < 0: y = -y; sg = -1.
            if y < 1e-10: y = 1e-10
            for k in range(q + 1):
                u = x - T[o + k]; r = 1 / (u * u + y * y); a = u * r; b = -y * r; xi[k] = u; lg[k] = -.5 * np.log(r); a1[k] = a; b1[k] = b; a2[k] = a * a - b * b; b2[k] = 2 * a * b; a3[k] = a2[k] * a - b2[k] * b; b3[k] = a2[k] * b + b2[k] * a
            for k in range(q + 1):
                for j in range(10): Lo[k, j] = 0.
            iy = 1 / y
            for k in range(q):
                L = T[o + k + 1] - T[o + k]; x0 = xi[k]; u = xi[k + 1]
                g1r = a1[k + 1] - a1[k]; g1i = b1[k + 1] - b1[k]; g2r = -.5 * (a2[k + 1] - a2[k]); g2i = -.5 * (b2[k + 1] - b2[k]); g3r = (a3[k + 1] - a3[k]) / 3; g3i = (b3[k + 1] - b3[k]) / 3; m = min(abs(x0), abs(u))
                if x0 * u > 0 and y < .25 * m:          # beyond the ends: series in y^2
                    iu = 1 / u; ix = 1 / x0; U = iu; X = ix; Y = 1.; sgn = 1.; w = (y / m) ** 2; t = 1.
                    for j in range(10): c[j] = 0.
                    y2 = y * y
                    for z in range(16):
                        v = 2 * z + 1; h = 2 * z; f0 = (U - X) / v; f1 = -(U * iu - X * ix); f2 = (v + 1) * (U * iu * iu - X * ix * ix) / 2; f3 = -(v + 1) * (v + 2) * (U * iu * iu * iu - X * ix * ix * ix) / 6
                        Y1 = h * Y * iy; Y2 = Y1 * (h - 1) * iy / 2; Y3 = Y2 * (h - 2) * iy / 3
                        c[0] += sgn * f0 * Y; c[1] += sgn * f1 * Y; c[2] += sgn * f0 * Y1; c[3] += sgn * f2 * Y; c[4] += sgn * f1 * Y1; c[5] += sgn * f0 * Y2; c[6] += sgn * f3 * Y; c[7] += sgn * f2 * Y1; c[8] += sgn * f1 * Y2; c[9] += sgn * f0 * Y3
                        U *= iu * iu; X *= ix * ix; Y *= y2; sgn = -sgn; t *= w
                        if t < 1e-19 and z >= 2: break
                else:
                    th = np.arctan2(y * L, x0 * u + y * y); i1 = iy; i2 = -iy * iy; i3 = -i2 * iy; i4 = -i3 * iy; t1 = g1i; t2 = g1r; t3 = g2i; t4 = 2 * g2r; t5 = -g2i
                    c[0] = th * i1; c[1] = t1 * i1; c[2] = t2 * i1 + th * i2; c[3] = t3 * i1; c[4] = t4 * i1 + t1 * i2; c[5] = t5 * i1 + t2 * i2 + th * i3
                    c[6] = g3i * i1; c[7] = 3 * g3r * i1 + t3 * i2; c[8] = -3 * g3i * i1 + t4 * i2 + t1 * i3; c[9] = -g3r * i1 + t5 * i2 + t2 * i3 + th * i4
                e[0] = x0 * c[0] + lg[k + 1] - lg[k]; e[1] = x0 * c[1] + c[0] + g1r; e[2] = x0 * c[2] - g1i; e[3] = x0 * c[3] + c[1] + g2r; e[4] = x0 * c[4] + c[2] - 2 * g2i; e[5] = x0 * c[5] - g2r
                e[6] = x0 * c[6] + c[3] + g3r; e[7] = x0 * c[7] + c[4] - 3 * g3i; e[8] = x0 * c[8] + c[5] - 3 * g3r; e[9] = x0 * c[9] + g3i
                iL = 1 / L
                for j in range(10): v = e[j] * iL; Lo[k + 1, j] += v; Lo[k, j] += c[j] - v
            a = tx; b = ty; p = -ty * sg; w = tx * sg; aa = a * a; bb = b * b; pp = p * p; ww = w * w
            for k in range(q + 1):
                l = Lo[k]; g = O[o + k]
                g[0, i] = ip * l[0]; g[1, i] = ip * (l[1] * a + l[2] * p); g[2, i] = ip * (l[1] * b + l[2] * w)
                g[3, i] = ip * (l[3] * aa + l[4] * a * p + l[5] * pp); g[4, i] = ip * (2 * l[3] * a * b + l[4] * (a * w + b * p) + 2 * l[5] * p * w); g[5, i] = ip * (l[3] * bb + l[4] * b * w + l[5] * ww)
                g[6, i] = ip * (l[6] * aa * a + l[7] * aa * p + l[8] * a * pp + l[9] * pp * p)
                g[7, i] = ip * (3 * l[6] * aa * b + l[7] * (aa * w + 2 * a * b * p) + l[8] * (b * pp + 2 * a * p * w) + 3 * l[9] * pp * w)
                g[8, i] = ip * (3 * l[6] * a * bb + l[7] * (bb * p + 2 * a * b * w) + l[8] * (a * ww + 2 * b * p * w) + 3 * l[9] * p * ww)
                g[9, i] = ip * (l[6] * bb * b + l[7] * bb * w + l[8] * b * ww + l[9] * ww * w)
    return O


@njit(cache=True)
def disc(P, c):
    """(1 / pi) integral over the circle of 1 / distance^2 = 2 R / (r^2 - R^2)"""
    n = len(P); a = np.zeros((10, n)); R = c[2]
    for i in range(n):
        x = P[i, 0] - c[0]; y = P[i, 1] - c[1]; r = np.hypot(x, y); a[0, i] = max((r - R), 1e-10) * (r + R) / (2 * R); a[1, i] = x / R; a[2, i] = y / R; a[3, i] = .5 / R; a[5, i] = .5 / R
    return rec(a, 10)


@njit(cache=True)
def shapes(Pc, M, bod, cen, sel):
    """Pc (ncurve, 10, n) potentials of the curves, M (10, n) half double sum. Returns shares H (ncurve, 6, n) and the wanted shapes (len(sel), 6, n)."""
    nc = len(Pc); n = M.shape[1]; Ph = np.zeros((10, n))
    for k in range(nc): Ph += Pc[k]
    W = rec(Ph, 10); K = np.empty((10, n)); mul(M, W, K, 10); H = np.empty((nc, 6, n)); s = np.empty((6, n)); t = np.empty((6, n)); w = np.empty((6, n)); tot = np.zeros((6, n)); W6 = W[:6].copy(); K6 = K[:6].copy()
    for k in range(nc):
        mul(Pc[k], W, s, 6); mul(s, s, t, 6); w[:] = -2 * s; w[0] += 3; mul(t, w, s, 6); H[k] = s; tot += s
    q = rec(tot, 6)
    for k in range(nc): mul(H[k], q, s, 6); H[k] = s
    Wx = dx(W); Wy = dy(W); o = np.empty((len(sel), 6, n)); pw = np.empty((7, 6, n)); mul(W6, W6, pw[0], 6); mp = 0; ma = 0
    for i in range(len(sel)): mp = max(mp, sel[i] // 9); ma = max(ma, sel[i] % 9)
    for k in range(mp): mul(pw[k], K6, pw[k + 1], 6)
    A = np.zeros((9, 6, n)); A[0, 0] = 1; A[1] = Wx; A[2] = Wy                       # factors: 1, slopes of W, T, their products
    kx = dx(K); ky = dy(K); g2 = np.empty((6, n)); mul(kx, kx, g2, 6); mul(ky, ky, s, 6); g2 += s; mul(K6, K6, s, 6); mul(s, s, t, 6); t += g2 + 1e-30; q = rec(t, 6); mul(g2, q, A[3], 6)
    if ma > 3: mul(Wx, Wx, A[4], 6); mul(Wx, Wy, A[5], 6); mul(Wy, Wy, A[6], 6); mul(A[3], Wx, A[7], 6); mul(A[3], Wy, A[8], 6)
    for i in range(len(sel)): mul(pw[sel[i] // 9], A[sel[i] % 9], o[i], 6)
    return H, o, W6[0].copy(), K6[0].copy()


# ---------- cutting ----------
@njit(cache=True)
def _d(x, y, s):
    ex = s[2] - s[0]; ey = s[3] - s[1]; L = ex * ex + ey * ey; t = min(1., max(0., ((x - s[0]) * ex + (y - s[1]) * ey) / L)); fx = s[0] + t * ex; fy = s[1] + t * ey; return np.hypot(x - fx, y - fy), fx, fy


@njit(cache=True)
def _foot(x, y, k, seg, circ):
    """distance and foot on feature k (sides first, then discs)"""
    if k < len(seg): return _d(x, y, seg[k])
    c = circ[k - len(seg)]; r = max(np.hypot(x - c[0], y - c[1]), 1e-300); return abs(r - c[2]), c[0] + (x - c[0]) / r * c[2], c[1] + (y - c[1]) / r * c[2]


@njit(cache=True)
def inside(x, y, seg, circ):
    c = False
    for s in seg:
        if (s[0] > x) != (s[2] > x):
            if s[1] + (x - s[0]) * (s[3] - s[1]) / (s[2] - s[0]) > y: c = not c
    for q in circ:
        if abs(x - q[0]) < q[2]:
            d = np.sqrt((q[2] - x + q[0]) * (q[2] + x - q[0]))
            if q[1] + d > y: c = not c
            if q[1] - d > y: c = not c
    return c


@njit(cache=True)
def _faces(k, j, seg, circ):
    """do features k and j look at each other? (fluid on the left of sides)"""
    ns = len(seg)
    if k < ns and j < ns:                                    # R6MT3: sides that run nearly the same way belong to one bent face, not to a film (points only)
        p = seg[k]; q = seg[j]; ax = p[2] - p[0]; ay = p[3] - p[1]; bx = q[2] - q[0]; by = q[3] - q[1]
        if ax * bx + ay * by > .5 * np.hypot(ax, ay) * np.hypot(bx, by): return False
    for a, b in ((k, j), (j, k)):
        if a < ns:
            s = seg[a]; ex = s[2] - s[0]; ey = s[3] - s[1]
            if b < ns: h = max(ex * (seg[b, 1] - s[1]) - ey * (seg[b, 0] - s[0]), ex * (seg[b, 3] - s[1]) - ey * (seg[b, 2] - s[0]))
            else: c = circ[b - ns]; h = ex * (c[1] - s[1]) - ey * (c[0] - s[0])
            if h <= 1e-12 * np.hypot(ex, ey): return False
    return True


@njit(cache=True)
def leaves(x0, y0, w0, seg, wall, nbr, circ, corn, beta, cq, small, wmin, maxd):
    """boxes [x, y, w, cut] of the lattice box until every one is smooth: near corners as wide as cq x distance, in gaps while the gap changes"""
    st = np.empty((8192, 4)); st[0] = np.array([x0, y0, w0, 0.]); ns = 1; cap = 4096; O = np.empty((cap, 5)); no = 0; nf = len(seg) + len(circ); near = np.empty(nf, np.int64); D = np.empty(nf)
    while ns:
        ns -= 1; x, y, w, dep = st[ns]; cx = x + w / 2; cy = y + w / 2; hd = w * .70710678118655; cut = False; m = 0; split = False; a1 = 1e300; a2 = 1e300; k1 = -1
        for k in range(nf):
            d, _, _ = _foot(cx, cy, k, seg, circ); D[k] = d
            if d <= hd * (1 + 1e-12): cut = True
            if d < 2.5 * hd: near[m] = k; m += 1
            if d < a1 and (k >= len(seg) or wall[k]): a1 = d; k1 = k
        if not cut and not inside(cx, cy, seg, circ): continue
        g = 1e300
        if dep < maxd and w > wmin:
            for q in range(len(corn)):
                ddx = max(max(x - corn[q, 0], corn[q, 0] - x - w), 0.); ddy = max(max(y - corn[q, 1], corn[q, 1] - y - w), 0.); r = np.hypot(ddx, ddy)
                if w > cq * r and w > small * corn[q, 2]: split = True; break
            if not split:
                if not cut:
                    for k in range(nf):
                        if k == k1 or (k < len(seg) and not wall[k]) or (k1 >= 0 and k1 < len(seg) and (nbr[k1, 0] == k or nbr[k1, 1] == k)): continue
                        if D[k] < a2: a2 = D[k]
                    if w > beta * (a1 + a2): split = True
                for i in range(m):
                    k = near[i]
                    if split: break
                    if k >= len(seg):
                        if w > .5 * circ[k - len(seg), 2]: split = True; break
                    elif not wall[k]: continue
                    for j in range(m):
                        l = near[j]
                        if l == k or (l < len(seg) and not wall[l]): continue
                        if k < len(seg) and (nbr[k, 0] == l or nbr[k, 1] == l): continue
                        if not _faces(k, l, seg, circ): continue
                        dd, fx, fy = _foot(cx, cy, k, seg, circ); g0, ex, ey = _foot(fx, fy, l, seg, circ)
                        if g0 < g: g = g0
                        if g0 * beta >= w: continue
                        if g0 < 1e-300: continue
                        tx = -(ey - fy) / g0; ty = (ex - fx) / g0; lo = g0; hi = g0
                        for sg in (-.7, .7):
                            _, px, py = _foot(fx + sg * w * tx, fy + sg * w * ty, k, seg, circ); gq, _, _ = _foot(px, py, l, seg, circ); lo = min(lo, gq); hi = max(hi, gq)
                        if hi > 1.7 * lo: split = True; break
                if cut and not split:                     # arcs must be graphs in one direction
                    gx = False; gy = False
                    for i in range(m):
                        k = near[i]
                        if k >= len(seg) and D[k] <= hd:
                            c = circ[k - len(seg)]; r = max(np.hypot(cx - c[0], cy - c[1]), 1e-300); ax = abs(cx - c[0]) / r; ay = abs(cy - c[1]) / r
                            if ay < .55: gx = True
                            if ax < .55: gy = True
                    if gx and gy: split = True
        if split:
            q = w / 2
            for i in range(2):
                for j in range(2): st[ns] = np.array([x + i * q, y + j * q, q, dep + 1]); ns += 1
            continue
        if no == cap: cap *= 2; Q = np.empty((cap, 5)); Q[:no] = O; O = Q
        O[no, 0] = x; O[no, 1] = y; O[no, 2] = w; O[no, 3] = cut; O[no, 4] = g; no += 1
    return O[:no].copy()


@njit(cache=True)
def _arc(c, x, up):
    v = (c[2] - x + c[0]) * (c[2] + x - c[0]); v = np.sqrt(v) if v > 0 else 0.; return c[1] + v if up else c[1] - v


@njit(cache=True)
def pieces(x, y, w, seg, circ, out, G, Wt, n0, no, sw, strip):
    """points of the fluid part of one box: strips between all break points, straight or round tops exactly. seg, circ already swapped if sw."""
    n = n0; br = np.empty(4 + 6 * (len(seg) + len(circ))); br[0] = x; br[1] = x + w; nb = 2; F = np.empty((2 * (len(seg) + len(circ)), 2), np.int64); nF = 0; hd = w * .70710678118655 * (1 + 1e-9); cx = x + w / 2; cy = y + w / 2
    for k in range(len(seg)):
        if _d(cx, cy, seg[k])[0] > hd: continue
        F[nF, 0] = k; F[nF, 1] = 0; nF += 1
        for e in (0, 2):
            if x < seg[k, e] < x + w: br[nb] = seg[k, e]; nb += 1
        dy_ = seg[k, 3] - seg[k, 1]
        if dy_ != 0:
            for yy in (y, y + w):
                t = (yy - seg[k, 1]) / dy_
                if 0 < t < 1:
                    q = seg[k, 0] + t * (seg[k, 2] - seg[k, 0])
                    if x < q < x + w: br[nb] = q; nb += 1
    for k in range(len(circ)):
        c = circ[k]
        if abs(np.hypot(cx - c[0], cy - c[1]) - c[2]) > hd: continue
        for up in range(2): F[nF, 0] = len(seg) + k; F[nF, 1] = up; nF += 1
        for q in (c[0] - c[2], c[0] + c[2]):
            if x < q < x + w: br[nb] = q; nb += 1
        for yy in (y, y + w):
            v = (c[2] - yy + c[1]) * (c[2] + yy - c[1])
            if v > 0:
                for sg in (-1, 1):
                    q = c[0] + sg * np.sqrt(v)
                    if x < q < x + w: br[nb] = q; nb += 1
    b = np.sort(br[:nb]); ym = np.empty(nF + 2); id_ = np.empty(nF + 2, np.int64)
    for s in range(nb - 1):
        xa = b[s]; xb = b[s + 1]
        if xb - xa < 1e-14 * max(1., abs(x)): continue
        nx = n0
        if strip > 0: nx = int(min(n0, max(5, np.ceil(n0 + strip * np.log2((xb - xa) / w)))))          # R6MT3: fewer points across strips much narrower than the box
        xm = (xa + xb) / 2; m = 0; ym[0] = y; id_[0] = -1; m = 1
        for i in range(nF):
            k = F[i, 0]
            if k < len(seg):
                g = seg[k]
                if (g[0] > xm) == (g[2] > xm): continue
                v = g[1] + (xm - g[0]) * (g[3] - g[1]) / (g[2] - g[0])
            else:
                c = circ[k - len(seg)]
                if abs(xm - c[0]) >= c[2]: continue
                v = _arc(c, xm, F[i, 1])
            if y < v < y + w: ym[m] = v; id_[m] = i; m += 1
        ym[m] = y + w; id_[m] = -2; m += 1; o = np.argsort(ym[:m])
        for q in range(m - 1):
            l = o[q]; u = o[q + 1]; yy = (ym[l] + ym[u]) / 2
            if ym[u] - ym[l] <= 0: continue
            if not inside(xm, yy, seg, circ): continue
            if no + n * n > len(out): raise ValueError('points')
            for i in range(nx):
                X = xa + (xb - xa) * G[nx, i]; e = np.empty(2)
                for z in range(2):
                    r = l if z == 0 else u; a = id_[r]
                    if a == -1: e[z] = y
                    elif a == -2: e[z] = y + w
                    else:
                        k = F[a, 0]
                        if k < len(seg): g = seg[k]; e[z] = g[1] + (X - g[0]) * (g[3] - g[1]) / (g[2] - g[0])
                        else: e[z] = _arc(circ[k - len(seg)], X, F[a, 1])
                dY = e[1] - e[0]
                if dY <= 0: continue
                for j in range(n):
                    Y = e[0] + dY * G[n, j]
                    if sw: out[no, 0] = Y; out[no, 1] = X
                    else: out[no, 0] = X; out[no, 1] = Y
                    out[no, 2] = Wt[nx, i] * Wt[n, j] * (xb - xa) * dY; no += 1
    return no


@njit(cache=True)
def fill_box(x0, y0, w0, seg, wall, nbr, circ, corn, segT, circT, beta, cq, small, wmin, maxd, G, Wt, nq, nqo, nlow, slope, wref, strip=0.):
    """points [x, y, weight] of the fluid in one lattice box"""
    L = leaves(x0, y0, w0, seg, wall, nbr, circ, corn, beta, cq, small, wmin, maxd); cap = 4096; out = np.empty((cap, 3)); no = 0; nf = len(seg)
    for q in range(len(L)):
        x, y, w, cut, g = L[q]; m = nq if cut or g < w else nqo; n = m
        if slope > 0: n = int(max(nlow, min(m, np.ceil(m + slope * np.log2(w / min(wref, max(g, 1e-12)))))))
        gx = G[n, :n]; gw = Wt[n, :n]
        need = no + n * n * 40 * (3 + (nf if cut else 0))
        if need > len(out):
            Q = np.empty((2 * need, 3)); Q[:no] = out[:no]; out = Q
        if not cut:
            for i in range(n):
                for j in range(n): out[no, 0] = x + w * gx[i]; out[no, 1] = y + w * gx[j]; out[no, 2] = w * w * gw[i] * gw[j]; no += 1
            continue
        cx = x + w / 2; cy = y + w / 2; hx = 0.; hy = 0.
        for k in range(nf):
            if _d(cx, cy, seg[k])[0] <= w * .7072:
                e = np.hypot(seg[k, 2] - seg[k, 0], seg[k, 3] - seg[k, 1]); hx = max(hx, abs(seg[k, 2] - seg[k, 0]) / e); hy = max(hy, abs(seg[k, 3] - seg[k, 1]) / e)
        vx = 0.; vy = 0.
        for k in range(len(circ)):
            c = circ[k]; r = np.hypot(cx - c[0], cy - c[1])
            if abs(r - c[2]) <= w * .7072: vx = max(vx, abs(cx - c[0]) / r); vy = max(vy, abs(cy - c[1]) / r)
        sw = (vx > vy) if vx + vy > 0 else (hy > hx)
        no = pieces(y, x, w, segT, circT, out, G, Wt, n, no, True, strip) if sw else pieces(x, y, w, seg, circ, out, G, Wt, n, no, False, strip)
    return out[:no]


@njit(cache=True, fastmath=True)
def columns(H, B, bod, cen, num, nd, N, P, cells, h, tf, ta, tb, vel, r):
    """rows of strain (and velocity) of all functions: order cells x terms, then nd numbers and motions. cells (m, 2) centres; N (m, 6, n) weights."""
    m = len(cells); nt = len(tf); n = len(P); C = np.zeros(((4 if vel else 2) * n, m * nt + nd)); X = np.empty((6, n)); Y = np.empty((6, n)); mo = np.empty((3, 3, 6, n)); q = np.empty((6, n)); X[:] = 0; Y[:] = 0; X[1] = 1 / h; Y[2] = 1 / h; psi = np.empty((6, n))
    def put(j):
        for p in range(n): C[p, j] = 2 * psi[4, p] * r[p]
        for p in range(n): C[n + p, j] = 2 * (psi[5, p] - psi[3, p]) * r[p]
        if vel:
            for p in range(n): C[2 * n + p, j] = psi[2, p] * r[p] * vel
            for p in range(n): C[3 * n + p, j] = -psi[1, p] * r[p] * vel
    for c in range(m):
        X[0] = (P[:, 0] - cells[c, 0]) / h; Y[0] = (P[:, 1] - cells[c, 1]) / h; mo[0, 0] = N[c]
        for a in range(3):
            for b in range(3 - a):
                if a: mul(mo[a - 1, b], X, mo[a, b], 6)
                elif b: mul(mo[a, b - 1], Y, mo[a, b], 6)
        for t in range(nt): mul(B[tf[t]], mo[ta[t], tb[t]], psi, 6); put(c * nt + t)
    j0 = m * nt; R = np.zeros((3, 6, n))
    for k in range(len(H)):
        if num[k] >= 0:
            for a in range(6):
                for p in range(n): psi[a, p] = H[k, a, p]
            C2 = j0 + num[k]
            for p in range(n): C[p, C2] += 2 * psi[4, p] * r[p]; C[n + p, C2] += 2 * (psi[5, p] - psi[3, p]) * r[p]
            if vel:
                for p in range(n): C[2 * n + p, C2] += psi[2, p] * r[p] * vel; C[3 * n + p, C2] -= psi[1, p] * r[p] * vel
        b = bod[k]
        if b >= 0:
            for p in range(n):
                x = P[p, 0] - cen[b, 0]; y = P[p, 1] - cen[b, 1]; R[0, 0, p] = y; R[0, 2, p] = 1; R[1, 0, p] = -x; R[1, 1, p] = -1; R[2, 0, p] = -(x * x + y * y) / 2; R[2, 1, p] = -x; R[2, 2, p] = -y; R[2, 3, p] = -.5; R[2, 5, p] = -.5
            for a in range(3):
                mul(R[a], H[k], psi, 6); C2 = j0 + nd - 3 * len(cen) + 3 * b + a
                for p in range(n): C[p, C2] += 2 * psi[4, p] * r[p]; C[n + p, C2] += 2 * (psi[5, p] - psi[3, p]) * r[p]
                if vel:
                    for p in range(n): C[2 * n + p, C2] += psi[2, p] * r[p] * vel; C[3 * n + p, C2] -= psi[1, p] * r[p] * vel
    return C


@njit(cache=True, fastmath=True)
def field(H, B, bod, cen, num, N, P, cells, h, tf, ta, tb, X, Z, U):
    """velocity and strain (u, v, 2 e_xy.., ) of given coefficients: X (m, nt, nr), Z (nz, nr), U (3 nb, nr) -> (nr, 4, n)"""
    m = len(cells); nt = len(tf); n = len(P); nr = X.shape[2]; O = np.zeros((nr, 4, n)); psi = np.zeros((6, n)); x = np.zeros((6, n)); y = np.zeros((6, n)); x[1] = 1 / h; y[2] = 1 / h; mo = np.empty((3, 3, 6, n)); q = np.empty((6, n)); t2 = np.empty((6, n)); R = np.zeros((3, 6, n))
    for r in range(nr):
        psi[:] = 0
        for c in range(m):
            if r == 0 or m > 1:
                x[0] = (P[:, 0] - cells[c, 0]) / h; y[0] = (P[:, 1] - cells[c, 1]) / h; mo[0, 0] = N[c]
                for a in range(3):
                    for b in range(3 - a):
                        if a: mul(mo[a - 1, b], x, mo[a, b], 6)
                        elif b: mul(mo[a, b - 1], y, mo[a, b], 6)
            for f in range(len(B)):
                q[:] = 0; any_ = False
                for t in range(nt):
                    if tf[t] == f and X[c, t, r] != 0: q += X[c, t, r] * mo[ta[t], tb[t]]; any_ = True
                if any_: mul(B[f], q, t2, 6); psi += t2
        for k in range(len(H)):
            if num[k] >= 0: psi += Z[num[k], r] * H[k]
            b = bod[k]
            if b >= 0:
                q[:] = 0
                for p in range(n):
                    a0 = P[p, 0] - cen[b, 0]; a1 = P[p, 1] - cen[b, 1]; q[0, p] = U[3 * b, r] * a1 - U[3 * b + 1, r] * a0 - U[3 * b + 2, r] * (a0 * a0 + a1 * a1) / 2
                    q[1, p] = -U[3 * b + 1, r] - U[3 * b + 2, r] * a0; q[2, p] = U[3 * b, r] - U[3 * b + 2, r] * a1; q[3, p] = -U[3 * b + 2, r] / 2; q[5, p] = -U[3 * b + 2, r] / 2
                mul(q, H[k], t2, 6); psi += t2
        for p in range(n): O[r, 0, p] = psi[2, p]; O[r, 1, p] = -psi[1, p]; O[r, 2, p] = 2 * psi[4, p]; O[r, 3, p] = 2 * (psi[5, p] - psi[3, p])
    return O


@njit(cache=True)
def where(P, seg, circ):
    o = np.empty(len(P), np.bool_)
    for i in range(len(P)): o[i] = inside(P[i, 0], P[i, 1], seg, circ)
    return o


@njit(cache=True, fastmath=False)
def even(X, Y, z0, z1, a, b, A, ins):
    """even source over a polygon: velocity and its slopes (R6MT3: loops for facebase.Source.vel)"""
    n = len(X); o = np.empty((6, n)); f = 1 / (2 * np.pi * A)
    for i in range(n):
        z = complex(X[i], Y[i]); W = 0j; W1 = 0j
        for k in range(len(z0)):
            p = z - z0[k] + 1e-300; q = z - z1[k] + 1e-300; lam = np.log(p / q); c = a[k] * z + b[k]; W += -a[k] * (z1[k] - z0[k]) + c * lam; W1 += a[k] * lam + c * (1 / p - 1 / q)
        W = W / 2j * f; W1 = W1 / 2j * f; t = ins[i] / (2 * A)
        o[0, i] = W.real + t * X[i]; o[1, i] = -W.imag + t * Y[i]; o[2, i] = W1.real + t; o[3, i] = -W1.imag; o[4, i] = -W1.imag; o[5, i] = -W1.real + t
    return o


@njit(cache=True, fastmath=False)
def stream(X, Y, z0, z1, a, b, c):
    """the sum over sides in facebase.Source.psi"""
    n = len(X); o = np.empty(n, np.complex128)
    for i in range(n):
        z = complex(X[i], Y[i]); R = z - c; G = 0j
        for k in range(len(z0)):
            pz = a[k] * z * z / 2 + b[k] * z; p1 = a[k] * z1[k] * z1[k] / 2 + b[k] * z1[k]; p0 = a[k] * z0[k] * z0[k] / 2 + b[k] * z0[k]
            G += (p1 - pz) * np.log((z - z1[k] + 1e-300) / R) - (p0 - pz) * np.log((z - z0[k] + 1e-300) / R) - a[k] * (z1[k] ** 2 - z0[k] ** 2) / 4 - (a[k] * z / 2 + b[k]) * (z1[k] - z0[k])
        o[i] = G / 2j
    return o
