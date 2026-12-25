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


@njit(cache=True)
def hats(P, S, na, nb, nn):
    """(1 / pi) integral over each panel of (hat function) / distance^2, summed to the nn nodes: (nn, 10, npts)."""
    n = len(P); O = np.zeros((nn, 10, n)); c = np.zeros(10); e = np.zeros(10); th = np.zeros(10); iy = np.zeros(4); T = np.zeros(10); ip = 1 / np.pi
    for s in range(len(S)):
        ax, ay, bx, by = S[s]; L = np.hypot(bx - ax, by - ay); tx = (bx - ax) / L; ty = (by - ay) / L
        for i in range(n):
            rx = P[i, 0] - ax; ry = P[i, 1] - ay; x = rx * tx + ry * ty; y = -rx * ty + ry * tx; sg = 1.
            if y < 0: y = -y; sg = -1.
            u = x - L; m = min(abs(x), abs(u))
            if y < 1e-10: y = 1e-10
            z = complex(x, y); v = complex(u, y); iz = 1 / z; iv = 1 / v; g1 = iv - iz; g2 = -(iv * iv - iz * iz) / 2; g3 = (iv ** 3 - iz ** 3) / 3
            if x * u > 0 and y < .25 * m:
                c[:] = 0.
                for k in range(14):
                    q = 2 * k + 1; a = (-1.) ** k / q; U = u ** -q; X = x ** -q; f0 = U - X; f1 = -q * (U / u - X / x); f2 = q * (q + 1) * (U / u / u - X / x / x) / 2; f3 = -q * (q + 1) * (q + 2) * (U / u ** 3 - X / x ** 3) / 6; h = 2 * k
                    Y0 = y ** h; Y1 = h * y ** (h - 1) if h >= 1 else 0.; Y2 = h * (h - 1) / 2 * y ** (h - 2) if h >= 2 else 0.; Y3 = h * (h - 1) * (h - 2) / 6 * y ** (h - 3) if h >= 3 else 0.
                    c[0] += a * f0 * Y0; c[1] += a * f1 * Y0; c[2] += a * f0 * Y1; c[3] += a * f2 * Y0; c[4] += a * f1 * Y1; c[5] += a * f0 * Y2; c[6] += a * f3 * Y0; c[7] += a * f2 * Y1; c[8] += a * f1 * Y2; c[9] += a * f0 * Y3
                c *= ip
            else:
                th[0] = np.arctan2(y, u) - np.arctan2(y, x); th[1] = g1.imag; th[2] = g1.real; th[3] = g2.imag; th[4] = 2 * g2.real; th[5] = -g2.imag; th[6] = g3.imag; th[7] = 3 * g3.real; th[8] = -3 * g3.imag; th[9] = -g3.real
                iy[0] = 1 / y * ip; iy[1] = -iy[0] / y; iy[2] = -iy[1] / y; iy[3] = -iy[2] / y
                c[0] = th[0] * iy[0]; c[1] = th[1] * iy[0]; c[2] = th[2] * iy[0] + th[0] * iy[1]; c[3] = th[3] * iy[0]; c[4] = th[4] * iy[0] + th[1] * iy[1]; c[5] = th[5] * iy[0] + th[2] * iy[1] + th[0] * iy[2]
                c[6] = th[6] * iy[0]; c[7] = th[7] * iy[0] + th[3] * iy[1]; c[8] = th[8] * iy[0] + th[4] * iy[1] + th[1] * iy[2]; c[9] = th[9] * iy[0] + th[5] * iy[1] + th[2] * iy[2] + th[0] * iy[3]
            # x I0 + log ratio, then / L : the hat that rises towards b
            e[0] = x * c[0] + ip * .5 * np.log((u * u + y * y) / (x * x + y * y)); e[1] = x * c[1] + c[0] + ip * g1.real; e[2] = x * c[2] - ip * g1.imag
            e[3] = x * c[3] + c[1] + ip * g2.real; e[4] = x * c[4] + c[2] - 2 * ip * g2.imag; e[5] = x * c[5] - ip * g2.real
            e[6] = x * c[6] + c[3] + ip * g3.real; e[7] = x * c[7] + c[4] - 3 * ip * g3.imag; e[8] = x * c[8] + c[5] - 3 * ip * g3.real; e[9] = x * c[9] + ip * g3.imag
            a = tx; b = ty; p = -ty * sg; q_ = tx * sg
            for w in range(2):
                nd = nb[s] if w == 0 else na[s]
                for k in range(10): th[k] = e[k] / L if w == 0 else c[k] - e[k] / L
                o = O[nd]
                o[0, i] += th[0]; o[1, i] += th[1] * a + th[2] * p; o[2, i] += th[1] * b + th[2] * q_
                o[3, i] += th[3] * a * a + th[4] * a * p + th[5] * p * p; o[4, i] += 2 * th[3] * a * b + th[4] * (a * q_ + b * p) + 2 * th[5] * p * q_; o[5, i] += th[3] * b * b + th[4] * b * q_ + th[5] * q_ * q_
                o[6, i] += th[6] * a ** 3 + th[7] * a * a * p + th[8] * a * p * p + th[9] * p ** 3
                o[7, i] += 3 * th[6] * a * a * b + th[7] * (a * a * q_ + 2 * a * b * p) + th[8] * (b * p * p + 2 * a * p * q_) + 3 * th[9] * p * p * q_
                o[8, i] += 3 * th[6] * a * b * b + th[7] * (b * b * p + 2 * a * b * q_) + th[8] * (a * q_ * q_ + 2 * b * p * q_) + 3 * th[9] * p * q_ * q_
                o[9, i] += th[6] * b ** 3 + th[7] * b * b * q_ + th[8] * b * q_ * q_ + th[9] * q_ ** 3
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
    Wx = dx(W); Wy = dy(W); B = np.empty((22, 6, n)); mul(W6, W6, B[0], 6)
    for k in range(3): mul(B[3 * k], K6, B[3 * k + 3], 6)
    for k in range(4): mul(B[3 * k], Wx, B[3 * k + 1], 6); mul(B[3 * k], Wy, B[3 * k + 2], 6)
    kx = dx(K); ky = dy(K); g2 = np.empty((6, n)); mul(kx, kx, g2, 6); mul(ky, ky, s, 6); g2 += s; mul(K6, K6, s, 6); mul(s, s, t, 6); t += g2 + 1e-30; q = rec(t, 6); mul(g2, q, t, 6); mul(B[6], t, B[12], 6); mul(B[12], Wx, B[13], 6); mul(B[12], Wy, B[14], 6); mul(B[3], t, B[15], 6)
    mul(Wx, Wx, s, 6); mul(B[6], s, B[16], 6); mul(Wx, Wy, s, 6); mul(B[6], s, B[17], 6); mul(Wy, Wy, s, 6); mul(B[6], s, B[18], 6); B[19] = 0; B[20] = 0; B[21] = 0; B[19, 0] = 1
    o = np.empty((len(sel), 6, n))
    for i in range(len(sel)): o[i] = B[sel[i]]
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
def pieces(x, y, w, seg, circ, out, pts, gx, gw, no, sw):
    """points of the fluid part of one box: strips between all break points, straight or round tops exactly. seg, circ already swapped if sw."""
    n = len(gx); br = np.empty(4 + 6 * (len(seg) + len(circ))); br[0] = x; br[1] = x + w; nb = 2; F = np.empty((2 * (len(seg) + len(circ)), 2), np.int64); nF = 0; hd = w * .70710678118655 * (1 + 1e-9); cx = x + w / 2; cy = y + w / 2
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
            for i in range(n):
                X = xa + (xb - xa) * gx[i]; e = np.empty(2)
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
                    Y = e[0] + dY * gx[j]
                    if sw: out[no, 0] = Y; out[no, 1] = X
                    else: out[no, 0] = X; out[no, 1] = Y
                    out[no, 2] = gw[i] * gw[j] * (xb - xa) * dY; no += 1
    return no


@njit(cache=True)
def fill_box(x0, y0, w0, seg, wall, nbr, circ, corn, segT, circT, beta, cq, small, wmin, maxd, G, Wt, nq, nlow, slope, wref):
    """points [x, y, weight] of the fluid in one lattice box"""
    L = leaves(x0, y0, w0, seg, wall, nbr, circ, corn, beta, cq, small, wmin, maxd); cap = 4096; out = np.empty((cap, 3)); no = 0; nf = len(seg)
    for q in range(len(L)):
        x, y, w, cut, g = L[q]; n = nq
        if slope > 0: n = int(max(nlow, min(nq, np.ceil(nq + slope * np.log2(w / min(wref, max(g, 1e-12)))))))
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
        no = pieces(y, x, w, segT, circT, out, L, gx, gw, no, True) if sw else pieces(x, y, w, seg, circ, out, L, gx, gw, no, False)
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
