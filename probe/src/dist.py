"""Smooth wall distance of a closed curve and its Taylor numbers (value, slopes, second and third derivatives) at many points.
KIND 1 (R5DA): d = (S / pi + 3 V / 8)^(-1/3), S = integral over the curve of 1/r^4, V = integral of (n.r) / r^5, n out of the solid: exact beside a flat plate of any thickness.
KIND 0: d = (3/4 x integral of 1/r^5)^(-1/4), sees a thin plate's far face. A disc uses its true distance."""
import numpy as np, numba as nb
nj = nb.njit(cache=True, error_model='numpy')
# order: 1, x, y, xx, xy, yy, xxx, xxy, xyy, yyy   (Taylor coefficients, not derivatives)
TAB = np.array([(0, 0, 0)]+[(k, a, b) for k, l in enumerate([[(0, 1), (1, 0)], [(0, 2), (2, 0)], [(0, 3), (1, 1), (3, 0)], [(0, 4), (1, 2), (2, 1), (4, 0)], [(0, 5), (2, 2), (5, 0)], [(0, 6), (1, 3), (3, 1), (6, 0)], [(0, 7), (1, 4), (2, 3), (3, 2), (4, 1), (7, 0)], [(0, 8), (1, 5), (2, 4), (4, 2), (5, 1), (8, 0)], [(0, 9), (2, 5), (5, 2), (9, 0)]], 1) for a, b in l], np.int64)


@nj
def mul(a, b):
    o = np.zeros(10)
    for q in range(len(TAB)): o[TAB[q, 0]] += a[TAB[q, 1]]*b[TAB[q, 2]]
    return o
@nj
def power(a, p):
    v = a[0]; f0 = v**p; f1 = p*f0/v; f2 = (p-1)*f1/v/2; f3 = (p-2)*f2/v/3; d = a.copy(); d[0] = 0.; r = d*f3; r[0] += f2; r = mul(r, d); r[0] += f1; r = mul(r, d); r[0] += f0; return r
@nj
def tail(s, p2):
    """integral of 1/r^5 along a line from s > 0 to infinity: (2 + s/r) / (3 r^2 (r + s)^2)"""
    r2 = mul(s, s)+p2; r = power(r2, .5); c = mul(s, power(r, -1.)); c[0] += 2; q = mul(r, r+s); return mul(c, power(q, -2.))/3
@nj
def tail4(s, p, p2):
    """integral of 1/r^4 along a line from s > 0 to infinity, p > 0 the distance from the line, p2 = p^2"""
    if p2[0] < .1*s[0]*s[0]:
        y = mul(p2, power(s, -2.)); f = np.zeros(4)
        for k in range(18):
            c = (-1.)**k*(k+1)/(2*k+3)
            for j in range(min(k, 3)+1):
                b = 1.
                for q in range(j): b = b*(k-q)/(q+1)
                f[j] += c*b*(y[0]**(k-j) if k > j else 1.)
        d = y.copy(); d[0] = 0.; r = d*f[3]; r[0] += f[2]; r = mul(r, d); r[0] += f[1]; r = mul(r, d); r[0] += f[0]; return mul(r, power(s, -3.))
    ip = power(p, -1.); t = mul(s, ip); u = 1+t[0]**2; d = t.copy(); d[0] = 0.; f1, f2, f3 = -1/u, t[0]/u**2, -(3*t[0]**2-1)/(3*u**3)
    r = d*f3; r[0] += f2; r = mul(r, d); r[0] += f1; r = mul(r, d); r[0] += np.pi/2-np.arctan(t[0]); r = r-mul(t, power(mul(t, t)+one(), -1.)); return mul(r, mul(ip, mul(ip, ip)))/2
@nj
def one(): o = np.zeros(10); o[0] = 1.; return o
@nj
def dists(X, seg, own, circ, cown, ns, side, kind):
    """seg (m, 4) sides a, b; own: which solid; circ (k, 3), cown. -> (ns, n, 10); a circle's inside counts as outside of nothing: |x - c| - r"""
    n = len(X); D = np.zeros((ns, n, 10)); has = np.zeros(ns)
    for k in range(len(seg)): has[own[k]] = 1
    for i in nb.prange(n):
        x, y = X[i, 0], X[i, 1]
        for k in range(len(seg)):
            ax, ay, bx, by = seg[k]; L = np.hypot(bx-ax, by-ay); tx, ty = (bx-ax)/L, (by-ay)/L; s = np.zeros(10); p = np.zeros(10); s[0] = (x-ax)*tx+(y-ay)*ty; s[1] = tx; s[2] = ty; p[0] = (x-ax)*-ty+(y-ay)*tx; p[1] = -ty; p[2] = tx; p2 = mul(p, p); u = -s; u[0] += L       # s from a, u from b
            if s[0] <= 0: v = -s; f = tail_safe(v, p2)-tail_safe(u, p2)
            elif u[0] <= 0: w = -u; f = tail_safe(w, p2)-tail_safe(s, p2)
            else: f = 4/3*power(p2, -2.)-tail_safe(s, p2)-tail_safe(u, p2)
            if kind == 0: D[own[k], i] += .75*f; continue
            q = p*side[own[k]]; D[own[k], i] += .375*mul(q, f); v = p if p[0] > 0 else -p
            if s[0] < 0: g = tail4(-s, v, p2)-tail4(u, v, p2)
            elif u[0] < 0: g = tail4(-u, v, p2)-tail4(s, v, p2)
            else: ip = power(v, -1.); g = np.pi/2*mul(ip, mul(ip, ip))-tail4(s, v, p2)-tail4(u, v, p2)
            D[own[k], i] += g/np.pi
        for b in range(ns):
            if has[b]: D[b, i] = power(D[b, i], -.25 if kind == 0 else -1/3)
        for k in range(len(circ)):
            q = np.zeros(10); a, b = x-circ[k, 0], y-circ[k, 1]; q[0] = a*a+b*b; q[1] = 2*a; q[2] = 2*b; q[3] = 1; q[5] = 1; r = power(q, .5); r[0] -= circ[k, 2]; D[cown[k], i] = r
    return D
@nj
def tail_safe(s, p2):
    if s[0]*s[0]+p2[0] < 1e-300: s = s.copy(); s[0] = 1e-150
    return tail(s, p2)
