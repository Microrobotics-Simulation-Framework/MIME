"""Inner loops of form3: values of a scalar factor times tensor splines, turned into strain and speed rows, one point at a time."""
import numpy as np, numba as nb
opt = dict(cache=True, nogil=True, fastmath=True)
@nb.njit(**opt)
def uni(u, p, h, o):                               # uniform splines of degree 3 or 2 on one cell, u in [0, 1]: o[value, slope, second slope][spline]
    v = 1-u
    if p == 3:
        o[0, 0], o[0, 1], o[0, 2], o[0, 3] = v*v*v/6, (3*u*u*u-6*u*u+4)/6, (3*v*v*v-6*v*v+4)/6, u*u*u/6; o[1, 0], o[1, 1], o[1, 2], o[1, 3] = -v*v/2, (3*u*u-4*u)/2, (-3*v*v+4*v)/2, u*u/2; o[2, 0], o[2, 1], o[2, 2], o[2, 3] = v, 3*u-2, 3*v-2, u
    else: o[0, 0], o[0, 1], o[0, 2] = v*v/2, (1+2*u*v)/2, u*u/2; o[1, 0], o[1, 1], o[1, 2] = -v, v-u, u; o[2, 0], o[2, 1], o[2, 2] = 1., -2., 1.
    for r in range(4): o[1, r] /= h; o[2, r] /= h*h
@nb.njit(**opt)
def spl(t, m, p, x, o):                            # t[:m] knots, degree p: values and two slopes of the p+1 live splines; returns the first index
    n = m-p-1; i = p
    while i < n-1 and x >= t[i+1]: i += 1
    N = np.zeros((4, 5)); N[0, 1] = 1.
    for q in range(1, p+1):
        for r in range(q+1):
            a = i-q+r; v = 0.; d = t[a+q]-t[a]
            if r > 0 and d > 0: v += (x-t[a])/d*N[q-1, r]
            d = t[a+q+1]-t[a+1]
            if r < q and d > 0: v += (t[a+q+1]-x)/d*N[q-1, r+1]
            N[q, 1+r] = v
    for r in range(p+1):
        o[0, r] = N[p, 1+r]; a = i-p+r; d1 = t[a+p]-t[a]; d2 = t[a+p+1]-t[a+1]; c1 = p/d1 if r > 0 and d1 > 0 else 0.; c2 = p/d2 if r < p and d2 > 0 else 0.; o[1, r] = (c1*N[p-1, r] if r > 0 else 0.)-(c2*N[p-1, r+1] if r < p else 0.); s = 0.
        for w in range(2):
            b, c = (a, c1) if w == 0 else (a+1, -c2)
            if c == 0.: continue
            rr = r-1+w; e1 = t[b+p-1]-t[b]; e2 = t[b+p]-t[b+1]
            if rr > 0 and e1 > 0: s += c*(p-1)/e1*N[p-2, rr]
            if rr < p-1 and e2 > 0: s -= c*(p-1)/e2*N[p-2, rr+1]
        o[2, r] = s
    return i-p
@nb.njit(**opt)
def put(B, q, c, nr, u, G, T, turned, wv, wu):     # speeds u and slopes G[i, l] = d u_i / d x_l in the lattice's axes -> 6 strain rows (and 3 speed rows) at point q, column c
    s2 = .7071067811865476; y0, y1, y2, y3, y4, y5 = G[0, 0], G[1, 1], G[2, 2], (G[1, 2]+G[2, 1])*s2, (G[0, 2]+G[2, 0])*s2, (G[0, 1]+G[1, 0])*s2
    if turned:
        for r in range(6): B[q*nr+r, c] += wv*(T[r, 0]*y0+T[r, 1]*y1+T[r, 2]*y2+T[r, 3]*y3+T[r, 4]*y4+T[r, 5]*y5)
    else: B[q*nr, c] += wv*y0; B[q*nr+1, c] += wv*y1; B[q*nr+2, c] += wv*y2; B[q*nr+3, c] += wv*y3; B[q*nr+4, c] += wv*y4; B[q*nr+5, c] += wv*y5
    if nr == 9:
        for r in range(3): B[q*nr+6+r, c] += wu*(T[6+r, 0]*u[0]+T[6+r, 1]*u[1]+T[6+r, 2]*u[2]) if turned else wu*u[r]
@nb.njit(**opt)
def edge(X, f, room, kn, nk, H, o, N, no, of, sh, base, T, turned, wv, wu, nr, pos, ids, nid, B, go):
    """potential = f x (spline times axis m); go = 0: only collect the columns, 1: fill. Returns the number of columns"""
    v = np.zeros((3, 2, 3, 4)); st = np.zeros((3, 2), np.int64); u = np.zeros(3); G = np.zeros((3, 3))
    for q in range(X.shape[0]):
        h = f[q]
        if h[0] == 0. and h[4] == 0. and h[5] == 0. and h[6] == 0.: continue
        ok = True
        for d in range(3):
            if room: st[d, 0] = spl(kn[d], nk[d], 3, X[q, d], v[d, 0]); st[d, 1] = spl(kn[d, 1:], nk[d]-2, 2, X[q, d], v[d, 1])
            else:
                c = X[q, d]/H; i = int(np.floor(c)); ok = ok and o[d] <= i < o[d]+N[d]; st[d] = i-o[d]
                if go: uni(c-i, 3, H, v[d, 0]); uni(c-i, 2, H, v[d, 1])
        if not ok: continue
        for m in range(3):
            g0, g1, g2 = int(m == 0), int(m == 1), int(m == 2); V0, V1, V2 = v[0, g0], v[1, g1], v[2, g2]; a, b = (m+1) % 3, (m+2) % 3
            for i in range(4-g0):
                for j in range(4-g1):
                    k0 = of[m]+((st[0, g0]+i)*sh[m, 1]+st[1, g1]+j)*sh[m, 2]+st[2, g2]
                    for k in range(4-g2):
                        e = no[k0+k]
                        if e < 0: continue
                        e += base
                        if not go:
                            if pos[e] < 0: pos[e] = nid; ids[nid] = e; nid += 1
                            continue
                        x, y, z = V0[0, i], V1[0, j], V2[0, k]; x1, y1, z1 = V0[1, i], V1[1, j], V2[1, k]; n = x*y*z; nx, ny, nz = x1*y*z, x*y1*z, x*y*z1
                        g = (h[1]*n+h[0]*nx, h[2]*n+h[0]*ny, h[3]*n+h[0]*nz); xx = h[4]*n+2*h[1]*nx+h[0]*V0[2, i]*y*z; yy = h[5]*n+2*h[2]*ny+h[0]*x*V1[2, j]*z; zz = h[6]*n+2*h[3]*nz+h[0]*x*y*V2[2, k]; xy = h[7]*n+h[1]*ny+h[2]*nx+h[0]*x1*y1*z; xz = h[8]*n+h[1]*nz+h[3]*nx+h[0]*x1*y*z1; yz = h[9]*n+h[2]*nz+h[3]*ny+h[0]*x*y1*z1
                        S = ((xx, xy, xz), (xy, yy, yz), (xz, yz, zz)); u[m] = 0.; u[a] = g[b]; u[b] = -g[a]
                        for l in range(3): G[m, l] = 0.; G[a, l] = S[b][l]; G[b, l] = -S[a][l]
                        put(B, q, pos[e], nr, u, G, T, turned, wv[q], wu[q])
    return nid
@nb.njit(**opt)
def grad(X, f, H, o, N, no, of, sh, base, T, turned, wv, wu, nr, pos, ids, nid, B, go):
    """potential = f x gradient of a scalar spline: speed = grad f x grad spline"""
    v = np.zeros((3, 3, 4)); st = np.zeros(3, np.int64); u = np.zeros(3); G = np.zeros((3, 3))
    for q in range(X.shape[0]):
        h = f[q]
        if h[1] == 0. and h[2] == 0. and h[3] == 0. and h[4] == 0. and h[5] == 0. and h[6] == 0.: continue
        ok = True
        for d in range(3):
            c = X[q, d]/H; i = int(np.floor(c)); ok = ok and o[d] <= i < o[d]+N[d]; st[d] = i-o[d]
            if go: uni(c-i, 3, H, v[d])
        if not ok: continue
        F = ((h[4], h[7], h[8]), (h[7], h[5], h[9]), (h[8], h[9], h[6]))
        for i in range(4):
            for j in range(4):
                for k in range(4):
                    e = no[of+((st[0]+i)*sh[1]+st[1]+j)*sh[2]+st[2]+k]
                    if e < 0: continue
                    e += base
                    if not go:
                        if pos[e] < 0: pos[e] = nid; ids[nid] = e; nid += 1
                        continue
                    x, y, z = v[0, 0, i], v[1, 0, j], v[2, 0, k]; x1, y1, z1 = v[0, 1, i], v[1, 1, j], v[2, 1, k]; p = (x1*y*z, x*y1*z, x*y*z1); xy, xz, yz = x1*y1*z, x1*y*z1, x*y1*z1; S = ((v[0, 2, i]*y*z, xy, xz), (xy, x*v[1, 2, j]*z, yz), (xz, yz, x*y*v[2, 2, k]))
                    for a in range(3):
                        b, c = (a+1) % 3, (a+2) % 3; u[a] = h[1+b]*p[c]-h[1+c]*p[b]
                        for l in range(3): G[a, l] = F[b][l]*p[c]+h[1+b]*S[c][l]-F[c][l]*p[b]-h[1+c]*S[b][l]
                    put(B, q, pos[e], nr, u, G, T, turned, wv[q], wu[q])
    return nid
@nb.njit(**opt)
def stiff(Y, f, base, wv, wu, nr, pos, ids, nid, B, go, eye):
    """potential = f x (1/2 v x y, or -1/2 |y|^2 w): six motions about the middle, room's axes"""
    if not go:
        for k in range(6):
            if pos[base+k] < 0: pos[base+k] = nid; ids[nid] = base+k; nid += 1
        return nid
    u = np.zeros(3); G = np.zeros((3, 3)); A = np.zeros(3); W = np.zeros((3, 3))
    for q in range(Y.shape[0]):
        h = f[q]; y = Y[q]
        if h[0] == 0. and h[1] == 0. and h[2] == 0. and h[3] == 0.: continue
        F = ((h[4], h[7], h[8]), (h[7], h[5], h[9]), (h[8], h[9], h[6]))
        for k in range(6):
            W[:] = 0.; A[:] = 0.; m = k % 3; a, b = (m+1) % 3, (m+2) % 3; D = np.zeros((3, 3)); U = np.zeros(3)
            if k < 3: U[m] = 1.; A[a] = -.5*y[b]; A[b] = .5*y[a]; D[a, b] = -.5; D[b, a] = .5       # 1/2 e x y
            else:
                U[a] = -y[b]; U[b] = y[a]; W[a, b] = -1.; W[b, a] = 1.; A[m] = -.5*(y[0]*y[0]+y[1]*y[1]+y[2]*y[2])
                for l in range(3): D[m, l] = -y[l]
            for i in range(3):
                b, c = (i+1) % 3, (i+2) % 3; u[i] = h[0]*U[i]+h[1+b]*A[c]-h[1+c]*A[b]
                for l in range(3): G[i, l] = h[1+l]*U[i]+h[0]*W[i, l]+F[b][l]*A[c]+h[1+b]*D[c, l]-F[c][l]*A[b]-h[1+c]*D[b, l]
            put(B, q, pos[base+k], nr, u, G, eye, False, wv[q], wu[q])
    return nid
@nb.njit(cache=True)
def pattern(N, ep, ei):                            # upper pattern from sorted index lists of pieces
    cnt = np.zeros(N + 1, np.int64)
    for i in ei: cnt[i + 1] += 1
    cp = np.cumsum(cnt); fill = cp[:-1].copy(); el = np.empty(len(ei), np.int32); wh = np.empty(len(ei), np.int32)
    for e in range(len(ep) - 1):
        for k in range(ep[e], ep[e + 1]): i = ei[k]; el[fill[i]] = e; wh[fill[i]] = k - ep[e]; fill[i] += 1
    mark = np.full(N, -1, np.int32); ip = np.zeros(N + 1, np.int64)
    for r in range(2):
        mark[:] = -1; t = 0
        if r == 1: idx = np.empty(ip[N], np.int32)
        for i in range(N):
            s = t
            for k in range(cp[i], cp[i + 1]):
                e = el[k]
                for a in range(ep[e] + wh[k], ep[e + 1]):
                    j = ei[a]
                    if mark[j] != i:
                        mark[j] = i
                        if r == 1: idx[t] = j
                        t += 1
            if r == 0: ip[i + 1] = t
            else: idx[s:t] = np.sort(idx[s:t])
    return ip, idx
@nb.njit(cache=True, nogil=True)
def scatter(ip, idx, val, I, Ke):                  # I sorted; Ke full or upper (rows <= columns)
    n = len(I)
    for a in range(n):
        i = I[a]; lo = ip[i]; hi = ip[i + 1]; b = a
        while b < n:
            j = I[b]; l, h = lo, hi
            while l < h:
                m = (l + h) // 2
                if idx[m] < j: l = m + 1
                else: h = m
            lo = l
            while b < n and lo < hi and idx[lo] == I[b]: val[lo] += Ke[a, b]; lo += 1; b += 1
@nb.njit(cache=True)
def scale(ip, ix, va, d):
    for i in range(len(d)):
        for k in range(ip[i], ip[i+1]): va[k] *= d[i]*d[ix[k]]
