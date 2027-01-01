"""bend.py: a skin that bends: the closed cubic spline through the grid's skin corners (parameter: the corner's number). Way to it, and the part of a triangle inside or outside it."""
import numpy as np
from numba import njit
import way as wy
def second(P):                                      # second slopes at the knots, periodic: linear in the corners, so rates pass through
    n = len(P); A = 4*np.eye(n)+np.roll(np.eye(n), 1, 1)+np.roll(np.eye(n), -1, 1); return np.linalg.solve(A, 6*(np.roll(P, -1, 0)-2*P+np.roll(P, 1, 0)))
@njit(cache=True, nogil=True)
def _at(P, M, j, u):                                # place, slope, second slope at part u of span j
    k = (j+1) % len(P); v = 1-u; a, b, c = np.empty(2, P.dtype), np.empty(2, P.dtype), np.empty(2, P.dtype)
    for d in range(2): a[d] = v*P[j, d]+u*P[k, d]+((v*v*v-v)*M[j, d]+(u*u*u-u)*M[k, d])/6; b[d] = P[k, d]-P[j, d]+((1-3*v*v)*M[j, d]+(3*u*u-1)*M[k, d])/6; c[d] = v*M[j, d]+u*M[k, d]
    return a, b, c
@njit(cache=True, nogil=True)
def _way(x, P, M, Pr, Mr, m):
    """jet of the signed distance (out: positive): slope the normal, second slope k / (1 + k D) along the skin. Pr, Mr: the real skin, for the search of the foot"""
    n = len(P); o = np.zeros((m, len(x)), P.dtype); worst = 9.; S = np.empty((4*n, 2))
    for j in range(n):
        for i in range(4): S[4*j+i] = _at(Pr, Mr, j, i/4)[0]
    for p in range(len(x)):
        X0, X1 = x[p, 0].real, x[p, 1].real; b = 0; d = 1e99
        for i in range(4*n):
            e = (S[i, 0]-X0)**2+(S[i, 1]-X1)**2
            if e < d: d = e; b = i
        t = b/4
        for it in range(30):
            j = int(np.floor(t)); a, s, c = _at(Pr, Mr, j % n, t-j); r0, r1 = a[0]-X0, a[1]-X1; g = r0*s[0]+r1*s[1]; h = s[0]**2+s[1]**2+r0*c[0]+r1*c[1]; dt = -g/(h if h > 0 else s[0]**2+s[1]**2); dt = min(max(dt, -.5), .5); t += dt
            if abs(dt) < 1e-15: break
        j = int(np.floor(t)); u = 0*P[0, 0]+(t-j); j %= n
        for it in range(2): a, s, c = _at(P, M, j, u); r0, r1 = a[0]-x[p, 0], a[1]-x[p, 1]; u -= (r0*s[0]+r1*s[1])/(s[0]*s[0]+s[1]*s[1]+r0*c[0]+r1*c[1])
        a, s, c = _at(P, M, j, u); l = np.sqrt(s[0]*s[0]+s[1]*s[1]); tx, ty = s[0]/l, s[1]/l; D = (x[p, 0]-a[0])*ty-(x[p, 1]-a[1])*tx; k = (s[0]*c[1]-s[1]*c[0])/(l*l*l); q = 1+k*D; worst = min(worst, q.real)
        o[0, p] = D
        if m > 1: o[1, p] = ty; o[2, p] = -tx
        if m > 3: k = k/q/2; o[3, p] = k*tx*tx; o[4, p] = 2*k*tx*ty; o[5, p] = k*ty*ty
    return o, worst
def way(x, P, m, check=True):
    M = second(P); o, w = _way(np.asarray(x, P.dtype) if not np.iscomplexobj(x) else x, P if P.dtype == x.dtype else P.astype(x.dtype), M if P.dtype == x.dtype else M.astype(x.dtype), P.real.copy(), M.real.copy(), m)
    if check and w < .5: raise SystemExit('STOP skin: hollow too deep for its coat, 1 + k D = %.3g' % w)
    return o
@njit(cache=True, nogil=True)
def _radius(P, M, m, A, a):                         # the skin along the ray of angle a from the middle m; A: angles of the knots, rising from A[0]
    n = len(P); a = A[0]+(a-A[0]) % (2*np.pi); j = min(max(np.searchsorted(A, a, side='right')-1, 0), n-1); cx, cy = np.cos(a), np.sin(a); hi = A[j+1] if j+1 < n else A[0]+2*np.pi; u = (a-A[j])/(hi-A[j])
    for it in range(20):
        s, b, _ = _at(P, M, j, u); f = (s[0]-m[0])*cy-(s[1]-m[1])*cx; du = f/(b[0]*cy-b[1]*cx); u -= du
        if abs(du) < 1e-15: break
    s = _at(P, M, j, u)[0]; return (s[0]-m[0])*cx+(s[1]-m[1])*cy
@njit(cache=True, nogil=True)
def _strips(T, P, M, m, inner, gx, gw):
    n = len(gx); N = len(P); cap = 12*len(T); X = np.empty((cap*n*n, 2)); W = np.empty(cap*n*n); O = np.empty(cap*n*n, np.int64); k = 0; A = np.empty(N)
    for j in range(N): A[j] = np.arctan2(P[j, 1]-m[1], P[j, 0]-m[0])
    for j in range(1, N):
        while A[j] < A[j-1]: A[j] += 2*np.pi
    if A[-1]-A[0] >= 2*np.pi: raise ValueError('skin not star-shaped about its middle')
    pn, an, ph = np.empty(3), np.empty(3), np.empty(3)
    for t in range(len(T)):
        Q = T[t]-m; c = Q[0]+Q[1]+Q[2]; ref = np.arctan2(c[1], c[0]); cr, sr = np.cos(ref), np.sin(ref); B = np.empty(60); nb = 0
        for i in range(3): ph[i] = np.arctan2(cr*Q[i, 1]-sr*Q[i, 0], cr*Q[i, 0]+sr*Q[i, 1]); B[nb] = ph[i]; nb += 1
        lo, hi = ph.min(), ph.max()
        for i in range(3):
            j = (i+1) % 3; ex, ey = Q[j, 0]-Q[i, 0], Q[j, 1]-Q[i, 1]; l = np.sqrt(ex*ex+ey*ey); nx, ny = ey/l, -ex/l; p = Q[i, 0]*nx+Q[i, 1]*ny
            if p < 0: p, nx, ny = -p, -nx, -ny
            pn[i] = p; an[i] = np.arctan2(cr*ny-sr*nx, cr*nx+sr*ny)
        for j in range(N):                          # knots inside the triangle's fan, and where the skin meets the sides
            a = (A[j]-ref+np.pi) % (2*np.pi)-np.pi; b = a+((A[j+1] if j+1 < N else A[0]+2*np.pi)-A[j])
            if a > hi or b < lo:
                if not (b > np.pi and lo < b-2*np.pi): continue
            if a > lo and a < hi: B[nb] = a; nb += 1
            z = (j+1) % N; P0, P1, M0, M1 = P[j]-m, P[z]-m, M[j], M[z]
            for i in range(3):
                q = (i+1) % 3; ex, ey = Q[q, 0]-Q[i, 0], Q[q, 1]-Q[i, 1]; f = np.empty(4)
                for d in range(4):                  # cubic in u: (skin - corner) x side
                    if d == 0: s0, s1 = P0[0]-Q[i, 0], P0[1]-Q[i, 1]
                    elif d == 1: s0, s1 = P1[0]-P0[0]-M0[0]/3-M1[0]/6, P1[1]-P0[1]-M0[1]/3-M1[1]/6
                    elif d == 2: s0, s1 = M0[0]/2, M0[1]/2
                    else: s0, s1 = (M1[0]-M0[0])/6, (M1[1]-M0[1])/6
                    f[3-d] = s0*ey-s1*ex
                big = np.abs(f).max(); g = f.copy()
                while len(g) > 1 and abs(g[0]) < 1e-13*big: g = g[1:]
                if len(g) < 2: continue
                R = np.roots(g.astype(np.complex128))
                for r in R:
                    if abs(r.imag) > 1e-9: continue
                    u = r.real
                    if u < -1e-12 or u > 1+1e-12: continue
                    for _ in range(2):
                        fu = ((f[0]*u+f[1])*u+f[2])*u+f[3]; du = (3*f[0]*u+2*f[1])*u+f[2]
                        if du != 0: u -= min(max(fu/du, -1e-6), 1e-6)
                    s = _at(P, M, j, u)[0]-m; w = ((s[0]-Q[i, 0])*ex+(s[1]-Q[i, 1])*ey)/(ex*ex+ey*ey)
                    if w > 0 and w < 1: B[nb] = np.arctan2(cr*s[1]-sr*s[0], cr*s[0]+sr*s[1]); nb += 1
        B = np.sort(B[:nb])
        for q in range(nb-1):
            a0, a1 = B[q], B[q+1]
            if a1-a0 < 1e-13: continue
            am = (a0+a1)/2; r0, r1, i0, i1 = 1e99, -1., -1, -1
            for i in range(3):
                j = (i+1) % 3
                if am > min(ph[i], ph[j]) and am < max(ph[i], ph[j]):
                    r = pn[i]/np.cos(am-an[i])
                    if r < r0: r0 = r; i0 = i
                    if r > r1: r1 = r; i1 = i
            rs = _radius(P, M, m, A, am+ref)
            if i0 == i1 or (rs >= r1 and not inner) or (rs <= r0 and inner): continue
            for u in range(n):
                a = a0+(a1-a0)*gx[u]; r_, R_ = pn[i0]/np.cos(a-an[i0]), pn[i1]/np.cos(a-an[i1])
                if rs > r0 and rs < r1:
                    if inner: R_ = _radius(P, M, m, A, a+ref)
                    else: r_ = _radius(P, M, m, A, a+ref)
                d = R_-r_; ca, sa = np.cos(a+ref), np.sin(a+ref)
                if d < -1e-12: raise ValueError('strip: negative width')
                if d < 1e-15: continue
                for v in range(n): r = r_+d*gx[v]; X[k, 0] = m[0]+r*ca; X[k, 1] = m[1]+r*sa; W[k] = gw[u]*gw[v]*(a1-a0)*d*r; O[k] = t; k += 1
    return X[:k].copy(), W[:k].copy(), O[:k].copy()
def strips(T, P, inner, n): x, w = np.polynomial.legendre.leggauss(n); return _strips(T, P, second(P), P.mean(0), inner, (x+1)/2, w/2)
