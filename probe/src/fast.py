"""The same sums as leanb.Space, for long rooms: small blocks a cell kept as they are, banded factor, threads. Nothing of the form changes.
import fast  (before rul.run): puts Space, shapes, inpoly of leanb into this shape."""
import os, math, inspect, numpy as np, scipy.linalg as sl, leanb as L
from numba import njit
from concurrent.futures import ThreadPoolExecutor as TP
NT = int(os.environ.get('NT', '4')); pool = TP(NT)
Old = L.Space; _shapes = L.shapes
ntable = njit(nogil=True)(L.table.py_func)
@njit(nogil=True)
def _inp(X, P):
    n = len(P); o = np.zeros(len(X), np.bool_); xl, xh, yl, yh = P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max()
    for i in range(len(X)):
        x, y = X[i, 0], X[i, 1]
        if x > xh or y > yh or y < yl: continue
        c = False
        for e in range(n):
            a0, a1 = P[e]; b0, b1 = P[(e+1) % n]
            if (a1 > y) != (b1 > y) and x < (b0-a0)*(y-a1)/(b1-a1)+a0: c = not c
        o[i] = c
    return o
def inpoly(X, P): return _inp(np.ascontiguousarray(X), np.ascontiguousarray(P))
def shapes(X, seg, cur, *a):
    X = np.ascontiguousarray(X); n = len(X)
    if n < 2000: return nshapes(X, seg, cur, *a)
    k = np.linspace(0, n, 4*NT+1).astype(int); r = list(pool.map(lambda j: nshapes(X[k[j]:k[j+1]], seg, cur, *a), range(4*NT))); return np.concatenate([z[0] for z in r]), np.concatenate([z[1] for z in r])
FM = {'contract', 'reassoc', 'nsz', 'arcp'}
def sidepack(seg, cur, nc):
    """sides sorted by curve: ax ay bx by tx ty; first index of each curve"""
    l = np.hypot(seg[:, 2]-seg[:, 0], seg[:, 3]-seg[:, 1]); assert (np.diff(cur) >= 0).all(); return np.stack([seg[:, 0], seg[:, 1], seg[:, 2], seg[:, 3], (seg[:, 2]-seg[:, 0])/l, (seg[:, 3]-seg[:, 1])/l]), np.searchsorted(cur, np.arange(nc+1))
@njit(nogil=True, fastmath=FM, error_model='numpy')
def _w2(px, py, G, i0, i1, o):
    """sum of leanb._side over the sides of one curve, slopes up to the second only; written so that the machine does several sides at once"""
    A = B = C = D = E = F = 0.; nf = 0
    for e in range(i0, i1):
        tx = G[4, e]; ty = G[5, e]; X = px-G[0, e]; Y = py-G[1, e]; d = Y*tx-X*ty; t2 = X*tx+Y*ty; t1 = (px-G[2, e])*tx+(py-G[3, e])*ty; d2 = d*d
        far = (t1*t2 > 0) & (d2 < .0025*min(t1*t1, t2*t2)); nf += far; k = 0. if far else 1.; z = 1/(d+(1. if far else 0.)); z2 = z*z
        i2 = 1/(t2*t2+d2); r = math.sqrt(i2); j2 = 1/(t1*t1+d2); q = math.sqrt(j2); i3 = r*i2; j3 = q*j2; i5 = i3*i2; j5 = j3*j2; a = t2*r-t1*q; b = t2*i3-t1*j3; c = t2*i5-t1*j5
        ft = i3-j3; ftt = -3*c; fdt = -3*d*(i5-j5); f = k*a*z2; fd = -k*z*(2*a*z2+b); fdd = k*(6*a*z2*z2+3*b*z2+3*c)
        A += f; B += ft*tx-fd*ty; C += fd*tx+ft*ty; D += fdd*ty*ty-2*fdt*ty*tx+ftt*tx*tx; E += -fdd*ty*tx+fdt*(tx*tx-ty*ty)+ftt*tx*ty; F += fdd*tx*tx+2*fdt*tx*ty+ftt*ty*ty
    if nf:
        for e in range(i0, i1):
            tx = G[4, e]; ty = G[5, e]; X = px-G[0, e]; Y = py-G[1, e]; d = Y*tx-X*ty; t2 = X*tx+Y*ty; t1 = (px-G[2, e])*tx+(py-G[3, e])*ty; d2 = d*d
            if (t1*t2 > 0) & (d2 < .0025*min(t1*t1, t2*t2)):
                u, v = (t1, t2) if t1 > 0 else (-t2, -t1); c = 1.; f = fd = fdd = 0.; iu = 1/(u*u); iv = 1/(v*v); pu = iu; pv = iv; p0 = 1.; p1 = p2 = 0.   # d^(2k) and the two powers before it
                for k in range(8):
                    m = 2+2*k; z = c*(pu-pv)/m; g = 2*k; c *= -(1.5+k)/(k+1); f += z*p0
                    if k: fd += z*g*p1; fdd += z*g*(g-1)*p2
                    p2 = p0; p1 = p0*d; p0 *= d2; pu *= iu; pv *= iv
                A += f; B += -fd*ty; C += fd*tx; D += fdd*ty*ty; E += -fdd*ty*tx; F += fdd*tx*tx
    o[0] = A; o[1] = B; o[2] = C; o[3] = D; o[4] = E; o[5] = F
@njit(nogil=True)
def _velr(X, i0, i1, SG, S0, nc, Ls, D, ref, ox, oy, h, lx, ly, n1x, n1y, C, o, ok):
    nk = 3; nl = len(Ls); nb = nc-1; W = np.zeros((nc, 6)); d = np.zeros((nc, 6)); iv = np.zeros((nc, 3)); s = np.zeros((nc, 3)); m = np.zeros((3, 3)); m[0, 0] = 1; BX = np.zeros((2, 3)); BY = np.zeros((2, 3)); tot = n1x*n1y; G = np.zeros(3); B = np.zeros(3); K = np.zeros(3); V = np.zeros(3); Q = np.zeros((nl, 3))
    for i in range(i0, i1):
        x, y = X[i]
        if not ok[i]: continue
        for c in range(nc): _w2(x, y, SG, S0[c], S0[c+1], W[c])
        T0 = T1 = T2 = 0.
        for c in range(nc):
            a = W[c]; f = (a[0]/2)**-.5; g = -.5*f/a[0]; q = -1.5*g/a[0]; d[c, 0] = f; d[c, 1] = g*a[1]; d[c, 2] = g*a[2]; d[c, 3] = g*a[3]+q*a[1]*a[1]; d[c, 4] = g*a[4]+q*a[1]*a[2]; d[c, 5] = g*a[5]+q*a[2]*a[2]
            z = 1/f; iv[c, 0] = z; iv[c, 1] = -z*z*d[c, 1]; iv[c, 2] = -z*z*d[c, 2]; T0 += z; T1 += iv[c, 1]; T2 += iv[c, 2]
        l0 = 1/T0; l1 = -l0*l0*T1; l2 = -l0*l0*T2; G[:] = 0; u = v = 0.
        for c in range(nc):
            s[c, 0] = iv[c, 0]*l0; s[c, 1] = iv[c, 1]*l0+iv[c, 0]*l1; s[c, 2] = iv[c, 2]*l0+iv[c, 0]*l2
            for b in range(c): G[0] += 6*s[c, 0]*s[b, 0]; G[1] += 6*(s[c, 1]*s[b, 0]+s[c, 0]*s[b, 1]); G[2] += 6*(s[c, 2]*s[b, 0]+s[c, 0]*s[b, 2])
        G[1] = G[1]*l0+G[0]*l1; G[2] = G[2]*l0+G[0]*l2; G[0] *= l0
        for b in range(nb):
            q = s[b+1, 0]; H = q*q*(3-2*q); z = 6*q-6*q*q; hx = z*s[b+1, 1]; hy = z*s[b+1, 2]; X0 = x-ref[b, 0]; Y0 = y-ref[b, 1]; c0, c1, c2, c3 = C[3*b], C[3*b+1], C[3*b+2], C[3*nb+b]
            f = c0*Y0-c1*X0-.5*c2*(X0*X0+Y0*Y0)+c3; fx = -c1-c2*X0; fy = c0-c2*Y0; u += fy*H+f*hy; v -= fx*H+f*hx
        cx = int(math.floor((x-ox)/h)); cy = int(math.floor((y-oy)/h)); t = (x-ox)/h-cx; r = (y-oy)/h-cy
        BX[0, 0] = .5*(1-t)**2; BX[0, 1] = .5+t-t*t; BX[0, 2] = .5*t*t; BX[1, 0] = (t-1)/h; BX[1, 1] = (1-2*t)/h; BX[1, 2] = t/h
        BY[0, 0] = .5*(1-r)**2; BY[0, 1] = .5+r-r*r; BY[0, 2] = .5*r*r; BY[1, 0] = (r-1)/h; BY[1, 1] = (1-2*r)/h; BY[1, 2] = r/h; cx -= lx; cy -= ly; j = nc*nk
        for c in range(nc):
            e = d[c]; m[1, 0] = e[1]; m[1, 1] = e[3]; m[1, 2] = e[4]; m[2, 0] = e[2]; m[2, 1] = e[4]; m[2, 2] = e[5]; near = e[0] < D
            for k in range(3): B[k] = G[0]*s[c, k]+(G[k]*s[c, 0] if k else 0.)
            if near:
                q = 1-(e[0]/D)**2; z = -6*e[0]/D**2*q*q; q = q**3; p = s[c, 0]; V[0] = p**3*q; V[1] = 3*p*p*s[c, 1]*q+p**3*z*e[1]; V[2] = 3*p*p*s[c, 2]*q+p**3*z*e[2]
                for l in range(nl): z = e[0]/Ls[l]; g = e[0]+Ls[l]*math.expm1(-z); f = -math.expm1(-z); Q[l, 0] = V[0]*g; Q[l, 1] = V[1]*g+V[0]*f*e[1]; Q[l, 2] = V[2]*g+V[0]*f*e[2]
            for k in range(nk):
                for l in range(-1, nl if near else 0):
                    w0, w1, w2 = (B[0], B[1], B[2]) if l < 0 else (Q[l, 0], Q[l, 1], Q[l, 2]); K[0] = w0*m[k, 0]; K[1] = w1*m[k, 0]+w0*m[k, 1]; K[2] = w2*m[k, 0]+w0*m[k, 2]; js = c*nk+k if l < 0 else j+k*nl+l; a0 = a1 = a2 = 0.; b0 = 4*nb+js*tot
                    for p in range(3):
                        b1 = b0+(cx+p)*n1y+cy
                        for q in range(3): z = C[b1+q]; a0 += z*BX[0, p]*BY[0, q]; a1 += z*BX[1, p]*BY[0, q]; a2 += z*BX[0, p]*BY[1, q]
                    u += K[2]*a0+K[0]*a2; v -= K[1]*a0+K[0]*a1
            j += nk*nl
        o[i, 0] = u; o[i, 1] = v
@njit(nogil=True)
def _pull(X, i0, i1, SG, S0, nb, p, q, V, k0, room, own, U, M, J, ok, o):
    """pull.py, all but the last reading: o = rigid part (final for points in a body or outside), M = where to read, J = slope of M"""
    W = np.zeros(6); iv = np.zeros((nb+1, 3))
    for i in range(i0, i1):
        x, y = X[i]; ok[i] = False; o[i] = 0.; inr = _in1(x, y, room, 0, len(room)); hit = False
        for b in range(nb):
            co, si = math.cos(p[b, 2]), math.sin(p[b, 2]); xx, yy = x-p[b, 0], y-p[b, 1]
            if xx*xx+yy*yy <= own[b, 2] and _in1(x, y, U, int(own[b, 0]), int(own[b, 1])): o[i, 0] = V[b, 0]-V[b, 2]*yy; o[i, 1] = V[b, 1]+V[b, 2]*xx; hit = True
        if hit or not inr: continue
        T0 = T1 = T2 = 0.
        for c in range(nb+1):
            _w2(x, y, SG, S0[c], S0[c+1], W); f = (W[0]/2)**.5; g = .5*f/W[0]; iv[c, 0] = f; iv[c, 1] = g*W[1]; iv[c, 2] = g*W[2]; T0 += f; T1 += iv[c, 1]; T2 += iv[c, 2]
        l0 = 1/T0; l1 = -l0*l0*T1; l2 = -l0*l0*T2; M0, M1 = x, y; J00 = J11 = 1.; J01 = J10 = 0.; u = v = 0.
        for b in range(nb):
            s0 = iv[b+1, 0]*l0; s1 = iv[b+1, 1]*l0+iv[b+1, 0]*l1; s2 = iv[b+1, 2]*l0+iv[b+1, 0]*l2; h = s0*s0*(3-2*s0); z = 6*s0-6*s0*s0; hx = z*s1; hy = z*s2; yx, yy = x-p[b, 0], y-p[b, 1]; t = p[b, 2]-q[b, 2]; co, si = math.cos(t), math.sin(t); d0 = co*yx+si*yy+q[b, 0]-x; d1 = -si*yx+co*yy+q[b, 1]-y
            M0 += h*d0; M1 += h*d1; J00 += d0*hx+h*(co-1); J01 += d0*hy+h*si; J10 += d1*hx-h*si; J11 += d1*hy+h*(co-1)
            g = V[b, 0]*yy-V[b, 1]*yx-.5*V[b, 2]*(yx*yx+yy*yy)+k0[b]; u += h*(V[b, 0]-V[b, 2]*yy)+g*hy; v += h*(V[b, 1]+V[b, 2]*yx)-g*hx
        o[i, 0] = u; o[i, 1] = v; M[i, 0] = M0; M[i, 1] = M1; J[i, 0] = J00; J[i, 1] = J01; J[i, 2] = J10; J[i, 3] = J11; ok[i] = True
@njit(nogil=True)
def _in1(x, y, P, a, b):
    c = False
    for e in range(a, b):
        f = e+1 if e+1 < b else a
        if (P[e, 1] > y) != (P[f, 1] > y) and x < (P[f, 0]-P[e, 0])*(y-P[e, 1])/(P[f, 1]-P[e, 1])+P[e, 0]: c = not c
    return c
@njit(nogil=True)
def _join(i0, i1, w, J, ok, o):
    for i in range(i0, i1):
        if ok[i]: px = -w[i, 1]; py = w[i, 0]; o[i, 0] += J[i, 1]*px+J[i, 3]*py; o[i, 1] -= J[i, 0]*px+J[i, 2]*py
def pulled(S, C, q, sh):
    nb = S.nb; D = C.copy(); D[:4*nb] = 0; k0 = C[3*nb:4*nb].copy(); room = np.ascontiguousarray(S.P[0]); old = S.P[1:]
    def f(X, p, V):
        X = np.ascontiguousarray(X); n = len(X); p = np.ascontiguousarray(p, float); V = np.ascontiguousarray(V, float); c, s = np.cos(p[:, 2]), np.sin(p[:, 2]); P = [room]+[z@np.array([[c[b], s[b]], [-s[b], c[b]]])+p[b, :2] for b, z in enumerate(sh)]; seg, cur, _ = L.sides(P); SG, S0 = sidepack(seg, cur, nb+1); U = np.concatenate(P[1:]); own = np.array([[0, 0, (z**2).sum(1).max()*(1+1e-9)] for z in sh], float); m = np.r_[0, np.cumsum([len(z) for z in sh])]; own[:, 0] = m[:-1]; own[:, 1] = m[1:]
        M = np.empty((n, 2)); J = np.empty((n, 4)); ok = np.empty(n, np.bool_); o = np.empty((n, 2)); w = np.zeros((n, 2)); k = np.linspace(0, n, 8*NT+1).astype(int)
        def part(j):
            a, b = k[j], k[j+1]; _pull(X, a, b, SG, S0, nb, p, q, V, k0, room, own, U, M, J, ok, o); r = ok[a:b].copy()
            if r.any():
                Z = M[a:b]; r &= L.inpoly(np.where(r[:, None], Z, 0.), room)
                for z in old: r &= ~L.inpoly(np.where(r[:, None], Z, 1e9), z)
                full = np.zeros(n if False else b-a, np.bool_); full[:] = r; Zc = np.where(r[:, None], Z, 0.); ww = np.zeros((b-a, 2)); S.part(Zc, 0, b-a, D, ww, full); w[a:b] = ww
            _join(a, b, w, J, ok, o)
        list(pool.map(part, range(8*NT))); return o
    return f
@njit(nogil=True, fastmath=FM, error_model='numpy')
def _w3(px, py, G, i0, i1, o):
    """as _w2 with the third slopes; the few sides whose line passes near the point go through leanb's own series"""
    A = B = C = D = E = F = a3 = b3 = c3 = d3 = 0.; nf = 0
    for e in range(i0, i1):
        tx = G[4, e]; ty = G[5, e]; X = px-G[0, e]; Y = py-G[1, e]; d = Y*tx-X*ty; t2 = X*tx+Y*ty; t1 = (px-G[2, e])*tx+(py-G[3, e])*ty; d2 = d*d
        far = (t1*t2 > 0) & (d2 < .0025*min(t1*t1, t2*t2)); nf += far; k = 0. if far else 1.; z = 1/(d+(1. if far else 0.)); z2 = z*z
        i2 = 1/(t2*t2+d2); r = math.sqrt(i2); j2 = 1/(t1*t1+d2); q = math.sqrt(j2); i3 = r*i2; j3 = q*j2; i5 = i3*i2; j5 = j3*j2; i7 = i5*i2; j7 = j5*j2; a = t2*r-t1*q; b = t2*i3-t1*j3; c = t2*i5-t1*j5; g = t2*i7-t1*j7
        ft = k*(i3-j3); ftt = -3*k*c; fdt = -3*d*k*(i5-j5); fttt = k*(15*(t2*t2*i7-t1*t1*j7)-3*(i5-j5)); ftdd = k*(15*d2*(i7-j7)-3*(i5-j5)); fttd = 15*k*d*g; f = k*a*z2; fd = -k*z*(2*a*z2+b); fdd = k*(6*a*z2*z2+3*b*z2+3*c); f3 = -k*(24*a*z2*z2*z+12*b*z2*z+9*c*z+15*d*g); nx = -ty; ny = tx
        A += f; B += fd*nx+ft*tx; C += fd*ny+ft*ty; D += fdd*nx*nx+2*fdt*nx*tx+ftt*tx*tx; E += fdd*nx*ny+fdt*(nx*ty+ny*tx)+ftt*tx*ty; F += fdd*ny*ny+2*fdt*ny*ty+ftt*ty*ty
        a3 += f3*nx*nx*nx+3*ftdd*nx*nx*tx+3*fttd*nx*tx*tx+fttt*tx*tx*tx; d3 += f3*ny*ny*ny+3*ftdd*ny*ny*ty+3*fttd*ny*ty*ty+fttt*ty*ty*ty
        b3 += f3*nx*nx*ny+ftdd*(nx*nx*ty+2*nx*ny*tx)+fttd*(tx*tx*ny+2*tx*ty*nx)+fttt*tx*tx*ty; c3 += f3*nx*ny*ny+ftdd*(ny*ny*tx+2*nx*ny*ty)+fttd*(ty*ty*nx+2*tx*ty*ny)+fttt*tx*ty*ty
    o[0] = A; o[1] = B; o[2] = C; o[3] = D; o[4] = E; o[5] = F; o[6] = a3; o[7] = b3; o[8] = c3; o[9] = d3
    if nf:
        for e in range(i0, i1):
            tx = G[4, e]; ty = G[5, e]; X = px-G[0, e]; Y = py-G[1, e]; d = Y*tx-X*ty; t2 = X*tx+Y*ty; t1 = (px-G[2, e])*tx+(py-G[3, e])*ty
            if (t1*t2 > 0) & (d*d < .0025*min(t1*t1, t2*t2)): L._side(px, py, G[0, e], G[1, e], G[2, e], G[3, e], o)
_src = inspect.getsource(L.shapes.py_func); _src = _src[_src.index('def shapes'):].replace('def shapes(X, seg, cur,', 'def _nsh(X, SG, S0,'); _o = 'for e in range(len(seg)): _side(X[i, 0], X[i, 1], seg[e, 0], seg[e, 1], seg[e, 2], seg[e, 3], W[cur[e]])'; assert _o in _src
_ns = dict(vars(L), _w3=_w3); exec(_src.replace(_o, 'for c in range(nc): _w3(X[i, 0], X[i, 1], SG, S0[c], S0[c+1], W[c])'), _ns); _nsh = njit(nogil=True)(_ns['_nsh'])
def nshapes(X, seg, cur, nc, *a): return _nsh(X, *sidepack(seg, cur, nc), nc, *a)
@njit(nogil=True)
def _put(ab, ix, B):
    for a in range(len(ix)):
        i = ix[a]
        if i < 0: continue
        for b in range(len(ix)):
            j = ix[b]
            if 0 <= j <= i: ab[j, i-j] += B[a, b]
class Mat:
    def __init__(s, N, bl): s.N, s.bl = N, bl
    def __matmul__(s, x):
        o = np.zeros_like(x)
        for ix, B in s.bl: o[ix] += B@x[ix]
        return o
class Space:
    index = Old.index; rows = Old.rows
    def __init__(s, P, ref, off=(0., 0.), h=1., a=0., nq=12, w=None, Ls=None, reach=2., small=.05, ridge=1e-13, fac=1.):
        s.P = [np.array(q, float) for q in P]; s.ref = np.array(ref, float).reshape(-1, 2); s.off = np.array(off, float); s.h, s.a, s.nk, s.D = h, a, 3, reach*h; s.Ls = L.lengths(h, a) if Ls is None else np.array(Ls, float); s.nb = nb = len(P)-1; s.seg, s.cur, s.sgn = L.sides(s.P); s.gs = 1; s.ct = 0
        lo = np.min(np.concatenate(s.P), 0); hi = np.max(np.concatenate(s.P), 0); s.lo = np.floor((lo-s.off)/h).astype(int); s.n1 = np.floor((hi-s.off)/h).astype(int)-s.lo+3; nk = 3; s.ns = (nb+1)*nk*(1+len(s.Ls)); tot = s.n1[0]*s.n1[1]; s.N = 4*nb+s.ns*tot
        X, W, I = L.quad(s.P, s.off, h, s.Ls.min() if len(s.Ls) else h/16, nq, small, fac); s.npt = len(W); s.pts = (X, W); z = w(X) if a and w is not None else None
        def cell(g):
            ij = I[g[0]]; K = M = 0.; r = 0.; c0 = 0.; ix = s.index(ij); parts = []
            for u in range(0, len(g), 2000):
                q = g[u:u+2000]; v = np.sqrt(W[q]); H, S = nshapes(X[q], s.seg, s.cur, nb+1, nk, s.Ls, s.D, 1, 0); T = ntable(X[q], H, S, s.ref, None, *(s.off+h*ij), h, True); vv = np.r_[v, v][:, None]; parts.append((np.concatenate([T[2], T[3]])*vv, np.concatenate([T[0], T[1]])*vv, None if z is None else np.r_[z[q, 0]*v, z[q, 1]*v]))
            k = np.zeros(len(ix), bool)
            for A, B, _ in parts: k |= (A != 0).any(0) | (B != 0).any(0)
            for A, B, y in parts:
                A = A[:, k]; K = K+A.T@A
                if a:
                    B = B[:, k]; M = M+B.T@B
                    if y is not None: r = r+a*(y@B); c0 += .5*a*float(y@y)
            return ix[k], K, M, r, c0
        R = list(pool.map(cell, L.groups(I), chunksize=8)); s.K = Mat(s.N, [(r[0], r[1]) for r in R]); s.M = Mat(s.N, [(r[0], a*r[2]) for r in R]) if a else None; s.r = np.zeros(s.N); s.c0 = sum(r[4] for r in R)
        if a and z is not None:
            for r in R: s.r[r[0]] += r[3]
        d = np.zeros(s.N)
        for ix, K, M, _, _ in R: d[ix] += np.diag(K)+(a*np.diag(M) if a else 0)
        s.i = i = np.flatnonzero(d > 1e-22*d.max()); s.q = 1/np.sqrt(d[i]); n = 3*nb; assert (i[:n+nb] == np.arange(n+nb)).all(); s.n = len(i)-n; m = np.r_[np.zeros(4*nb, int), 1+np.repeat(np.arange(s.ns), tot)]; top = np.zeros(s.ns+1); np.maximum.at(top, m, d); top[0] = 0; s.rg = (ridge*np.maximum(1, top[m[i]]*s.q**2))[n:]
        b4 = 4*nb; s.b4 = b4; j = i[b4:]-b4; pl = j % tot; o = np.lexsort((j//tot, pl)); s.o = o; pos = np.empty(len(o), int); pos[o] = np.arange(len(o)); g2 = -np.ones(s.N, int); g2[i[b4:]] = pos; qg = np.zeros(s.N); qg[i] = s.q; R2 = [(r[0], r[1]+(a*r[2] if a else 0)) for r in R]; bw = max(int(np.ptp(t[t >= 0])) for t in (g2[r[0]] for r in R2) if (t >= 0).any()); s.bw = bw
        ab = np.zeros((len(o), bw+1)); s.E = np.zeros((s.N, b4))
        for ix, B in R2: y = qg[ix]; B = B*y*y[:, None]; assert (ix[:b4] == np.arange(b4)).all(); s.E[ix] += B[:, :b4]; _put(ab, g2[ix], B)
        ab[:, 0] += s.rg[nb:][o]; s.ch = sl.cholesky_banded(ab.T, lower=True, overwrite_ab=True, check_finite=False); s.Eo = s.E[i[b4:]][o]; s.E4 = s.E[:b4]
        s.Z = sl.cho_solve_banded((s.ch, True), s.Eo[:, n:], check_finite=False); s.Sc = s.E4[n:, n:]+np.diag(s.rg[:nb])-s.Eo[:, n:].T@s.Z
    def solve(s, U, load=0.):
        n = 3*s.nb; b4 = s.b4; U = np.asarray(U, float).reshape(n, -1); r = (s.r[s.i]*s.q)[:, None]*load; m = U.shape[1]; r = np.broadcast_to(r, (len(s.i), m)); zn = U/s.q[:n, None]; bc = r[n:b4]-s.E4[n:, :n]@zn; bo = r[b4:][s.o]-s.Eo[:, :n]@zn
        y = sl.cho_solve_banded((s.ch, True), bo, check_finite=False); c = np.linalg.solve(s.Sc, bc-s.Eo[:, n:].T@y); y = y-s.Z@c; F = (s.E4[:n, :n]@zn+s.E4[:n, n:]@c+s.Eo[:, :n].T@y-r[:n])/s.q[:n, None]
        z = np.zeros((len(s.i), m)); z[:n] = zn; z[n:b4] = c; t = np.empty_like(y); t[s.o] = y; z[b4:] = t; C = np.zeros((s.N, m)); C[s.i] = z*s.q[:, None]; return C, F
    def R(s): return s.solve(np.eye(3*s.nb))[1]
    def part(s, X, a, b, C, o, ok):
        if not hasattr(s, 'SG'): s.SG, s.S0 = sidepack(s.seg, s.cur, s.nb+1)
        _velr(X, a, b, s.SG, s.S0, s.nb+1, s.Ls, s.D, s.ref, s.off[0], s.off[1], s.h, s.lo[0], s.lo[1], s.n1[0], s.n1[1], C, o, ok)
    def vel(s, X, C):
        X = np.ascontiguousarray(X); n = len(X); o = np.zeros((n, 2)); C = np.ascontiguousarray(C); k = np.linspace(0, n, 8*NT+1).astype(int) if n > 500 else [0, n]; ok = np.ones(n, np.bool_); s.part(X, 0, 0, C, o, ok)
        list(pool.map(lambda j: s.part(X, k[j], k[j+1], C, o, ok), range(len(k)-1))); return o
L.Space = Space; L.shapes = shapes; L.inpoly = inpoly
import pull; pull.pulled = pulled      # rul.py takes it from there
def after(out):
    """at the end of a run: does the flow slip on the body, does volume cross a section, what does a circle round the body say"""
    import json
    S = LAST[-1]; r = json.load(open(out)); U = np.array(r['rows'][-1]['U']).ravel(); C = S.x@U+S.y; P = S.P[1]; c = S.ref[0]; Q = np.concatenate([P+(np.roll(P, -1, 0)-P)*t for t in (.25, .5, .75)]); Q = c+(Q-c)*(1+1e-6); u = S.vel(Q, C); V = np.stack([U[0]-U[2]*(Q[:, 1]-c[1]), U[1]+U[2]*(Q[:, 0]-c[0])], 1); lo, hi = S.P[0].min(0), S.P[0].max(0); f = []
    g, w = np.polynomial.legendre.leggauss(12); e = np.linspace(lo[1], hi[1], 161); y = (e[:-1, None]+(e[1:, None]-e[:-1, None])*(g+1)/2).ravel(); w = np.tile(w/2*(e[1]-e[0]), 160)
    for x in np.linspace(c[0]-12, c[0]+12, 9):
        if lo[0]+.5 < x < hi[0]-.5: X = np.stack([x+0*y, y], 1); m = L.inpoly(X, P); v = S.vel(np.where(m[:, None], lo+.5, X), C)[:, 0]; v[m] = U[0]-U[2]*(y[m]-c[1]); f.append([float(x), float(w@v), float(w@abs(v))])
    r['slip'] = float(np.abs(u-V).max()); r['through'] = f; json.dump(r, open(out, 'w')); print('slip', r['slip'], 'volume through sections (net, sum of sizes)', np.round(f, 9).tolist())
LAST = [None]; _sv = Space.solve
def _solve(s, U, load=0.):
    C, F = _sv(s, U, load)
    if load: s.y = C[:, 0]
    elif C.shape[1] == 3*s.nb: s.x = C; LAST[0] = s
    return C, F
Space.solve = _solve
if __name__ == '__main__':
    import sys, rul; os.makedirs(os.path.dirname(sys.argv[1]) or '.', exist_ok=True); kw = dict(z.split('=') for z in sys.argv[2:]); sc = rul.Z.scene(kw['scene'], float(kw['rho'])); kw['rho'] = repr(sc['rho']); print('density', kw['rho'], flush=True); rul.run(sys.argv[1], kw); after(sys.argv[1])
