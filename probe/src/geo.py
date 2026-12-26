"""Shapes, their surface integral, and cut-cell quadrature (plane). Closed forms only."""
import numpy as np, numba as nb
from scipy.special import ellipk, ellipe, ellipkm1

class Disc:
    """solid disc (outer=False) or the round container (outer=True)"""
    def __init__(s, c, a, outer=False, rid=None, cen=None): s.open = (); s.rid = rid; s.cen = np.array(c if cen is None else cen, float); s.c = np.array(c, float); s.a = float(a); s.outer = outer; s.t = float(a)
    def dist(s, X):
        d = np.hypot(X[:, 0]-s.c[0], X[:, 1]-s.c[1])-s.a
        return -d if s.outer else d
    def phi(s, X):
        D = X-s.c; R = np.hypot(D[:, 0], D[:, 1]); a = s.a
        if s.outer:
            r = np.maximum(R, 1e-300); q = (a-R)*(a+R); m = (R/a)**2
            E = ellipe(m); K = ellipkm1(np.maximum(q/a**2, 1e-300))
            Ep = np.where(m < 1e-6, -np.pi/8*(1+3*m/8), (E-K)/np.where(m < 1e-6, 1, 2*m))
            P = 2*a*E/q; dP = 2*a*(Ep*2*R/a**2/q+2*R*E/q**2)
        else:
            r = np.maximum(R, a*(1+1e-15)); q = np.maximum((r-a)*(r+a), 1e-300); m = (a/r)**2; m1 = q/r**2
            K = ellipkm1(m1); E = ellipe(m)
            ser = m*np.pi/4*(1+m/8+3*m**2/64+25*m**3/1024+245*m**4/16384)
            G = np.where(m < 5e-3, ser, E-m1*K)
            P = 2*r*G/q; dP = 2*G/q-4*r*r*G/q**2-2*K*a**2/r**2/q
        return P, (dP/np.maximum(R, 1e-300))[:, None]*D

class Poly:
    """convex polygon, corners anticlockwise; outer=True: the fluid is inside"""
    def __init__(s, V, outer=False, t=None, open=(), rid=None, cen=None):
        s.open = tuple(open); s.rid = rid
        if cen is not None: s.cen = np.array(cen, float)
        s.V = np.array(V, float); s.outer = outer; s.c = s.V.mean(0)
        W = np.roll(s.V, -1, 0); T = W-s.V; L = np.hypot(T[:, 0], T[:, 1]); s.T = T/L[:, None]; s.L = L
        s.N = np.stack([s.T[:, 1], -s.T[:, 0]], 1)*(-1 if outer else 1)
        s.t = float(t if t else min((np.abs((s.V-P)@N)).max() for P, N in zip(s.V, s.N)))
    def dist(s, X):
        d = np.full(len(X), np.inf)
        for P, T, L in zip(s.V, s.T, s.L):
            u = np.clip((X-P)@T, 0, L); d = np.minimum(d, np.hypot(*(X-P-u[:, None]*T).T))
        return d
    def phi(s, X):
        E = np.array([[*V, *T, *N, L] for e, (V, T, L, N) in enumerate(zip(s.V, s.T, s.L, s.N)) if e not in s.open]); return phis(np.ascontiguousarray(X), E)
@nb.njit(cache=True)
def phis(X, E):
    """sum over sides of the integral of distance across / distance cubed, halved; and its slope"""
    n = len(X); P = np.zeros(n); G = np.zeros((n, 2))
    for q in range(len(E)):
        vx, vy, tx, ty, nx, ny, L = E[q]
        for i in range(n):
            x, y = X[i, 0]-vx, X[i, 1]-vy; d = x*nx+y*ny; s0 = -(x*tx+y*ty); s1 = s0+L
            if abs(d) < 1e-150 and s0*s1 <= 0: P[i] += 1e14; continue               # on the side itself
            r0 = max(np.hypot(s0, d), 1e-300); r1 = max(np.hypot(s1, d), 1e-300); c0 = s0/r0; c1 = s1/r1
            J = (s1-s0)*(s1+s0)/(r1**2*r0**2*(c1+c0)) if s0*s1 > 0 else (c1-c0)/max(d*d, 1e-300)
            a = .5*(-J-(s1/r1**3-s0/r0**3)); b = .5*d*(1/r1**3-1/r0**3); P[i] += .5*d*J; G[i, 0] += a*nx-b*tx; G[i, 1] += a*ny-b*ty
    return P, G

def box(c, lx, ly, ang=0., outer=False):
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    return Poly(np.array([[-lx, -ly], [lx, -ly], [lx, ly], [-lx, ly]])/2@R.T+np.array(c), outer, min(lx, ly))

def pack(bodies):
    C = []; Ed = []; k = 0
    for i, b in enumerate(bodies):
        if isinstance(b, Disc): C.append([*b.c, b.a, b.outer, i])
        else:
            for V, T, L, N in zip(b.V, b.T, b.L, b.N): Ed.append([*V, *(V+T*L), *N, b.t, b.outer, i])
    return np.array(C, float).reshape(-1, 5), np.array(Ed, float).reshape(-1, 9)

@nb.njit(cache=True)
def solid(x, y, C, E, nb_):
    """index of the solid that holds the point, or -1"""
    for q in range(len(C)):
        r = np.hypot(x-C[q, 0], y-C[q, 1])
        if (r > C[q, 2]) == (C[q, 3] > .5): return int(C[q, 4])
    q = 0
    while q < len(E):
        b = E[q, 8]; o = E[q, 7] > .5; ins = True
        while q < len(E) and E[q, 8] == b:
            v = (x-E[q, 0])*E[q, 4]+(y-E[q, 1])*E[q, 5]
            if o: v = -v
            if v > 0: ins = False
            q += 1
        if ins != o: return int(b)
    return -1

@nb.njit(cache=True)
def nearc(C, x, y, s):
    k = np.zeros(len(C), np.bool_)
    for q in range(len(C)): k[q] = abs(np.hypot(x-C[q, 0], y-C[q, 1])-C[q, 2]) < 1.5*s
    return C[k]
@nb.njit(cache=True)
def neare(E, x, y, s):
    k = np.zeros(len(E), np.bool_)
    for q in range(len(E)): k[q] = min(E[q, 0], E[q, 2]) < x+1.5*s and max(E[q, 0], E[q, 2]) > x-1.5*s and min(E[q, 1], E[q, 3]) < y+1.5*s and max(E[q, 1], E[q, 3]) > y-1.5*s
    return E[k]

@nb.njit(cache=True)
def quad(B, sw, C, E, C2, E2, g, gw):
    """points of boxes B (x, y, size, leaf); sw: which way the lines run. C2, E2: further outlines to cut along (old bodies)."""
    out = np.empty((4096, 4)); n = 0; ng = len(g); xs = np.empty(20000); ys = np.empty(20000)
    for ib in range(len(B)):
        x0, y0, s = B[ib, 0], B[ib, 1], B[ib, 2]; f = sw[ib]
        cx, cy = x0+s/2, y0+s/2; Cn = nearc(C, cx, cy, s); C2n = nearc(C2, cx, cy, s); En = neare(E, cx, cy, s); E2n = neare(E2, cx, cy, s)
        u0, v0 = (y0, x0) if f else (x0, y0)
        k = 2; xs[0] = u0; xs[1] = u0+s
        for CC in (Cn, C2n):
            for q in range(len(CC)):
                cu, cv = (CC[q, 1], CC[q, 0]) if f else (CC[q, 0], CC[q, 1]); a = CC[q, 2]
                for z in (cu-a, cu+a): xs[k] = z; k += 1
                for yy in (v0, v0+s):
                    h = a*a-(yy-cv)**2
                    if h > 0:
                        xs[k] = cu-np.sqrt(h); xs[k+1] = cu+np.sqrt(h); k += 2
        for EE in (En, E2n):
            for q in range(len(EE)):
                a0, b0, a1, b1 = (EE[q, 1], EE[q, 0], EE[q, 3], EE[q, 2]) if f else (EE[q, 0], EE[q, 1], EE[q, 2], EE[q, 3])
                xs[k] = a0; k += 1
                for yy in (v0, v0+s):
                    if (b0-yy)*(b1-yy) < 0: xs[k] = a0+(a1-a0)*(yy-b0)/(b1-b0); k += 1
                t = .25*EE[q, 6]
                if abs(a0-u0-.5*s) < 1.5*s+t and abs(b0-v0-.5*s) < 1.5*s+t:
                    z = t/8
                    while z < s*2:
                        xs[k] = a0-z; xs[k+1] = a0+z; k += 2; z *= 4
        X = np.sort(xs[:k])
        for i in range(k-1):
            p, r = max(X[i], u0), min(X[i+1], u0+s)
            if r-p <= 1e-13*s: continue
            tang = False
            for CC in (Cn, C2n):
                for q in range(len(CC)):
                    cu = CC[q, 1] if f else CC[q, 0]
                    for z in (cu-CC[q, 2], cu+CC[q, 2]):
                        if abs(p-z) < 1e-12 or abs(r-z) < 1e-12: tang = True
            for ig in range(ng):
                e = g[ig]; wu = (r-p)*gw[ig]
                if tang: wu *= 6*e*(1-e); e = e*e*(3-2*e)
                u = p+(r-p)*e
                m = 2; ys[0] = v0; ys[1] = v0+s
                for CC in (Cn, C2n):
                    for q in range(len(CC)):
                        cu, cv = (CC[q, 1], CC[q, 0]) if f else (CC[q, 0], CC[q, 1]); h = CC[q, 2]**2-(u-cu)**2
                        if h > 0: ys[m] = cv-np.sqrt(h); ys[m+1] = cv+np.sqrt(h); m += 2
                for EE in (En, E2n):
                    for q in range(len(EE)):
                        a0, b0, a1, b1 = (EE[q, 1], EE[q, 0], EE[q, 3], EE[q, 2]) if f else (EE[q, 0], EE[q, 1], EE[q, 2], EE[q, 3])
                        if (a0-u)*(a1-u) < 0:
                            yc = b0+(b1-b0)*(u-a0)/(a1-a0); ys[m] = yc; m += 1
                            z = EE[q, 6]*.5
                            while z < 2*s:
                                ys[m] = yc-z; ys[m+1] = yc+z; m += 2; z *= 3
                Y = np.sort(ys[:m])
                for j in range(m-1):
                    c, d = max(Y[j], v0), min(Y[j+1], v0+s)
                    if d-c <= 1e-14*s: continue
                    mid = .5*(c+d)
                    if (solid(mid, u, C, E, 0) if f else solid(u, mid, C, E, 0)) >= 0: continue
                    if n+ng > len(out):
                        o2 = np.empty((2*len(out), 4)); o2[:n] = out[:n]; out = o2
                    for jg in range(ng):
                        v = c+(d-c)*g[jg]
                        out[n, 0], out[n, 1] = (v, u) if f else (u, v)
                        out[n, 2] = wu*(d-c)*gw[jg]; out[n, 3] = B[ib, 3]; n += 1
    return out[:n].copy()
