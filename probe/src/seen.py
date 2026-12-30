"""seen.py: two mean distances to an outline and the "seen bend" length made from them (plane). numpy and numba only.
d  = (1/2 integral ds / r^3)^(-1/2)   (the forms' own)      d' = pi / integral ds / r^2
Both are the true height over a flat face at every height. ell = d / (2 |grad d' - grad d|): endless over a flat face, the radius on a ball, (way to the edge) x (a function of the angle) at an edge.
Jets are (6, n): f, x, y, xx, xy, yy."""
import math, numba as nb, numpy as np
def jmul(a, b):
    f, x, y, xx, xy, yy = a; g, u, v, uu, uv, vv = b; return np.stack([f*g, x*g+f*u, y*g+f*v, xx*g+2*x*u+f*uu, xy*g+x*v+y*u+f*uv, yy*g+2*y*v+f*vv])
def jfun(a, f, f1, f2): return np.stack([f, f1*a[1], f1*a[2], f2*a[1]**2+f1*a[3], f2*a[1]*a[2]+f1*a[4], f2*a[2]**2+f1*a[5]])
@nb.njit(cache=True)
def mean_(X, P, I, p):
    """I += integral over the outline of ds / r^p, with first and second slopes; p = 2 or 3"""
    n = len(P)
    for k in range(n):
        ax, ay = P[k]; bx, by = P[(k+1) % n]; L = math.hypot(bx-ax, by-ay); t0, t1 = (bx-ax)/L, (by-ay)/L; m0, m1 = -t1, t0
        for i in range(len(X)):
            y0, y1 = X[i, 0]-ax, X[i, 1]-ay; q = y0*m0+y1*m1; v1 = -(y0*t0+y1*t1); v2 = v1+L
            if abs(q) < 1e-14*L: q = 1e-14*L
            r1, r2 = math.sqrt(v1*v1+q*q), math.sqrt(v2*v2+q*q); a, b = r1**-p, r2**-p; a2, b2 = a/(r1*r1), b/(r2*r2); same = v1*v2 > 0; lo = min(abs(v1), abs(v2))
            if same and abs(q) < 1e-3*lo:          # beyond the end of the side, nearly in line with it: series in q
                sg = 1. if v1 > 0 else -1.; A = sg*(abs(v1)**(1-p)-abs(v2)**(1-p))/(p-1); B = sg*(abs(v1)**(-1-p)-abs(v2)**(-1-p))/(p+1); G, Gn, Gnn = A-.5*p*q*q*B, -p*q*B, -p*B
            else:
                if p == 3: G = (v2*v2-v1*v1)/(r1*r1*r2*r2*(v1/r1+v2/r2)) if same else (v2/r2-v1/r1)/(q*q)
                else: G = math.atan2(abs(q)*(v2-v1), v1*v2+q*q)/abs(q)
                Gn = ((1-p)*G-v2*b+v1*a)/q; Gnn = (-p*Gn+p*q*(v2*b2-v1*a2))/q
            Gt, Gtt, Gtn = a-b, p*v1*a2-p*v2*b2, -p*q*(a2-b2)
            I[0, i] += G; I[1, i] += Gt*t0+Gn*m0; I[2, i] += Gt*t1+Gn*m1; I[3, i] += Gtt*t0*t0+2*Gtn*t0*m0+Gnn*m0*m0; I[4, i] += Gtt*t0*t1+Gtn*(t0*m1+t1*m0)+Gnn*m0*m1; I[5, i] += Gtt*t1*t1+2*Gtn*t1*m1+Gnn*m1*m1
def way(X, P, p=3):
    """mean distance of power p (3: the forms' own; 2: its partner), jets"""
    I = np.zeros((6, len(X))); mean_(np.ascontiguousarray(X, float), np.ascontiguousarray(P, float), I, p)
    if p == 3: k = 2**.5; return jfun(I, k*I[0]**-.5, -.5*k*I[0]**-1.5, .75*k*I[0]**-2.5)
    return jfun(I, math.pi/I[0], -math.pi/I[0]**2, 2*math.pi/I[0]**3)
MODE = 1                                           # 1: slopes only; 2: slopes and value of (d' - d)
def bend(X, P, eps=1e-3):
    """jets of d, of d', and of z = log2(1 / ell) = log2(2 |grad d' - grad d| / d). The third slopes of the distances come from differences of the exact second slopes over eps x d."""
    X = np.asarray(X, float); n = len(X); d, e = way(X, P, 3), way(X, P, 2); h = eps*np.abs(d[0]); g = e-d
    def at(dx, dy): Y = X+np.stack([dx*h, dy*h], 1); return way(Y, P, 2)-way(Y, P, 3)
    xp, xm, yp, ym = at(1, 0), at(-1, 0), at(0, 1), at(0, -1); D = lambda a, b, i: (a[i]-b[i])/(2*h)
    gx = np.stack([g[1], g[3], g[4], D(xp, xm, 3), .5*(D(xp, xm, 4)+D(yp, ym, 3)), D(yp, ym, 4)])     # jet of the x slope of (d' - d)
    gy = np.stack([g[2], g[4], g[5], D(xp, xm, 4), .5*(D(xp, xm, 5)+D(yp, ym, 4)), D(yp, ym, 5)])
    N = jmul(gx, gx)+jmul(gy, gy)
    if MODE == 2: t = jmul(g, jfun(d, 1/d[0], -1/d[0]**2, 2/d[0]**3)); N = (N+jmul(t, t))*.8
    ok = N[0] > 1e-24; N[:, ~ok] = 0; N[0, ~ok] = 1e-24
    z = jfun(N, .5*np.log2(4*N[0]), .5/(N[0]*math.log(2)), -.5/(N[0]**2*math.log(2)))-jfun(d, np.log2(d[0]), 1/(d[0]*math.log(2)), -1/(d[0]**2*math.log(2)))
    return d, e, z
def fade(j):                                       # the forms' one fade 3t^2 - 2t^3 of a jet, 0 below 0 and 1 above 1
    t = np.clip(j[0], 0, 1); o = jfun(j, t*t*(3-2*t), 6*t*(1-t), 6-12*t); o[1:, (j[0] <= 0) | (j[0] >= 1)] = 0; return o
