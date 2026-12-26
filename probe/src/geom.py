"""Convex pieces and Gauss points of the fluid, and the smooth distance to a closed polygon. Second code, written from the method page only."""
import numpy as np, numba as nb
G14, W14 = np.polynomial.legendre.leggauss(14)


# ---- distance: T = S/pi + 3V/8, Taylor coefficients to degree 3, order [00,10,01,20,11,02,30,21,12,03] ----
@nb.njit(cache=True)
def _I(t1, t2, y, I, g, w):
    """I[n] = int_t1^t2 (t^2+y^2)^(-n/2) dt, n = 4..11"""
    if t1*t2 > 0 and abs(y) < min(abs(t1), abs(t2)):
        p, q = (t1, t2) if t1 > 0 else (-t2, -t1); a, b = 1/q, 1/p; I[:] = 0
        for k in range(len(g)):
            v = (a+b)/2+(b-a)/2*g[k]; z = w[k]*(b-a)/2; r = 1/np.sqrt(1+y*y*v*v); f = z*v*v*r**4
            for n in range(4, 12): I[n] += f; f *= v*r
        return
    y2 = y*y; r1 = np.sqrt(t1*t1+y2); r2 = np.sqrt(t2*t2+y2)
    I[2] = (np.arctan(t2/y)-np.arctan(t1/y))/y; I[3] = (t2/r2-t1/r1)/y2
    for n in range(2, 10): I[n+2] = (t2/r2**n-t1/r1**n)/(n*y2)+(n-1)/(n*y2)*I[n]


@nb.njit(cache=True)
def curve(X, A, B, g, w):
    """polygon sides A -> B, solid on the right-hand side of the normal n = (ty, -tx) turned out: n points into the fluid"""
    N = len(X); O = np.zeros((10, N)); I = np.zeros(12); c = np.zeros(10); pi = np.pi
    for j in range(len(A)):
        L = np.hypot(B[j, 0]-A[j, 0], B[j, 1]-A[j, 1]); tx = (B[j, 0]-A[j, 0])/L; ty = (B[j, 1]-A[j, 1])/L; nx = ty; ny = -tx
        for i in range(N):
            dx = X[i, 0]-A[j, 0]; dy = X[i, 1]-A[j, 1]; s = dx*tx+dy*ty; y = dx*nx+dy*ny; t1 = -s; t2 = L-s; _I(t1, t2, y, I, g, w); y2 = y*y
            u = 1/pi; v = .375
            c[0] = u*I[4]+v*y*I[5]
            c[2] = u*(-4*y*I[6])+v*(I[5]-5*y2*I[7])
            c[5] = (u*(-4*I[6]+24*y2*I[8])+v*(-15*y*I[7]+35*y2*y*I[9]))/2
            c[9] = (u*(72*y*I[8]-192*y2*y*I[10])+v*(-15*I[7]+210*y2*I[9]-315*y2*y2*I[11]))/6
            c[1] = 0; c[3] = 0; c[4] = 0; c[6] = 0; c[7] = 0; c[8] = 0
            for e in range(2):
                t = t2 if e == 0 else t1; z = 1. if e == 0 else -1.; q = 1/(t*t+y2); r = np.sqrt(q); r4 = q*q; r5 = r4*r; r6 = r4*q; r7 = r5*q; r8 = r6*q; r9 = r7*q
                c[1] -= z*(u*r4+v*y*r5)
                c[3] += z*(u*(-4*t*r6)+v*(-5*t*y*r7))/2
                c[4] -= z*(u*(-4*y*r6)+v*(r5-5*y2*r7))
                c[6] -= z*(u*(-4*r6+24*t*t*r8)+v*y*(-5*r7+35*t*t*r9))/6
                c[7] += z*(u*24*t*y*r8+v*(-5*t*r7+35*t*y2*r9))/2
                c[8] -= z*(u*(-4*r6+24*y2*r8)+v*(-15*y*r7+35*y2*y*r9))/2
            # s = tx X + ty Y, y = nx X + ny Y
            O[0, i] += c[0]; O[1, i] += c[1]*tx+c[2]*nx; O[2, i] += c[1]*ty+c[2]*ny
            O[3, i] += c[3]*tx*tx+c[4]*tx*nx+c[5]*nx*nx; O[4, i] += 2*c[3]*tx*ty+c[4]*(tx*ny+ty*nx)+2*c[5]*nx*ny; O[5, i] += c[3]*ty*ty+c[4]*ty*ny+c[5]*ny*ny
            O[6, i] += c[6]*tx**3+c[7]*tx*tx*nx+c[8]*tx*nx*nx+c[9]*nx**3
            O[7, i] += 3*c[6]*tx*tx*ty+c[7]*(tx*tx*ny+2*tx*ty*nx)+c[8]*(ty*nx*nx+2*tx*nx*ny)+3*c[9]*nx*nx*ny
            O[8, i] += 3*c[6]*tx*ty*ty+c[7]*(ty*ty*nx+2*tx*ty*ny)+c[8]*(tx*ny*ny+2*ty*nx*ny)+3*c[9]*nx*ny*ny
            O[9, i] += c[6]*ty**3+c[7]*ty*ty*ny+c[8]*ty*ny*ny+c[9]*ny**3
    return O


# ---- polygons ----
def clip(p, a, n):
    """part of convex polygon p with (x-a).n >= 0"""
    d = (p-a)@n
    if (d >= 0).all(): return p
    if (d <= 0).all(): return None
    o = []; m = len(p)
    for i in range(m):
        j = (i+1) % m
        if d[i] >= 0: o.append(p[i])
        if (d[i] > 0 and d[j] < 0) or (d[i] < 0 and d[j] > 0): o.append(p[i]+(p[j]-p[i])*d[i]/(d[i]-d[j]))
    return np.array(o) if len(o) > 2 else None


def parea(p): q = np.roll(p, -1, 0); return .5*np.sum(p[:, 0]*q[:, 1]-q[:, 0]*p[:, 1])


def tidy(p, eps=1e-14):
    k = np.hypot(*(np.roll(p, -1, 0)-p).T) > eps; return p[k] if k.sum() > 2 else None


def pdist(p, c):
    """distance from point c to convex polygon p"""
    q = np.roll(p, -1, 0); e = q-p; z = e[:, 0]*(c[1]-p[:, 1])-e[:, 1]*(c[0]-p[:, 0])
    if (z >= 0).all(): return 0.
    t = np.clip(((c-p)*e).sum(1)/np.maximum((e*e).sum(1), 1e-300), 0, 1); return float(np.hypot(*(p+t[:, None]*e-c).T).min())


def regions(v, sharp):
    """outside of convex polygon v (counter-clockwise): one strip a side, one wedge a sharp corner; at a mild corner two strips share the line that halves it. Lists of half planes (a, n)"""
    n = len(v); t = np.roll(v, -1, 0)-v; t /= np.hypot(*t.T)[:, None]; no = np.stack([t[:, 1], -t[:, 0]], 1); o = []
    for i in range(n):
        j = (i+1) % n; a = t[i] if sharp[i] else (t[i]+t[i-1])/2; b = t[i] if sharp[j] else (t[i]+t[j])/2; o.append([(v[i], no[i]), (v[i], a), (v[j], -b)])
        if sharp[i]: o.append([(v[i], t[i-1]), (v[i], -t[i])])
    return o


def gauss(p, n):
    """points of convex polygon p: fan of quads (triangle: side of no length), n x n points each"""
    g, w = (G14, W14) if n == 14 else np.polynomial.legendre.leggauss(n); g = (g+1)/2; w = w/2; U, V = np.meshgrid(g, g, indexing='ij'); W0 = np.outer(w, w).ravel(); U = U.ravel(); V = V.ravel(); X = []; W = []; m = len(p); i = 1
    while i < m-1:
        q = [p[0], p[i], p[i+1], p[min(i+2, m-1)]] if i+2 < m else [p[0], p[i], p[i+1], p[0]]; i += 2 if i+2 < m else 1
        a, b, c, d = q; X.append(np.outer((1-U)*(1-V), a)+np.outer(U*(1-V), b)+np.outer(U*V, c)+np.outer((1-U)*V, d))
        du = np.outer(1-V, b-a)+np.outer(V, c-d); dv = np.outer(1-U, d-a)+np.outer(U, c-b); W.append(W0*(du[:, 0]*dv[:, 1]-du[:, 1]*dv[:, 0]))
    return np.concatenate(X), np.concatenate(W)


def halve(p, corners, k=1.42, near=.7):
    """corners: (place, least length there)"""
    o = []; st = [p]
    while st:
        p = tidy(st.pop())
        if p is None: continue
        e = np.roll(p, -1, 0)-p; l = np.hypot(*e.T); i = int(np.argmax(l)); L = l[i]
        if any(L > k*lo and L > k*max(near*pdist(p, c), lo) for c, lo in corners):
            m = p[i]+e[i]/2; n = e[i]/L; st += [q for q in (clip(p, m, n), clip(p, m, -n)) if q is not None]
        else: o.append(p)
    return o


def touching(c, r, turn, far, n=128, tol=.002):
    """polygon round a disc: tangents; an arc is halved where the corner's bow passes tol x the gap there"""
    st = [(turn+2*np.pi*i/n, turn+2*np.pi*(i+1)/n) for i in range(n)][::-1]; m = []
    while st:
        a, b = st.pop(); z = (a+b)/2; bow = r*(1/np.cos((b-a)/2)-1)
        if bow > tol*max(far(c+r*np.array([np.cos(z), np.sin(z)])), 1e-12): st += [(z, b), (a, z)]
        else: m.append(z)
    m = np.array(m); d = (np.roll(m, -1)-m) % (2*np.pi); z = m+d/2; return (c+(r/np.cos(d/2))[:, None]*np.stack([np.cos(z), np.sin(z)], 1))
