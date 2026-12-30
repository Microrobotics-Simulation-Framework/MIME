"""Smooth distance to a closed surface: d = (1/pi integral dS / r^4)^(-1/2), with first and second slopes (jets: f, x, y, z, xx, yy, zz, xy, xz, yz).
Extruded without end it is the plane form's (1/2 integral ds / r^3)^(-1/2). Flat convex pieces: closed form, side by side. Ball: (r^2 - a^2) / (2 a)."""
import math, numpy as np, numba as nb
opt = dict(cache=True, nogil=True, fastmath=False)
@nb.njit(**opt)
def Mk(w, v1, v2, K, M):
    """M[k] = integral of (v^2 + w)^-k from v1 to v2, k = 1..K"""
    a1, a2 = abs(v1), abs(v2); lo, hi = min(a1, a2), max(a1, a2)
    if v1*v2 > 0 and w < .1*lo*lo:
        il, ih = 1/lo, 1/hi; il2, ih2 = il*il, ih*ih
        for k in range(1, K+1):
            pl, ph = il**(2*k-1), ih**(2*k-1); c = 1.; s = 0.
            for j in range(16):
                p = 2*(k+j)-1; s += c*(pl-ph)/p; c *= -w*(k+j)/(j+1); pl *= il2; ph *= ih2
                if abs(c)*pl < 1e-17*abs(s): break
            M[k] = s
    else:
        q = math.sqrt(w); M[1] = math.atan2(q*(v2-v1), w+v1*v2)/q; s1, s2 = v1*v1+w, v2*v2+w; p1, p2 = 1/s1, 1/s2; e1, e2 = p1, p2
        for k in range(1, K): M[k+1] = ((2*k-1)*M[k]+v2*e2-v1*e1)/(2*k*w); e1 *= p1; e2 *= p2
@nb.njit(**opt)
def flat_(X, P, np_, nrm, sg, I):
    """adds integral dS / r^4 of each flat convex piece P[k, :np_[k]] (normal nrm[k], corners run so that normal x side points inwards) to I (10, n)"""
    M = np.zeros(8); H = np.zeros(10)
    for i in range(X.shape[0]):
        x0, x1, x2 = X[i]
        for f in range(P.shape[0]):
            n0, n1, n2 = nrm[f]; z = (x0-P[f, 0, 0])*n0+(x1-P[f, 0, 1])*n1+(x2-P[f, 0, 2])*n2; m = np_[f]; inn = True; r2 = 1e300
            for s in range(m):
                a = P[f, s]; b = P[f, (s+1) % m]; t0, t1, t2 = b[0]-a[0], b[1]-a[1], b[2]-a[2]; L = math.sqrt(t0*t0+t1*t1+t2*t2); t0 /= L; t1 /= L; t2 /= L; m0, m1, m2 = t1*n2-t2*n1, t2*n0-t0*n2, t0*n1-t1*n0; h = (a[0]-x0)*m0+(a[1]-x1)*m1+(a[2]-x2)*m2; v = (a[0]-x0)*t0+(a[1]-x1)*t1+(a[2]-x2)*t2
                if h < 0: inn = False
                c = max(v, 0.) if v > 0 else max(-(v+L), 0.); r2 = min(r2, h*h+c*c)
            far = (not inn) and z*z < 1e-3*r2
            if abs(z) < 1e-150: z = 1e-150
            for s in range(m):
                a = P[f, s]; b = P[f, (s+1) % m]; t0, t1, t2 = b[0]-a[0], b[1]-a[1], b[2]-a[2]; L = math.sqrt(t0*t0+t1*t1+t2*t2); t0 /= L; t1 /= L; t2 /= L; m0, m1, m2 = t1*n2-t2*n1, t2*n0-t0*n2, t0*n1-t1*n0; h = (a[0]-x0)*m0+(a[1]-x1)*m1+(a[2]-x2)*m2; v1 = (a[0]-x0)*t0+(a[1]-x1)*t1+(a[2]-x2)*t2; v2 = v1+L
                if not far:
                    w = h*h+z*z; Mk(w, v1, v2, 3, M); s1, s2 = 1/(v1*v1+w), 1/(v2*v2+w); A, Aw, Aww, Av, Avv, Avw = M[1], -M[2], 2*M[3], s2-s1, -2*(v2*s2*s2-v1*s1*s1), -(s2*s2-s1*s1)
                    k = .5/(z*z); g = h*k; kz = -2*k/z; gz = h*kz; gzz = -3*gz/z
                    E, Eh, Ez, Ev = g*A, k*A+2*h*g*Aw, gz*A+2*z*g*Aw, g*Av
                    Ehh = 4*h*k*Aw+g*(4*h*h*Aww+2*Aw); Ehz = kz*A+2*z*k*Aw+2*h*gz*Aw+4*h*z*g*Aww; Ezz = gzz*A+4*z*gz*Aw+g*(4*z*z*Aww+2*Aw); Ehv = k*Av+2*h*g*Avw; Ezv = gz*Av+2*z*g*Avw; Evv = g*Avv
                else:
                    w = max(h*h, 1e-300); Mk(w, v1, v2, 7, M); Z = -z*z; s1, s2 = 1/(v1*v1+w), 1/(v2*v2+w); p = pw = pww = pc = pcc = pwc = pv = pvv = pvw = pvc = 0.; c = 1.; cd = 0.; cdd = 0.
                    for q in range(4):             # c = Z^q, cd = its slope in z^2, cdd the second
                        j = q+2; d0 = s2**j-s1**j; d1 = s2**(j+1)-s1**(j+1); p += c*M[j]; pw -= c*j*M[j+1]; pww += c*j*(j+1)*M[j+2]; pc += cd*M[j]; pcc += cdd*M[j]; pwc -= cd*j*M[j+1]; pv += c*d0; pvv -= 2*j*c*(v2*s2**(j+1)-v1*s1**(j+1)); pvw -= c*j*d1; pvc += cd*d0
                        cdd = cdd*Z-2*cd; cd = cd*Z-c; c *= Z
                        if j+3 > 7: break
                    E = -.5*h*p; Eh = -.5*(p+2*h*h*pw); Ez = -h*z*pc; Ev = -.5*h*pv; Ehh = -.5*(6*h*pw+4*h**3*pww); Ehz = -z*(pc+2*h*h*pwc); Ezz = -.5*h*(2*pc+4*z*z*pcc); Ehv = -.5*(pv+2*h*h*pvw); Ezv = -h*z*pvc; Evv = -.5*h*pvv
                if sg[f] != 1.: E *= sg[f]; Eh *= sg[f]; Ez *= sg[f]; Ev *= sg[f]; Ehh *= sg[f]; Ehz *= sg[f]; Ezz *= sg[f]; Ehv *= sg[f]; Ezv *= sg[f]; Evv *= sg[f]
                I[0, i] += E; I[1, i] += -m0*Eh+n0*Ez-t0*Ev; I[2, i] += -m1*Eh+n1*Ez-t1*Ev; I[3, i] += -m2*Eh+n2*Ez-t2*Ev
                I[4, i] += m0*m0*Ehh+n0*n0*Ezz+t0*t0*Evv+2*(-m0*n0*Ehz+m0*t0*Ehv-n0*t0*Ezv); I[5, i] += m1*m1*Ehh+n1*n1*Ezz+t1*t1*Evv+2*(-m1*n1*Ehz+m1*t1*Ehv-n1*t1*Ezv); I[6, i] += m2*m2*Ehh+n2*n2*Ezz+t2*t2*Evv+2*(-m2*n2*Ehz+m2*t2*Ehv-n2*t2*Ezv)
                I[7, i] += m0*m1*Ehh+n0*n1*Ezz+t0*t1*Evv-(m0*n1+m1*n0)*Ehz+(m0*t1+m1*t0)*Ehv-(n0*t1+n1*t0)*Ezv; I[8, i] += m0*m2*Ehh+n0*n2*Ezz+t0*t2*Evv-(m0*n2+m2*n0)*Ehz+(m0*t2+m2*t0)*Ehv-(n0*t2+n2*t0)*Ezv; I[9, i] += m1*m2*Ehh+n1*n2*Ezz+t1*t2*Evv-(m1*n2+m2*n1)*Ehz+(m1*t2+m2*t1)*Ehv-(n1*t2+n2*t1)*Ezv
HI = np.array([[4, 7, 8], [7, 5, 9], [8, 9, 6]])
def mul(a, b):
    o = np.empty_like(a); o[0] = a[0]*b[0]; o[1:4] = a[1:4]*b[0]+a[0]*b[1:4]
    for i, j, n in ((0, 0, 4), (1, 1, 5), (2, 2, 6), (0, 1, 7), (0, 2, 8), (1, 2, 9)): o[n] = a[n]*b[0]+a[1+i]*b[1+j]+a[1+j]*b[1+i]+a[0]*b[n]
    return o
def fun(a, f, g, h):
    o = np.empty_like(a); o[0] = f; o[1:4] = g*a[1:4]
    for i, j, n in ((0, 0, 4), (1, 1, 5), (2, 2, 6), (0, 1, 7), (0, 2, 8), (1, 2, 9)): o[n] = h*a[1+i]*a[1+j]+g*a[n]
    return o
def pieces(quads):
    """list of flat convex pieces, corners seen from outside against the clock -> arrays"""
    m = max(map(len, quads)); P = np.zeros((len(quads), m, 3)); c = np.array([len(q) for q in quads]); n = np.zeros((len(quads), 3))
    for k, q in enumerate(quads): q = np.asarray(q, float); P[k, :len(q)] = q; v = sum(np.cross(q[i]-q[0], q[i+1]-q[0]) for i in range(1, len(q)-1)); n[k] = v/np.linalg.norm(v)
    return P, c, n
def way(X, S):                                   # points on the face itself: d = 0, slopes void
    I = np.zeros((10, len(X))); flat_(np.ascontiguousarray(X, float), *S, I); I = np.nan_to_num(I/np.pi, nan=0., posinf=1e280, neginf=0.); on = I[0] > 1e27; I[:, on] = 0; I[0, on] = 1e28; return fun(I, I[0]**-.5, -.5*I[0]**-1.5, .75*I[0]**-2.5)
def wayball(X, c, a): y = X-c; j = np.zeros((10, len(X))); j[0] = np.maximum(((y*y).sum(1)-a*a)/(2*a), 1e-300); j[1:4] = y.T/a; j[4:7] = 1/a; return j
@nb.njit(**opt)
def flat3_(X, P, np_, nrm, sg, tol, I):
    """adds integral dS / r^3 = (solid angle) / height of each flat convex piece to I (10, n). Closer than tol[i] to a plane or line of the piece the point is taken at tol[i] (only the seen-bend length uses this)"""
    for i in range(X.shape[0]):
        x0, x1, x2 = X[i]; e = tol[i]
        for f in range(P.shape[0]):
            n0, n1, n2 = nrm[f]; z = (x0-P[f, 0, 0])*n0+(x1-P[f, 0, 1])*n1+(x2-P[f, 0, 2])*n2; m = np_[f]; inn = True; S = 0.; g = np.zeros(3); H = np.zeros((3, 3))
            if abs(z) < e: z = e if z >= 0 else -e
            for s in range(m):
                a = P[f, s]; b = P[f, (s+1) % m]; t0, t1, t2 = b[0]-a[0], b[1]-a[1], b[2]-a[2]; L = math.sqrt(t0*t0+t1*t1+t2*t2); t0 /= L; t1 /= L; t2 /= L; m0, m1, m2 = t1*n2-t2*n1, t2*n0-t0*n2, t0*n1-t1*n0; h = (a[0]-x0)*m0+(a[1]-x1)*m1+(a[2]-x2)*m2; v1 = (a[0]-x0)*t0+(a[1]-x1)*t1+(a[2]-x2)*t2
                if abs(h) < e: h = e if h >= 0 else -e
                if h < 0: inn = False
                Lv = Lh = Lz = Lvv = Lvh = Lvz = Lzz = Lzh = 0.
                for v, q in ((v1+L, 1.), (v1, -1.)):
                    A, B = 1/(h*h+v*v), 1/(h*h+z*z); r2 = h*h+v*v+z*z; r = 1/math.sqrt(r2); r3 = r/r2; S += q*math.atan(v*z*r/h); Lv += q*z*h*r*A; Lh -= q*z*v*(r2+h*h)*r*A*B; Lz += q*h*v*r*B
                    Lvv -= q*z*h*v*(r3*A+2*r*A*A); Lvh += q*z*(r*A-h*h*(r3*A+2*r*A*A)); Lvz += q*h*A*(r-z*z*r3); Lzz -= q*h*v*z*(r3*B+2*r*B*B); Lzh += q*v*(r*B-h*h*(r3*B+2*r*B*B))
                Lhh = -Lvv-Lzz; T = ((-m0, -m1, -m2), (n0, n1, n2), (-t0, -t1, -t2))   # slopes of h, z, v
                D = (Lh, Lz, Lv); K = ((Lhh, Lzh, Lvh), (Lzh, Lzz, Lvz), (Lvh, Lvz, Lvv))
                for a_ in range(3):
                    for j in range(3): g[j] += D[a_]*T[a_][j]
                    for b_ in range(3):
                        for j in range(3):
                            for k in range(3): H[j, k] += K[a_][b_]*T[a_][j]*T[b_][k]
            S = ((2*math.pi if z > 0 else -2*math.pi) if inn else 0.)-S; g = -g; H = -H; n = (n0, n1, n2); w = sg[f]/z; I[0, i] += w*S
            for j in range(3): I[1+j, i] += w*(g[j]-S*n[j]/z)
            for c, j, k in ((4, 0, 0), (5, 1, 1), (6, 2, 2), (7, 0, 1), (8, 0, 2), (9, 1, 2)): I[c, i] += w*(H[j, k]-(g[j]*n[k]+g[k]*n[j])/z+2*S*n[j]*n[k]/(z*z))
def bend(X, S, d, eps=1e-3, F=.5):
    """jet of log2(1 / ell), ell = F d / |grad d' - grad d|, d' = 2 pi / integral dS / r^3 (R8EDG's rule). F = 1/2 as in the plane: an endless bar then has the plane form's ell; at a ball's wall this ell is a quarter of its radius (F = 2 would give the radius and 4 times the way on a bar: no one number does both). Third slopes: differences of exact second slopes over eps d"""
    n = len(X); h = eps*d
    def dif(Y): I = np.zeros((10, n)); flat3_(np.ascontiguousarray(Y), *S, 1e-4*d, I); I /= 2*np.pi; return fun(I, 1/I[0], -1/I[0]**2, 2/I[0]**3)-way(Y, S)
    g = dif(X); D = []
    for a in range(3): e = np.zeros(3); e[a] = 1.; D.append((dif(X+h[:, None]*e)[4:]-dif(X-h[:, None]*e)[4:])/(2*h))
    J = {(0, 0): 0, (1, 1): 1, (2, 2): 2, (0, 1): 3, (0, 2): 4, (1, 2): 5}; ix = lambda i, j: J[min(i, j), max(i, j)]; N = 0
    for i in range(3):
        o = np.empty((10, n)); o[0] = g[1+i]; o[1:4] = [g[4+ix(i, j)] for j in range(3)]
        for (j, k), c in J.items(): o[4+c] = (D[i][ix(j, k)]+D[j][ix(i, k)]+D[k][ix(i, j)])/3
        N = N+mul(o, o)
    return curl_(N, way(X, S), F)
def curl_(N, d, F):
    ok = N[0] > 1e-24; N[:, ~ok] = 0; N[0, ~ok] = 1e-24; q = math.log(2)
    return fun(N, .5*np.log2(N[0]/F**2), .5/(N[0]*q), -.5/(N[0]**2*q))-fun(d, np.log2(d[0]), 1/(d[0]*q), -1/(d[0]**2*q))
def bendball(X, c, a, F=.5):
    y = X-c; r = np.sqrt((y*y).sum(1)); j = np.zeros((10, len(X))); j[0] = r; j[1:4] = y.T/r
    for k, (p, q) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))): j[4+k] = (p == q)/r-y[:, p]*y[:, q]/r**3
    q = math.log(2); return fun(j, np.log2((3*r+a)/(a*(r+a))/F), (3/(3*r+a)-1/(r+a))/q, (-9/(3*r+a)**2+1/(r+a)**2)/q)
if __name__ == '__main__':
    import time; from itertools import product
    def box(h): return [np.array(q)*h for q in ([[1, -1, -1], [1, 1, -1], [1, 1, 1], [1, -1, 1]], [[-1, -1, -1], [-1, -1, 1], [-1, 1, 1], [-1, 1, -1]], [[-1, 1, -1], [-1, 1, 1], [1, 1, 1], [1, 1, -1]], [[-1, -1, -1], [1, -1, -1], [1, -1, 1], [-1, -1, 1]], [[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], [[-1, -1, -1], [-1, 1, -1], [1, 1, -1], [1, -1, -1]])]
    h = np.array([1., .8, .6]); S = pieces(box(h))+(np.ones(6),); r = np.random.default_rng(0); X = r.uniform(-3, 3, (4000, 3)); X = X[(abs(X) > h).any(1)]; X[:200, 2] = .6+1e-3*r.random(200); X[:200, :2] = r.uniform(-1, 1, (200, 2))*h[:2]; X[200:400, 2] = .6+1e-5*(r.random(200)-.5); X[200:400, 0] = 1+.2*r.random(200); X[400:420] = [1.5, .8, .6]; X[400:420, 1] += 1e-7*r.random(20)
    u, w = np.polynomial.legendre.leggauss(400); Y, W = [], []
    for q in box(h): a, b, d = q[0], q[1]-q[0], q[3]-q[0]; s, t = np.meshgrid((u+1)/2, (u+1)/2, indexing='ij'); Y.append(a+s.reshape(-1, 1)*b+t.reshape(-1, 1)*d); W.append(np.outer(w, w).ravel()/4*np.linalg.norm(np.cross(b, d)))
    Y, W = np.concatenate(Y), np.concatenate(W); j = way(X, S); k = np.r_[200:260, 400:404, 500:560]; k = k[j[0, k] > .05]; ref = np.array([((W/((Y-x)**2).sum(1)**2).sum()/np.pi)**-.5 for x in X[k]]); print('value against 400^2 points, worst relative', abs(j[0, k]/ref-1).max(), 'near face: d / height', (j[0, :200]/(X[:200, 2]-.6)).min(), (j[0, :200]/(X[:200, 2]-.6)).max())
    e = 1e-5
    for nm, k in (('far', np.r_[500:900]), ('in line with a face', np.r_[200:400]), ('in line with an edge', np.r_[400:420])):
        G = np.stack([(way(X[k]+e*v, S)-way(X[k]-e*v, S))/(2*e) for v in np.eye(3)]); print(nm, 'slopes', abs(G[:, 0]-j[1:4, k]).max(), 'second', max(abs(G[a, 1+b]-j[HI[a, b], k]).max() for a in range(3) for b in range(3)))
    G = np.stack([(way(X[:200]+1e-7*v, S)-way(X[:200]-1e-7*v, S))/2e-7 for v in np.eye(3)]); print('near a face', abs(G[:, 0]-j[1:4, :200]).max(), max(abs(G[a, 1+b]-j[HI[a, b], :200]).max() for a in range(3) for b in range(3)))
    way(X, S); t = time.time(); way(np.tile(X, (25, 1)), S); print('us a point', (time.time()-t)/25/len(X)*1e6)
