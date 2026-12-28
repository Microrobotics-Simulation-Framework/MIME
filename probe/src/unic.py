"""kernels: averages along an outline weighted by 1/r^3 (with slopes), and the still functions of every stuff"""
import math, numpy as np
from numba import njit
from leanb import _side, _dist, _mul, _fun, _inv, NK
_g, _w = np.polynomial.legendre.leggauss(10); _g = (_g+1)/2; _w = _w/2
@njit(cache=True)
def panel(px, py, ax, ay, bx, by, both, o, q):
    """o: integral of 1/r^3 over a straight piece, q: the same times 3v^2-2v^3 (v from 0 at a to 1 at b); v x y xx xy yy"""
    L = math.hypot(bx-ax, by-ay); tx, ty = (bx-ax)/L, (by-ay)/L; nx, ny = -ty, tx; t = (px-ax)*tx+(py-ay)*ty; d = (px-ax)*nx+(py-ay)*ny
    f = np.zeros(6); g = np.zeros(6)                                           # own frame: v t d tt td dd
    if math.hypot(t-.5*L, d) > 1.5*L:
        for i in range(len(_g)):
            v = _g[i]; z = v*L-t; r2 = z*z+d*d; i3 = _w[i]*L/(r2*math.sqrt(r2)); i5 = 3*i3/r2; i7 = 5*i5/r2; j = (i3, z*i5, -d*i5, z*z*i7-i5, -z*d*i7, d*d*i7-i5); c = v*v*(3-2*v)
            for k in range(6): f[k] += j[k]; g[k] += c*j[k]
    else:
        M = np.zeros((4, 3)); d2 = max(d*d, 1e-300)                            # integrals of z^k/r^3 with two slopes in d
        z2, z1 = L-t, -t; lo, hi = min(abs(z1), abs(z2)), max(abs(z1), abs(z2)); far = z1*z2 > 0 and abs(d) < .2*lo
        if far:                                                                # beside the piece's own line, beyond its ends: series in d (no loss of digits)
            sg = 1. if z2 > 0 else -1.; c0 = 1.
            for j in range(14):
                e = 2*j
                for k in range(4):
                    m = k-2-e; I = c0*sg**k*(math.log(hi/lo) if m == 0 else (hi**m-lo**m)/m); M[k, 0] += I*d**e
                    if j: M[k, 1] += I*e*d**(e-1); M[k, 2] += I*e*(e-1)*d**(e-2)
                c0 *= -(1.5+j)/(j+1)
        for z, s in ((L-t, 1.), (-t, -1.)):
            r = math.sqrt(z*z+d2); r3 = r*r*r; r5 = r3*r*r; f[1] -= s/r3; f[3] -= s*3*z/r5; f[4] += s*3*d/r5
            if far: continue
            M[0, 0] += s*z/(d2*r); M[0, 1] -= s*z*(2/(d2*r)+1/r3)/d if d != 0 else 0.; M[0, 2] += s*z*(6/(d2*d2*r)+3/(d2*r3)+3/r5)
            M[1, 0] -= s/r; M[1, 1] += s*d/r3; M[1, 2] += s*(1/r3-3*d2/r5)
            M[2, 0] += s*(math.asinh(z/math.sqrt(d2))-z/r); M[2, 1] += s*z*(d/r3-(1/(d*r) if d != 0 else 0.)); M[2, 2] += s*z*(2/r3-3*d2/r5+1/(d2*r))
            M[3, 0] += s*(z*z+2*d2)/r; M[3, 1] += s*(3*d/r-d*d2/r3); M[3, 2] += s*(3/r-6*d2/r3+3*d2*d2/r5)
        f[0] = M[0, 0]; f[2] = M[0, 1]; f[5] = M[0, 2]
        if both:
            a, b = 3/L**2, -2/L**3; r = math.sqrt((L-t)**2+d2); r3 = r**3; r5 = r3*r*r
            c = (a*t*t+b*t**3, 2*a*t+3*b*t*t, a+3*b*t, b); c1 = (2*a*t+3*b*t*t, 2*a+6*b*t, 3*b, 0.); c2 = (2*a+6*b*t, 6*b, 0., 0.)
            for k in range(4): g[0] += c[k]*M[k, 0]; g[2] += c[k]*M[k, 1]; g[5] += c[k]*M[k, 2]; g[1] += c1[k]*M[k, 0]; g[4] += c1[k]*M[k, 1]; g[3] += c2[k]*M[k, 0]
            g[1] -= 1/r3; g[4] += 3*d/r5; g[3] -= 3*(L-t)/r5
    for u, y in ((f, o), (g, q)):
        y[0] = u[0]; y[1] = u[1]*tx+u[2]*nx; y[2] = u[1]*ty+u[2]*ny; y[3] = u[3]*tx*tx+2*u[4]*tx*nx+u[5]*nx*nx; y[4] = u[3]*tx*ty+u[4]*(tx*ny+ty*nx)+u[5]*nx*ny; y[5] = u[3]*ty*ty+2*u[4]*ty*ny+u[5]*ny*ny
@njit(cache=True)
def fill(X, nc, Pa, pc, pe, gp, gi, gc, ng, gcur, tp, ti, tw, tz, tc, ns):
    """X points; panels Pa on curve pc between outline points pe; each outline point: groups gi with weights gc, told points ti with weights tw (complex coefficients tc (told, sources, 4) about tz)
    -> K (n, groups, 6): share of each group; D (n, curves, sources, 6): told part"""
    n = len(X); K = np.zeros((n, ng, 6)); D = np.zeros((n, nc, max(ns, 1), 6)); iW = np.zeros((n, nc, 6)); o = np.zeros(6); q = np.zeros(6); T = np.zeros(6); ex = np.zeros((2, 6))
    for i in range(n):
        W = np.zeros((nc, 6)); x, y = X[i, 0], X[i, 1]
        for p in range(len(Pa)):
            a, b = pe[p, 0], pe[p, 1]; c = pc[p]; same = gp[a+1]-gp[a] == 1 and gp[b+1]-gp[b] == 1 and gi[gp[a]] == gi[gp[b]] and (ns == 0 or tp[a+1] == tp[a] and tp[b+1] == tp[b])
            panel(x, y, Pa[p, 0], Pa[p, 1], Pa[p, 2], Pa[p, 3], not same, o, q); W[c] += o
            if same: K[i, gi[gp[a]]] += o; continue
            ex[1] = q; ex[0] = o-q
            for e in range(2):
                m = pe[p, e]; w = ex[e]
                for j in range(gp[m], gp[m+1]): K[i, gi[j]] += gc[j]*w
                if ns:
                    for j in range(tp[m], tp[m+1]):
                        t = ti[j]; z = complex(x, y)-tz[t]
                        for s in range(ns):
                            c0, c1, c2, c3 = tc[t, s]; f = c0+z*(c1+z*(c2/2+z*c3/6)); f1 = c1+z*(c2+z*c3/2); f2 = c2+z*c3; T[0] = f.imag; T[1] = f1.imag; T[2] = f1.real; T[3] = f2.imag; T[4] = f2.real; T[5] = -f2.imag; D[i, c, s] += tw[j]*_mul(w, T)
        for c in range(nc): W[c] = _inv(W[c]) if W[c, 0] > 0 else W[c]
        iW[i] = W
        for g in range(ng): K[i, g] = _mul(K[i, g], W[gcur[g]])
        for c in range(nc):
            for s in range(ns): D[i, c, s] = _mul(D[i, c, s], W[c])
    return K, D, iW
@njit(cache=True)
def still(X, seg, cur, nc, nk, Ls, D, pair, bub, hh, nk2):
    """lifts H (points, curves, 6); still shapes S (points, curves x copies x (1 + lengths), 6): wall factor first; bub: also Q, the same list one order lower: d, 1 - exp(-d/L)"""
    n = len(X); nl = len(Ls); no = nc*nk; na = no+nc*nk2*nl; H = np.zeros((n, nc, 6)); S = np.zeros((n, na, 6)); Q = np.zeros((n, na if bub else 0, 6)); W = np.zeros((nc, 10)); d = np.zeros((nc, 10)); iv = np.zeros((nc, 6)); s = np.zeros((nc, 6)); m = np.zeros((NK, 6)); m[0, 0] = 1
    for i in range(n):
        W[:] = 0; T = np.zeros(6)
        for e in range(len(seg)): _side(X[i, 0], X[i, 1], seg[e, 0], seg[e, 1], seg[e, 2], seg[e, 3], W[cur[e]])
        for c in range(nc): d[c] = _dist(W[c]); iv[c] = _inv(d[c, :6]); T += iv[c]
        dl = _inv(T); G = np.zeros(6)
        for c in range(nc): s[c] = _mul(iv[c], dl); q = s[c, 0]; H[i, c] = _fun(s[c], q*q*(3-2*q), 6*q-6*q*q, 6-12*q)
        if pair:
            for c in range(nc):
                for b in range(c): G += 6*_mul(s[c], s[b])
            G = _mul(G, dl)
        if pair != 1: G += _mul(dl, dl)/hh
        j = no
        for c in range(nc):
            e = d[c]; m[1] = (e[1], e[3], e[4], e[6], e[7], e[8]); m[2] = (e[2], e[4], e[5], e[7], e[8], e[9])
            if nk > 3: m[3] = _mul(m[1], m[1])-_mul(m[2], m[2]); m[4] = 2*_mul(m[1], m[2])
            B = _mul(G, s[c]); b0 = _mul(dl, s[c])
            for k in range(nk):
                S[i, c*nk+k] = _mul(B, m[k])
                if bub: Q[i, c*nk+k] = _mul(b0, m[k])
            if e[0] >= D: j += nk2*nl; continue
            q = 1-(e[0]/D)**2; cu = _fun(e, q**3, -6*e[0]/D**2*q*q, -6/D**2*q*q+24*e[0]**2/D**4*q); B = _mul(_mul(_mul(s[c], s[c]), s[c]), cu)
            for k in range(nk2):
                Bk = _mul(B, m[k]) if k else B
                B2 = _mul(_mul(_mul(s[c], s[c]), cu), m[k])
                for l in range(nl):
                    y = e[0]/Ls[l]; x = math.exp(-y); g = e[0]+Ls[l]*math.expm1(-y); S[i, j] = _mul(Bk, _fun(e, g, -math.expm1(-y), x/Ls[l]))
                    if bub: Q[i, j] = _mul(B2, _fun(e, -math.expm1(-y), x/Ls[l], -x/Ls[l]**2))
                    j += 1
    return H, S, Q
@njit(cache=True)
def lattice(X, S, ox, oy, h):
    """jets (6, n, 9 shapes) of shapes x the nine quadratics of the cell with corner ox, oy"""
    n, ns = len(X), S.shape[1]; T = np.zeros((6, n, 9*ns)); bx = np.zeros((3, 3)); by = np.zeros((3, 3))
    for i in range(n):
        for t, B in (((X[i, 0]-ox)/h, bx), ((X[i, 1]-oy)/h, by)):
            B[0, 0] = .5*(1-t)**2; B[0, 1] = .5+t-t*t; B[0, 2] = .5*t*t; B[1, 0] = (t-1)/h; B[1, 1] = (1-2*t)/h; B[1, 2] = t/h; B[2, 0] = 1/h**2; B[2, 1] = -2/h**2; B[2, 2] = 1/h**2
        for m in range(ns):
            s0, s1, s2, s3, s4, s5 = S[i, m]
            if s0 == 0 and s1 == 0 and s2 == 0: continue
            for p in range(3):
                for q in range(3):
                    c = 9*m+3*p+q; v = bx[0, p]*by[0, q]; vx = bx[1, p]*by[0, q]; vy = bx[0, p]*by[1, q]
                    T[0, i, c] = s0*v; T[1, i, c] = s1*v+s0*vx; T[2, i, c] = s2*v+s0*vy; T[3, i, c] = s3*v+2*s1*vx+s0*bx[2, p]*by[0, q]; T[4, i, c] = s4*v+s1*vy+s2*vx+s0*bx[1, p]*by[1, q]; T[5, i, c] = s5*v+2*s2*vy+s0*bx[0, p]*by[2, q]
    return T
