"""kernels: averages along an outline weighted by 1/r^3 (with slopes), and the still functions of every stuff"""
import math, numpy as np
from numba import njit
from front import panel
from leanb import _side, _dist, _mul, _fun, _inv, NK
_g, _w = np.polynomial.legendre.leggauss(10); _g = (_g+1)/2; _w = _w/2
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
