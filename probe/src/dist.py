"""Averages along an outline with weight 1/r^3, with slopes. _side, _dist: copied from seats/r6lf2/pub/leanb.py."""
import math, numpy as np
from numba import njit, prange
@njit(cache=True)
def _side(px, py, ax, ay, bx, by, o):
    """adds the integral of 1/r^3 over one side, with all slopes up to the third: v x y xx xy yy xxx xxy xyy yyy (own frame: t along, d across)"""
    L = math.sqrt((bx-ax)**2+(by-ay)**2); tx, ty = (bx-ax)/L, (by-ay)/L; nx, ny = -ty, tx; d = (px-ax)*nx+(py-ay)*ny; t1 = (px-bx)*tx+(py-by)*ty; t2 = (px-ax)*tx+(py-ay)*ty; d2 = d*d
    f = fd = fdd = f3 = ft = ftt = fdt = fttt = fttd = ftdd = 0.; far = t1*t2 > 0 and abs(d) < .05*min(abs(t1), abs(t2))
    for t, q in ((t2, 1.), (t1, -1.)):
        r2 = t*t+d2; r1 = 1/math.sqrt(r2); i3 = r1/r2; i5 = i3/r2; i7 = i5/r2
        ft += q*i3; ftt -= q*3*t*i5; fttt += q*(15*t*t*i7-3*i5); fdt -= q*3*d*i5; ftdd += q*(15*d2*i7-3*i5); fttd += q*15*t*d*i7
        if not far: f += q*t*r1/d2; fd -= q*t*(2*r1/(d2*d)+i3/d); fdd += q*t*(6*r1/(d2*d2)+3*i3/d2+3*i5); f3 -= q*t*(24*r1/(d2*d2*d)+12*i3/(d2*d)+9*i5/d+15*d*i7)
    if far:                                                                    # beyond the side's end: the same integral as a short series in d (no loss of digits)
        u, v = (t1, t2) if t1 > 0 else (-t2, -t1); c = 1.
        for k in range(8):
            m = 2+2*k; z = c*(u**-m-v**-m)/m; e = 2*k; c *= -(1.5+k)/(k+1); f += z*d**e
            if k: fd += z*e*d**(e-1); fdd += z*e*(e-1)*d**(e-2)
            if k > 1: f3 += z*e*(e-1)*(e-2)*d**(e-3)
    o[0] += f; o[1] += fd*nx+ft*tx; o[2] += fd*ny+ft*ty; o[3] += fdd*nx*nx+2*fdt*nx*tx+ftt*tx*tx; o[4] += fdd*nx*ny+fdt*(nx*ty+ny*tx)+ftt*tx*ty; o[5] += fdd*ny*ny+2*fdt*ny*ty+ftt*ty*ty
    o[6] += f3*nx**3+3*ftdd*nx*nx*tx+3*fttd*nx*tx*tx+fttt*tx**3; o[9] += f3*ny**3+3*ftdd*ny*ny*ty+3*fttd*ny*ty*ty+fttt*ty**3
    o[7] += f3*nx*nx*ny+ftdd*(nx*nx*ty+2*nx*ny*tx)+fttd*(tx*tx*ny+2*tx*ty*nx)+fttt*tx*tx*ty; o[8] += f3*nx*ny*ny+ftdd*(ny*ny*tx+2*nx*ny*ty)+fttd*(ty*ty*nx+2*tx*ty*ny)+fttt*tx*ty*ty
@njit(cache=True)
def _dist(W):
    """(W/2)^(-1/2) with its slopes up to the third"""
    a = W; f = (a[0]/2)**-.5; g = -.5*f/a[0]; h = -1.5*g/a[0]; k = -2.5*h/a[0]; x, y, xx, xy, yy = a[1], a[2], a[3], a[4], a[5]
    return np.array([f, g*x, g*y, g*xx+h*x*x, g*xy+h*x*y, g*yy+h*y*y, g*a[6]+3*h*x*xx+k*x**3, g*a[7]+h*(xx*y+2*x*xy)+k*x*x*y, g*a[8]+h*(yy*x+2*y*xy)+k*x*y*y, g*a[9]+3*h*y*yy+k*y**3])

GX, GW = np.polynomial.legendre.leggauss(12)
@njit(cache=True)
def _direct(p, d, a, b, c, N, k0):
    """far piece a..b of a side (arc places), point at arc place p, height d: Gauss points"""
    for g in range(12):
        t = .5*(a+b)+.5*(b-a)*GX[g]; w = .5*(b-a)*GW[g]; u = t-p; r2 = u*u+d*d; i2 = 1/r2; k3 = w*i2*math.sqrt(i2); k5 = k3*i2; k7 = k5*i2
        K = (k3, 3*u*k5, -3*d*k5, 15*u*u*k7-3*k5, -15*u*d*k7, 15*d*d*k7-3*k5)
        for f in range(len(c)):
            q = c[f, 0]+t*(c[f, 1]+t*(c[f, 2]+t*c[f, 3]))-k0[f]
            for j in range(6): N[f, j] += q*K[j]
@njit(cache=True)
def _near(p, d, a, b, c, N, k0):
    """piece that has the foot inside: closed form. Field shifted to powers of u = arc place - p"""
    d2 = d*d; J1 = np.zeros(2); J3 = np.zeros(6); J5 = np.zeros(6); J7 = np.zeros(6)
    for u, q in ((b-p, 1.), (a-p, -1.)):
        r2 = u*u+d2; r = math.sqrt(r2); i = 1/r; i3 = i/r2; i5 = i3/r2
        J1[0] += q*math.asinh(u/abs(d)); J1[1] += q*r; J3[0] += q*u*i/d2; J3[1] -= q*i; J5[0] += q*u*i3/(3*d2); J5[1] -= q*i3/3; J7[0] += q*u*i5/(5*d2); J7[1] -= q*i5/5
    J5[0] += 2/(3*d2)*J3[0]; J7[0] += 4/(5*d2)*J5[0]; J3[2] = J1[0]-d2*J3[0]; J3[3] = J1[1]-d2*J3[1]
    for m in range(2, 6): J5[m] = (J3[m-2] if m < 6 else 0.)-d2*J5[m-2]
    for m in range(2, 6): J7[m] = J5[m-2]-d2*J7[m-2]
    for f in range(len(c)):
        c0, c1, c2, c3 = c[f, 0], c[f, 1], c[f, 2], c[f, 3]; e = (c0+p*(c1+p*(c2+p*c3))-k0[f], c1+p*(2*c2+3*p*c3), c2+3*p*c3, c3)
        for m in range(4):
            v = e[m]; N[f, 0] += v*J3[m]; N[f, 1] += 3*v*J5[m+1]; N[f, 2] -= 3*d*v*J5[m]; N[f, 3] += v*(15*J7[m+2]-3*J5[m]); N[f, 4] -= 15*d*v*J7[m+1]; N[f, 5] += v*(15*d2*J7[m]-3*J5[m])
@njit(cache=True)
def avg(X, seg, C):
    """X points; seg (a, b); C (sides, fields, 4): field along side = cubic in arc place from a.  -> d (n, 10) smooth distance, A (n, fields, 6) averages, both with slopes"""
    n = len(X); nf = C.shape[1]; D = np.zeros((n, 10)); A = np.zeros((n, nf, 6)); W = np.zeros(10); N = np.zeros((nf, 6)); M = np.zeros((nf, 6)); k0 = np.zeros(nf)
    for i in range(n):
        W[:] = 0; N[:] = 0; best = 1e300; be = 0; bt = 0.
        for e in range(len(seg)):
            ax, ay, bx, by = seg[e]; L = math.sqrt((bx-ax)**2+(by-ay)**2); tx, ty = (bx-ax)/L, (by-ay)/L; p = (X[i, 0]-ax)*tx+(X[i, 1]-ay)*ty; q = min(L, max(0., p)); r = (X[i, 0]-ax-q*tx)**2+(X[i, 1]-ay-q*ty)**2
            if r < best: best = r; be = e; bt = q
        for f in range(nf): k0[f] = C[be, f, 0]+bt*(C[be, f, 1]+bt*(C[be, f, 2]+bt*C[be, f, 3]))
        for e in range(len(seg)):
            ax, ay, bx, by = seg[e]; _side(X[i, 0], X[i, 1], ax, ay, bx, by, W)
            if nf == 0: continue
            L = math.sqrt((bx-ax)**2+(by-ay)**2); tx, ty = (bx-ax)/L, (by-ay)/L; p = (X[i, 0]-ax)*tx+(X[i, 1]-ay)*ty; nx, ny = -ty, tx; d = (X[i, 0]-ax)*nx+(X[i, 1]-ay)*ny; M[:] = 0; a = 0.; b = L
            while b > a:                                   # peel off pieces that are far enough; the piece with the foot goes to the closed form
                gap = max(a-p, p-b, 0.); r = math.sqrt(gap*gap+d*d)
                if r > .6*(b-a): _direct(p, d, a, b, C[e], M, k0); break
                if a <= p <= b and abs(d) > 0: _near(p, d, a, b, C[e], M, k0); break
                z = max(r/.6, 1e-12)                       # foot outside: near end piece of length z, rest later
                if p < a: _direct(p, d, a, min(b, a+z), C[e], M, k0); a = min(b, a+z)
                else: _direct(p, d, max(a, b-z), b, C[e], M, k0); b = max(a, b-z)
            for f in range(nf):
                m = M[f]; N[f, 0] += m[0]; N[f, 1] += m[1]*tx+m[2]*nx; N[f, 2] += m[1]*ty+m[2]*ny; N[f, 3] += m[3]*tx*tx+2*m[4]*tx*nx+m[5]*nx*nx; N[f, 4] += m[3]*tx*ty+m[4]*(tx*ny+ty*nx)+m[5]*nx*ny; N[f, 5] += m[3]*ty*ty+2*m[4]*ty*ny+m[5]*ny*ny
        D[i] = _dist(W)
        for f in range(nf):                                # quotient N/W
            g = N[f]/W[0]; o = A[i, f]; o[0] = g[0]; o[1] = g[1]-g[0]*W[1]/W[0]; o[2] = g[2]-g[0]*W[2]/W[0]
            o[3] = g[3]-(2*o[1]*W[1]+g[0]*W[3])/W[0]; o[4] = g[4]-(o[1]*W[2]+o[2]*W[1]+g[0]*W[4])/W[0]; o[5] = g[5]-(2*o[2]*W[2]+g[0]*W[5])/W[0]; o[0] += k0[f]
    return D, A
def cubic(f, seg):
    """fields f(points) -> (n, nf) fitted along each side by cubics in arc place (four places inside the side's ends)"""
    L = np.hypot(seg[:, 2]-seg[:, 0], seg[:, 3]-seg[:, 1]); t = np.array([0., 1/3, 2/3, 1.]); V = np.linalg.inv(np.stack([t**k for k in range(4)], 1)); a, b = seg[:, :2], seg[:, 2:]
    y = np.stack([f(a+(b-a)*s) for s in t], 1); c = np.einsum('kt,etf->efk', V, y); return c/L[:, None, None]**np.arange(4)
@njit(cache=True)
def avgind(X, seg, I):
    """seat R7MAP: the same averages for fields that are 0 or 1 on whole sides (I: sides, fields): closed form side by side, no Gauss points. Same numbers as avg to rounding"""
    n = len(X); nf = I.shape[1]; A = np.zeros((n, nf, 6)); W = np.zeros(10); w = np.zeros(10); N = np.zeros((nf, 6))
    for i in range(n):
        W[:] = 0; N[:] = 0; best = 1e300; be = 0
        for e in range(len(seg)):
            ax, ay, bx, by = seg[e]; L2 = (bx-ax)**2+(by-ay)**2; t = ((X[i, 0]-ax)*(bx-ax)+(X[i, 1]-ay)*(by-ay))/L2; t = min(1., max(0., t)); r = (X[i, 0]-ax-t*(bx-ax))**2+(X[i, 1]-ay-t*(by-ay))**2
            if r < best: best = r; be = e
        for e in range(len(seg)):
            w[:] = 0; _side(X[i, 0], X[i, 1], seg[e, 0], seg[e, 1], seg[e, 2], seg[e, 3], w)
            for j in range(10): W[j] += w[j]
            for f in range(nf):
                q = I[e, f]-I[be, f]
                if q != 0.:
                    for j in range(6): N[f, j] += q*w[j]
        for f in range(nf):
            o = A[i, f]; g0 = N[f, 0]/W[0]; o[0] = g0+I[be, f]; o[1] = (N[f, 1]-g0*W[1])/W[0]; o[2] = (N[f, 2]-g0*W[2])/W[0]
            o[3] = (N[f, 3]-2*o[1]*W[1]-g0*W[3])/W[0]; o[4] = (N[f, 4]-o[1]*W[2]-o[2]*W[1]-g0*W[4])/W[0]; o[5] = (N[f, 5]-2*o[2]*W[2]-g0*W[5])/W[0]
    return A
