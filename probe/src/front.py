"""adds to unik.py the average that sees only the sides facing the point: weight d^2 / r^5 (d: height of the point over the side's own line, on the region's side; 0 behind it) in place of 1 / r^3.
Closed forms: with z along the side, d^2 x integral of z^k / r^5 = z/(3 r^3) + 2 z/(3 d^2 r); -d^2/(3 r^3); z^3/(3 r^3); -d^2/r + d^4/(3 r^3)"""
import math, numpy as np
from numba import njit
_g, _w = np.polynomial.legendre.leggauss(10); _g = (_g+1)/2; _w = _w/2
@njit(cache=True)
def panel(px, py, ax, ay, bx, by, both, o, q):
    """o: integral of the weight over a straight side, q: the same times 3v^2-2v^3 (v from 0 at a to 1 at b); v x y xx xy yy"""
    L = math.hypot(bx-ax, by-ay); tx, ty = (bx-ax)/L, (by-ay)/L; nx, ny = -ty, tx; t = (px-ax)*tx+(py-ay)*ty; d = (px-ax)*nx+(py-ay)*ny
    o[:] = 0; q[:] = 0
    if d <= 0: return
    f = np.zeros(6); g = np.zeros(6); d2 = d*d                                 # own frame: v t d tt td dd
    if math.hypot(t-.5*L, d) > 1.5*L:
        for i in range(len(_g)):
            v = _g[i]; z = v*L-t; r2 = z*z+d2; i5 = _w[i]*L/(r2*r2*math.sqrt(r2)); i7 = 5*i5/r2; i9 = 7*i7/r2; c = v*v*(3-2*v)
            j = (d2*i5, d2*z*i7, 2*d*i5-d2*d*i7, d2*(z*z*i9-i7), 2*d*z*i7-d2*d*z*i9, 2*i5-5*d2*i7+d2*d2*i9)
            for k in range(6): f[k] += j[k]; g[k] += c*j[k]
    else:
        M = np.zeros((4, 3)); z2, z1 = L-t, -t; lo, hi = min(abs(z1), abs(z2)), max(abs(z1), abs(z2)); far = z1*z2 > 0 and d < .2*lo
        if far:                                                                # close to the side's own line, beyond its ends: series in d
            sg = 1. if z2 > 0 else -1.; c0 = 1.
            for j in range(14):
                e = 2*j+2
                for k in range(4): m = k-4-2*j; I = c0*sg**k*(hi**m-lo**m)/m; M[k, 0] += I*d**e; M[k, 1] += I*e*d**(e-1); M[k, 2] += I*e*(e-1)*d**(e-2)
                c0 *= -(2.5+j)/(j+1)
        for z, s in ((z2, 1.), (z1, -1.)):
            r = math.sqrt(z*z+d2); r3 = r**3; r5 = r3*r*r; r7 = r5*r*r; f[1] -= s*d2/r5; f[3] -= s*5*z*d2/r7; f[4] -= s*(2*d/r5-5*d2*d/r7)
            if far: continue
            M[0, 0] += s*z*(1/(3*r3)+2/(3*d2*r)); M[0, 1] -= s*z*(d/r5+4/(3*d2*d*r)+2/(3*d*r3)); M[0, 2] += s*z*(1/r5+5*d2/r7+4/(d2*d2*r)+2/(d2*r3))
            M[1, 0] -= s*d2/(3*r3); M[1, 1] += s*(d2*d/r5-2*d/(3*r3)); M[1, 2] += s*(5*d2/r5-2/(3*r3)-5*d2*d2/r7)
            M[2, 0] += s*z**3/(3*r3); M[2, 1] -= s*z**3*d/r5; M[2, 2] += s*z**3*(5*d2/r7-1/r5)
            M[3, 0] += s*(d2*d2/(3*r3)-d2/r); M[3, 1] += s*(7*d2*d/(3*r3)-2*d/r-d2*d2*d/r5); M[3, 2] += s*(9*d2/r3-2/r-12*d2*d2/r5+5*d2**3/r7)
        f[0] = M[0, 0]; f[2] = M[0, 1]; f[5] = M[0, 2]
        if both:
            a, b = 3/L**2, -2/L**3; z = L-t; r = math.sqrt(z*z+d2); r5 = r**5; r7 = r5*r*r
            c = (a*t*t+b*t**3, 2*a*t+3*b*t*t, a+3*b*t, b); c1 = (2*a*t+3*b*t*t, 2*a+6*b*t, 3*b, 0.); c2 = (2*a+6*b*t, 6*b, 0., 0.)
            for k in range(4): g[0] += c[k]*M[k, 0]; g[2] += c[k]*M[k, 1]; g[5] += c[k]*M[k, 2]; g[1] += c1[k]*M[k, 0]; g[4] += c1[k]*M[k, 1]; g[3] += c2[k]*M[k, 0]
            g[1] -= d2/r5; g[4] -= 2*d/r5-5*d2*d/r7; g[3] -= 5*z*d2/r7
    for u, y in ((f, o), (g, q)):
        y[0] = u[0]; y[1] = u[1]*tx+u[2]*nx; y[2] = u[1]*ty+u[2]*ny; y[3] = u[3]*tx*tx+2*u[4]*tx*nx+u[5]*nx*nx; y[4] = u[3]*tx*ty+u[4]*(tx*ny+ty*nx)+u[5]*nx*ny; y[5] = u[3]*ty*ty+2*u[4]*ty*ny+u[5]*ny*ny
if __name__ == '__main__':                                                     # control: against plain sums and differences
    x, w = np.polynomial.legendre.leggauss(400); x = (x+1)/2; w = w/2; rng = np.random.default_rng(1); worst = 0
    A, B = np.array([.3, .2]), np.array([1.1, .7]); L = np.hypot(*(B-A)); T = (B-A)/L; N = np.array([-T[1], T[0]])
    def F(P): z = x*L-(P-A)@T; d = (P-A)@N; k = d*d/(z*z+d*d)**2.5*w*L; return np.array([k.sum(), (k*x*x*(3-2*x)).sum()])
    for P in [A+T*a+N*b for a in (-.9, -.1, .2, .5, 1.2, 2.5) for b in (.05, .15, .4, 1.5)]:
        o = np.zeros(6); q = np.zeros(6); panel(*P, *A, *B, True, o, q); e = 1e-4; X, Y = np.array([e, 0]), np.array([0, e]); f0 = F(P); D = np.stack([f0, (F(P+X)-F(P-X))/2/e, (F(P+Y)-F(P-Y))/2/e, (F(P+X)+F(P-X)-2*f0)/e/e, (F(P+X+Y)+F(P-X-Y)-F(P+X-Y)-F(P-X+Y))/4/e/e, (F(P+Y)+F(P-Y)-2*f0)/e/e], 1); m = max(abs(np.r_[o, q]-D.ravel())/np.tile(abs(D[0])+1e-9, 2)); worst = max(worst, m); print(P.round(2), '%.1e' % m)
    print('worst', worst)
