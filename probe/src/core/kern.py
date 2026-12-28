"""small kernels: distance integrals of a straight side, products of jets, lengths, grouping of points by cell"""
import math, numpy as np
from numba import njit
NK = 5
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
@njit(cache=True)
def _mul(a, b):
    return np.array([a[0]*b[0], a[1]*b[0]+a[0]*b[1], a[2]*b[0]+a[0]*b[2], a[3]*b[0]+2*a[1]*b[1]+a[0]*b[3], a[4]*b[0]+a[1]*b[2]+a[2]*b[1]+a[0]*b[4], a[5]*b[0]+2*a[2]*b[2]+a[0]*b[5]])
@njit(cache=True)
def _fun(a, f, g, h): return np.array([f, g*a[1], g*a[2], g*a[3]+h*a[1]*a[1], g*a[4]+h*a[1]*a[2], g*a[5]+h*a[2]*a[2]])
@njit(cache=True)
def _inv(a): z = 1/a[0]; return _fun(a, z, -z*z, 2*z*z*z)
@njit(cache=True)
def _pq(px, py, ax, ay, bx, by):
    ex, ey = bx-ax, by-ay; q = ex*ex+ey*ey; t = 0. if q == 0 else min(1., max(0., ((px-ax)*ex+(py-ay)*ey)/q)); return math.hypot(px-ax-t*ex, py-ay-t*ey)
@njit(cache=True)
def _tile_v(x0, x1, a, b, c, d, px, py):
    """distance of a point from the piece x0..x1 between y = a + b x and y = c + d x"""
    if x0 <= px <= x1 and a+b*px <= py <= c+d*px: return 0.
    r = _pq(px, py, x0, a+b*x0, x1, a+b*x1); r = min(r, _pq(px, py, x0, c+d*x0, x1, c+d*x1)); r = min(r, _pq(px, py, x0, a+b*x0, x0, c+d*x0)); return min(r, _pq(px, py, x1, a+b*x1, x1, c+d*x1))
def area(P): q = np.roll(P, -1, 0); return .5*float((P[:, 0]*q[:, 1]-q[:, 0]*P[:, 1]).sum())
def lengths(h, a):
    """from the step's own length by factors of 4 up to half a cell; the smallest never over 1/16 cell"""
    l = min(a**-.5 if a else 9e9, h/16); o = []
    while l <= h/2*(1+1e-9): o.append(l); l *= 4
    return np.array(o)
def groups(I):
    k = I[:, 0]*100003+I[:, 1]; o = np.argsort(k, kind='stable'); b = np.flatnonzero(np.diff(k[o]))+1; return np.split(o, b)
