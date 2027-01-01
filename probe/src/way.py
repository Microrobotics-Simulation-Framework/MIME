"""way.py: smooth distances and products of short Taylor series ("jets") at many points.
A jet is an array (m, n): m = 1, 3, 6 or 10 Taylor coefficients (1; x, y; xx, xy, yy; xxx, xxy, xyy, yyy; WITHOUT factorials) at n points. Real, or complex when a rate is wanted: places are moved by i 1e-30 x speed and the rate is the imaginary part / 1e-30, exact to rounding."""
import numpy as np
from numba import njit
EX = np.array([(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3)])
_ix = {tuple(e): i for i, e in enumerate(EX.tolist())}
TR = np.array(sorted((_ix[a+c, b+d], _ix[a, b], _ix[c, d]) for a, b in EX.tolist() for c, d in EX.tolist() if a+b+c+d <= 3))
EPSI = 1e-30
@njit(cache=True, nogil=True)
def mul(a, b, TR=TR):
    m, n = min(len(a), len(b)), a.shape[1]; o = np.zeros((m, n), (a[0, :1]*b[0, :1]).dtype)
    for k, i, j in TR:
        if k >= m: break
        for p in range(n): o[k, p] += a[i, p]*b[j, p]
    return o
def compose(g, F):                                  # F = Taylor coefficients of the outer function at g[0] (list of arrays), g a jet
    d = g.copy(); d[0] = 0; o = np.zeros_like(g); top = {1: 0, 3: 1, 6: 2, 10: 3}[len(g)]; o[0] = F[top]
    for k in range(top-1, -1, -1): o = mul(o, d); o[0] += F[k]
    return o
def power(g, a): v = g[0]**a; r = 1/g[0]; return compose(g, [v, a*v*r, a*(a-1)/2*v*r*r, a*(a-1)*(a-2)/6*v*r*r*r])
def inv(g): r = 1/g[0]; return compose(g, [r, -r*r, r**3, -r**4])
def one_minus(g): o = -g; o[0] += 1; return o
def h(t): v = t[0]; return compose(t, [v*v*(3-2*v), 6*v*(1-v), 3-6*v, np.full_like(v, -2)])
def ddx(g, axis):                                   # slope jet, one order shorter
    m = {3: 1, 6: 3, 10: 6}[len(g)]; o = np.empty((m, g.shape[1]), g.dtype)
    for k in range(m): a, b = EX[k]; o[k] = g[_ix[a+1, b]]*(a+1) if axis == 0 else g[_ix[a, b+1]]*(b+1)
    return o
def linear(m, v, gx, gy): o = np.zeros((m, len(v)), v.dtype); o[0] = v; o[1] = gx; o[2] = gy; return o

@njit(cache=True, nogil=True)
def _ways(x, S, m):
    """for each side: A = integral ds / r^3 and its slopes, none of them by differences that cancel. Along the side: A_t = 1/r1^3 - 1/r2^3; across: A_y = -3 y B, B = integral ds / r^5; A_tt + A_yy = 9 B."""
    o = np.zeros((m, len(x)), S.dtype)
    for k in range(len(S)):
        ax, ay, bx, by = S[k, 0, 0], S[k, 0, 1], S[k, 1, 0], S[k, 1, 1]; tx, ty = bx-ax, by-ay; ln = np.sqrt(tx*tx+ty*ty); tx /= ln; ty /= ln
        for p in range(len(x)):
            ux, uy = x[p, 0]-ax, x[p, 1]-ay; s1 = -(ux*tx+uy*ty); s2 = -((x[p, 0]-bx)*tx+(x[p, 1]-by)*ty); y = uy*tx-ux*ty; yy = y*y; q1, q2 = 1/(s1*s1+yy), 1/(s2*s2+yy); r1, r2 = np.sqrt(q1), np.sqrt(q2); u = s1*s2*r1*r2
            if u.real > 0: A = ln*(s1+s2)*q1*q2/(s2*r2+s1*r1); B = A/3*(q1+q2+(q1+q2-yy*q1*q2)/(1+u))
            else: A = (s2*r2-s1*r1)/yy; B = A/3*(q1+q2+(1-u)/yy)
            o[0, p] += A; At = q1*r1-q2*r2; Ay = -3*y*B; o[1, p] += At*tx-Ay*ty; o[2, p] += At*ty+Ay*tx
            if m > 3: f1, f2 = q1*q1*r1, q2*q2*r2; Att = 3*(s1*f1-s2*f2); Aty = -3*y*(f1-f2); Ayy = 9*B-Att; o[3, p] += (Att*tx*tx-2*Aty*tx*ty+Ayy*ty*ty)/2; o[4, p] += (Att-Ayy)*tx*ty+Aty*(tx*tx-ty*ty); o[5, p] += (Att*ty*ty+2*Aty*tx*ty+Ayy*tx*tx)/2
    return o
def way(x, sides, m):                               # D = (1/2 x sum over the sides of integral ds / r^3)^(-1/2) as a jet
    c = np.result_type(x, sides); return power(_ways(np.asarray(x, c), np.asarray(sides, c), m)/2, -.5)
def way0(x, sides):                                 # the value alone, real; nought on the skin and on its corners
    A = np.zeros(len(x))
    with np.errstate(all='ignore'):
        for a, b in sides:
            ln = np.hypot(*(b-a)); t = (b-a)/ln; s1, s2 = (a-x)@t, (b-x)@t; y = (x-a)@np.array([-t[1], t[0]]); y = np.where(abs(y) < 1e-15*(1+ln), 0, y); r1, r2 = np.hypot(s1, y), np.hypot(s2, y)
            A += np.where(s1*s2 > 0, ln*(s1+s2)/(s2*r1+s1*r2), (s2*r1-s1*r2)/y**2)/(r1*r2)
        A = np.where(np.isfinite(A), A, np.inf); return (A/2)**-.5
