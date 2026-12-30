"""line.py: the smooth distance asked at places nearly in line with a side, against 60-digit sums. Plane (forms 1b, 1c) and 3-D (form 1, 1b)."""
import numpy as np, mpmath as mp, plane1b, plane1c, form3j; from scene3 import Scene3
mp.mp.dps = 60; M = mp.mpf
def true2(P, x):                                     # sum over sides of the integral of ds / r^4
    t = M(0)
    for a, b in zip(P, np.roll(P, -1, 0)):
        a, b = [mp.matrix([M(float(v)) for v in q]) for q in (a, b)]; e = b-a; L = mp.sqrt(e[0]**2+e[1]**2); e = e/L; r = mp.matrix([M(float(v)) for v in x])-a; u = r[0]*e[0]+r[1]*e[1]; p = abs(r[0]*e[1]-r[1]*e[0]); F = lambda v: v/(2*p*p*(v*v+p*p))+mp.atan(v/p)/(2*p**3); t += F(L-u)-F(-u)
    return float((2/mp.pi*t)**(-M(1)/3))
def true3(b, x):                                     # 1/d^3 = 3/(2 pi) integral over the surface of dA / r^5: faces of a box by the closed corner form
    q = b.inv(x[None])[0]; h = b.half; t = M(0)
    G = lambda u, v, z: (u*v*(u*u+v*v+2*z*z)/((u*u+z*z)*(v*v+z*z)*mp.sqrt(u*u+v*v+z*z))+0)/(3*z*z)+mp.atan(u*v/(z*mp.sqrt(u*u+v*v+z*z)))/(3*z**3)
    for a in range(3):
        j, k = [v for v in range(3) if v != a]
        for s in (-1, 1):
            z = abs(M(float(q[a]))-s*M(float(h[a]))); u0, u1, v0, v1 = [M(s_*float(h[w]))-M(float(q[w])) for w in (j, k) for s_ in (-1, 1)]; t += G(u1, v1, z)-G(u0, v1, z)-G(u1, v0, z)+G(u0, v0, z)
    return float((3/(2*mp.pi)*t)**(-M(1)/3))
g = lambda u, v, z: 1/(u*u+v*v+z*z)**2.5
from scipy.integrate import dblquad; z = .4
G = lambda u, v, z: (u*v*(u*u+v*v+2*z*z)/((u*u+z*z)*(v*v+z*z)*np.sqrt(u*u+v*v+z*z)))/(3*z*z)+np.arctan(u*v/(z*np.sqrt(u*u+v*v+z*z)))/(3*z**3)
print('closed corner form against numbers:', G(1.1, .7, z), dblquad(lambda v, u: g(u, v, z), 0, 1.1, 0, .7)[0])
S = Scene3('scenes3/plus-14269.json'); b = form3j.Form(S, 1.).b[2]; P = np.array([[3., 3.], [3.6, 3.2], [3.4, 3.8], [2.8, 3.6]]); e = (P[1]-P[0])/np.hypot(*(P[1]-P[0])); m = np.array([e[1], -e[0]]); r = np.random.default_rng(3)
for off in (1e-13, 1e-11, 1e-9, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
    x2 = np.array([P[1]+e*.47+m*off*v for v in r.uniform(-1, 1, 6)]); t = np.array([true2(P, x) for x in x2]); er = [abs(F.distance(P, x2)[0]/t-1).max() for F in (plane1b, plane1c)]
    x3 = np.array([b.fwd(b.half*np.array([1, 1, -1])+np.array([.47, off*v, -off*w])) for v, w in r.uniform(-1, 1, (6, 2))]); t3 = np.array([true3(b, x) for x in x3]); d = np.sign(b.S5(x3)[0])*abs(b.S5(x3)[0])**(-1/3); print('off the line by %.0e: plane 1b %.1e, 1c %.1e; 3-D %.1e  (3-D reads %s, true %.4f)' % (off, *er, abs(d/t3-1).max(), ['%.3g' % v for v in d[:3]], t3[0]))
