"""Known answer for scene rnd: disc of radius 1 spun at speed w at once in a still round room of radius 2: series in eigenfunctions (Bessel). torque(t, rho)"""
import numpy as np
from scipy.special import jv, yv
from scipy.optimize import brentq
def roots(n):
    f = lambda k: jv(1, k)*yv(1, 2*k)-jv(1, 2*k)*yv(1, k); x = np.arange(.5, n*np.pi+3, .05); y = f(x); return np.array([brentq(f, a, b) for a, b, c, d in zip(x, x[1:], y, y[1:]) if c*d < 0][:n])
K = roots(1500)
_x, _q = np.polynomial.legendre.leggauss(12); _e = np.linspace(1, 2, 1001); GL = ((_e[:-1, None]+(_x+1)*.0005).ravel(), np.tile(_q*.0005, 1000))
def torque(t, rho, w=2.):
    # steady part v = A r + B/r; v(1)=w, v(2)=0
    from scipy.integrate import quad
    B = w*4/3; A = -w/3; s = -4*np.pi*B; o = 0.
    e = np.exp(-K**2*t/rho); k = K[e > 1e-18]; e = e[e > 1e-18]
    phi = lambda r, k: jv(1, k*r)*yv(1, 2*k)-jv(1, 2*k)*yv(1, k*r)
    r, q = GL; P = phi(r[:, None], k); c = -((q*r)@(P*(A*r+B/r)[:, None]))/((q*r)@(P*P))
    dphi = lambda k: k*(((jv(0, k)-jv(2, k))/2)*yv(1, 2*k)-jv(1, 2*k)*(yv(0, k)-yv(2, k))/2)
    return s+2*np.pi*float(np.sum(c*e*dphi(k)))      # torque on the disc = 2 pi r^2 (v' - v/r); each eigenfunction is nought at r=1
if __name__ == '__main__':
    import sys, json
    r = json.load(open(sys.argv[1])); rho = r['scene']['rho']
    for t in (.002, .005, .01, .025, .05, .1, .2, .4, .6):
        T = np.array([z['t'] for z in r['rows']]); k = int(np.argmin(abs(T-t))); z = r['rows'][k]; f = torque(z['t'], rho); print('%.5f run %.4f exact %.4f off %+.3f %%  side %.1e' % (z['t'], z['F'][0][2], f, 100*(z['F'][0][2]/f-1), max(map(abs, z['F'][0][:2]))))
