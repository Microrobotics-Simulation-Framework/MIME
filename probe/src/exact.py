"""Exact forces on a unit sphere near a plane, Stokes flow, by bispherical harmonics with collocation (own derivation).
u = x p/2 + v, p and v harmonic; no slip on both surfaces; div u is harmonic, so it is set to zero on both surfaces.
Prints F/(6 pi), T/(8 pi) ; run: python exact.py"""
import numpy as np
from scipy.special import lpmv
def P(m, n, mu):
    """P_n^m scaled by n^-m, and d/dmu"""
    s = np.maximum(n, 1.)**m
    p = np.array([lpmv(m, k, mu) for k in n]).T
    pm = np.array([lpmv(m, k-1, mu) if k-1 >= m else 0*mu for k in n]).T
    d = (n*mu[:, None]*p-(n+m)*pm)/(mu[:, None]**2-1)
    return p/s, d/s
class Mode:
    def __init__(s, m, N, al):
        s.m = m; s.n = np.arange(m, m+N).astype(float); s.al = al
    def __call__(s, xi, mu, c):
        """values, d/drho, d/dz at one xi, many mu; columns: 2 N coefficients"""
        k = s.n+.5; p, dp = P(s.m, s.n, mu); C = np.cosh(xi)-mu; q = np.sqrt(C)
        e1 = np.exp(k*(xi-s.al)); e2 = np.exp(-k*xi)
        X = np.r_[e1, e2]; dX = np.r_[k*e1, -k*e2]; p = np.hstack([p, p]); dp = np.hstack([dp, dp])
        f = q[:, None]*p*X
        fxi = q[:, None]*p*dX+(.5*np.sinh(xi)/q)[:, None]*p*X
        fmu = q[:, None]*dp*X-(.5/q)[:, None]*p*X
        sn = np.sqrt(1-mu**2); fet = -sn[:, None]*fmu
        # z = c sinh/C, rho = c sin/C ; metric c/C ; conformal
        ch, sh = np.cosh(xi), np.sinh(xi)
        zx = c*(1-ch*mu)/C**2; rx = -c*sn*sh/C**2; ze = -c*sh*sn/C**2; re = c*(ch*mu-1)/C**2
        g2 = (c/C)**2
        return f, (fxi*(rx/g2)[:, None]+fet*(re/g2)[:, None]), (fxi*(zx/g2)[:, None]+fet*(ze/g2)[:, None])
def solve(delta, N, case):
    """case: 'z' (towards the wall), 'x' (along), 'r' (turning about y). Returns Fz or (Fx, Ty)"""
    al = np.arccosh(1+delta); c = np.sinh(al); mu, w = np.polynomial.legendre.leggauss(N)
    m = 0 if case == 'z' else 1; h = 1+delta
    Q = Mode(m, N, al); W = Mode(m, N, al); Us = [Mode(1, N, al)] if m == 0 else [Mode(0, N, al), Mode(2, N, al)]
    rows = []; rhs = []; keep = {}
    for xi in (0., al):
        C = np.cosh(xi)-mu; z = c*np.sinh(xi)/C; r = c*np.sqrt(1-mu**2)/C
        q, qr, qz = Q(xi, mu, c); ww, wr, wz = W(xi, mu, c); U = [u(xi, mu, c) for u in Us]
        r_, z_ = r[:, None], z[:, None]; O = 0*q
        on = float(xi > 0)
        if m == 0:
            u, ur, uz = U[0]
            E = [np.hstack([r_*q/2, O, u]), np.hstack([z_*q/2, ww, O]), np.hstack([1.5*q+(r_*qr+z_*qz)/2, wz, ur+u/r_])]
            b = [0*mu, 0*mu+on, 0*mu]
            dr = [np.hstack([q/2+r_*qr/2, O, ur]), np.hstack([z_*qr/2, wr, O])]
            dz = [np.hstack([r_*qz/2, O, uz]), np.hstack([q/2+z_*qz/2, wz, O])]
        else:
            u0, u0r, u0z = U[0]; u2, u2r, u2z = U[1]
            E = [np.hstack([r_*q/2, O, u0/2, u2/2]), np.hstack([O, O, -u0/2, u2/2]), np.hstack([z_*q/2, ww, O, O]),
                 np.hstack([1.5*q+(r_*qr+z_*qz)/2, wz, u0r/2, u2r/2+u2/r_])]
            if case == 'x': b = [0*mu+on, 0*mu-on, 0*mu, 0*mu]
            else: b = [on*(z-h), -on*(z-h), -on*r, 0*mu]        # e_y x (x-c) = (z-h, 0, -x)
            dr = [np.hstack([q/2+r_*qr/2, O, u0r/2, u2r/2]), np.hstack([O, O, -u0r/2, u2r/2]), np.hstack([z_*qr/2, wr, O, O])]
            dz = [np.hstack([r_*qz/2, O, u0z/2, u2z/2]), np.hstack([O, O, -u0z/2, u2z/2]), np.hstack([q/2+z_*qz/2, wz, O, O])]
        rows += E; rhs += b
    A = np.vstack(rows); b = np.concatenate(rhs)
    s = np.linalg.norm(A, axis=0); s[s == 0] = 1; rw = 1/np.abs(A).max(1)
    x = np.linalg.lstsq(A/s*rw[:, None], b*rw, rcond=1e-15)[0]/s
    res = np.abs(A@x-b).max()
    nr, nz = r, z-h; J = 2*np.pi*(c/C)**2*w                     # area element of the sphere: metric^2 dmu dphi
    p = Q(al, mu, c)[0]@x[:2*N]
    dn = [nr*(a@x)+nz*(d@x) for a, d in zip(dr, dz)]
    if m == 0:
        return (J@(-p*nz+dn[1]))/(-6*np.pi), None, res
    if case == 'r': dn = [dn[0]-nz, dn[1]+nz, dn[2]+nr]
    tr, tp, tz = -p*nr+dn[0], dn[1], -p*nz+dn[2]                # times cos, sin, cos
    Fx = J@(tr-tp)/2; Ty = J@(nz*(tr-tp)-nr*tz)/2               # (x-c) x t about y: (z-h) tx - x tz
    return Fx/(-6*np.pi), Ty/(-8*np.pi), res
def brenner(delta, N=2000):
    a = np.arccosh(1+delta); n = np.arange(1, N+1.); n = n[(2*n+1)*a < 600]
    t = n*(n+1)/((2*n-1)*(2*n+3))*((2*np.sinh((2*n+1)*a)+(2*n+1)*np.sinh(2*a))/(4*np.sinh((n+.5)*a)**2-(2*n+1)**2*np.sinh(a)**2)-1)
    return 4/3*np.sinh(a)*t.sum()
if __name__ == '__main__':
    print('delta  N | Fz  Brenner | Fx  Ty by moving along | Fx  Ty by turning   (F/6pi, T/8pi)')
    for d, Ns in ((.5430806, (20, 30)), (.1276260, (30, 50)), (.0453385, (50, 80)), (.1, (30, 50, 70)), (.01, (80, 120, 160)), (.005004, (120, 180))):
        for N in Ns:
            z = solve(d, N, 'z'); x = solve(d, N, 'x'); r = solve(d, N, 'r')
            print(f'{d:9.7f} {N:4d} | {z[0]:.8f} {brenner(d):.8f} | {x[0]:.8f} {x[1]:.8f} | {r[0]:.8f} {r[1]:.8f} | res {z[2]:.0e} {x[2]:.0e} {r[2]:.0e}')
        print('   near-contact forms: Fz', 1/d-.2*np.log(d)+.9713, ' Fx', -8/15*np.log(d)+.9588, ' Ty', .1*np.log(d)+.1895, '(sign) ; turn T', -.4*np.log(d)+.3709)
