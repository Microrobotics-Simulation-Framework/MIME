"""Slow flow of a ball (radius 1, centre at height 1+gap) over the flat wall z=0, viscosity 1, fluid at rest far away.
u = x Q/2 + harmonic vector, p = Q; round order m (0: towards the wall, 1: along / turning). Series in two-ball coordinates.
u_z = [z Q/2 + W] cos(m f); u_r = [r Q/2 + (P + M)/2] cos(m f); u_f = [(P - M)/2] sin(m f)
Q, W of order m, P of order m+1, M of order m-1 (m=0: M dropped, u_f dropped, u_r = r Q/2 + P)."""
import numpy as np
def leg(m, N, t):
    """P_n^m(t)/norm, n=m..N, and d/dt times (1-t^2); normalised so that values stay near 1"""
    s = np.sqrt(1 - t*t); P = np.zeros((N + 2, len(t)))
    p = np.ones_like(t)
    for k in range(1, m + 1): p = p*s*np.sqrt((2*k + 1)/(2*k))
    P[m] = p*np.sqrt(.5)
    if N + 1 > m: P[m + 1] = t*np.sqrt(2*m + 3)*P[m]
    for n in range(m + 2, N + 2):
        a = np.sqrt((4*n*n - 1)/(n*n - m*m)); b = np.sqrt(((n - 1)**2 - m*m)/(4*(n - 1)**2 - 1))
        P[n] = a*(t*P[n - 1] - b*P[n - 2])
    D = np.zeros((N + 1, len(t)))                      # (1-t^2) dP/dt
    for n in range(m, N + 1):
        c = np.sqrt((2*n + 1)/(2*n - 1)*(n*n - m*m)) if n > m else 0.
        D[n] = -n*t*P[n] + c*(P[n - 1] if n > m else 0)
    return P[m:N + 1], D[m:N + 1]
class Sol:
    def __init__(s, gap, m, N=None):
        s.gap, s.m = gap, m; s.al = np.arccosh(1 + gap); s.c = np.sinh(s.al); s.N = N or int(34/s.al) + 12
        s.mm = [m, m, m + 1] + ([m - 1] if m else [])
        s.n0 = np.cumsum([0] + [2*(s.N - k + 1) for k in s.mm])
    def har(s, k, xi, t):
        """each harmonic basis function of order k: value, d/dz, d/dr. xi, t arrays (npt). returns 3 arrays (nb, npt)"""
        c = s.c; n = np.arange(k, s.N + 1)[:, None] + .5; P, D = leg(k, s.N, t); si = np.sqrt(1 - t*t)
        g = np.cosh(xi) - t; e = lambda y: np.exp(y)
        den = 1 - e(-2*n*s.al)
        S1 = (e(n*(xi - s.al)) - e(-n*(xi + s.al)))/den; C1 = n*(e(n*(xi - s.al)) + e(-n*(xi + s.al)))/den
        S2 = (e(-n*xi) - e(n*(xi - 2*s.al)))/den; C2 = -n*(e(-n*xi) + e(n*(xi - 2*s.al)))/den
        S = np.concatenate([S1*P, S2*P]); Sx = np.concatenate([C1*P, C2*P])
        Dn = -np.concatenate([S1*D, S2*D])/si          # d/deta = -sin * d/dt
        q = np.sqrt(g); f = q*S; fx = q*Sx + np.sinh(xi)/(2*q)*S; fe = q*Dn + si/(2*q)*S
        ch, sh = np.cosh(xi), np.sinh(xi)
        xz, xr, ez, er = (1 - ch*t)/c, -sh*si/c, -sh*si/c, (ch*t - 1)/c
        return f, fx*xz + fe*ez, fx*xr + fe*er
    def rows(s, xi, t):
        """basis -> [Q, Qz, Qr, a=(uz), uz_z, uz_r, ur, ur_z, ur_r, uf, uf_z, uf_r] amplitudes, (nq, nb, npt)"""
        g = np.cosh(xi) - t; z = s.c*np.sinh(xi)/g; r = s.c*np.sqrt(1 - t*t)/g
        o = np.zeros((12, s.n0[-1], len(t))); H = [s.har(k, xi, t) for k in s.mm]; I = [slice(s.n0[i], s.n0[i + 1]) for i in range(len(s.mm))]
        q, qz, qr = H[0]; o[0, I[0]], o[1, I[0]], o[2, I[0]] = q, qz, qr
        o[3, I[0]], o[4, I[0]], o[5, I[0]] = z*q/2, (q + z*qz)/2, z*qr/2
        for j in range(3): o[3 + j, I[1]] = H[1][j]
        o[6, I[0]], o[7, I[0]], o[8, I[0]] = r*q/2, r*qz/2, (q + r*qr)/2
        for j in range(3):
            o[6 + j, I[2]] = H[2][j]/(2 if s.m else 1)
            if s.m: o[6 + j, I[3]] = H[3][j]/2; o[9 + j, I[2]] = H[2][j]/2; o[9 + j, I[3]] = -H[3][j]/2
        return o, z, r
    def solve(s, mot, drop=False):
        """mot: 'z', 'x' (unit speed), 'ty' (unit turning about y through the centre). z needs m=0, others m=1"""
        t, w = np.polynomial.legendre.leggauss(s.N + 30); R = []; b = []
        for side in (0, 1):
            xi = np.full_like(t, s.al*side); o, z, r = s.rows(xi, t); g = np.cosh(xi) - t; h = z - np.cosh(s.al)
            # rigid speeds: x: ur = 1, uf = -1. turning about y: u = (h, 0, -x): ur = h, uf = -h, uz = -r
            uz = {'z': 1 + 0*r, 'x': 0*r, 'ty': -r}[mot]*side; ur = {'z': 0*r, 'x': 1 + 0*r, 'ty': h}[mot]*side
            div = o[4] + o[8] + (o[6] + s.m*o[9])/r
            q = np.sqrt(w)
            L = [(o[3], uz, g**.5), (o[6], ur, g**.5)] + ([(o[9], -ur, g**.5)] if s.m else [])
            if not (drop and side): L.append((div, 0*r, g**-.5*s.c))
            for A, y, k in L: R.append((A*(q*k)).T); b.append(y*q*k)
        A = np.concatenate(R); b = np.concatenate(b); d = np.sqrt((A*A).sum(0)); d[d == 0] = 1
        x, *_ = np.linalg.lstsq(A/d, b, rcond=1e-15); s.res = np.abs(A/d@x - b).max(); s.x = x/d; s.mot = mot; return s
    def amp(s, xi, t):
        o, z, r = s.rows(xi, t); return np.einsum('ibp,b->ip', o, s.x), z, r
    def force(s, frac=.5, n=None):
        """force and turning moment about the ball's centre that the fluid gives the ball, through the surface xi = frac*al (0: the wall)"""
        t, w = np.polynomial.legendre.leggauss(n or 2*s.N + 60); xi = np.full_like(t, frac*s.al); a, z, r = s.amp(xi, t); m = s.m
        g = np.cosh(xi) - t; nz, nr = -(1 - np.cosh(xi)*t)/g, np.sinh(xi)*np.sqrt(1 - t*t)/g        # away from the ball
        dA = s.c**2/g**2*w; p = a[0]; ez, er, ef = a[4], a[8], (a[6] + m*a[9])/r
        zr = a[5] + a[7]; zf = a[10] - m*a[3]/r; rf = a[11] - a[9]/r - m*a[6]/r
        fz = -p*nz + 2*ez*nz + zr*nr; fr = -p*nr + 2*er*nr + zr*nz; ff = zf*nz + rf*nr
        if m == 0: return (2*np.pi*dA*fz).sum(), 0.
        h = z - np.cosh(s.al)
        return (np.pi*dA*(fr - ff)).sum(), (np.pi*dA*(h*(fr - ff) - r*fz)).sum()
    def field(s, X):
        """speeds and speed slopes G[i,j] = d_j u_i at points X (n,3); ball's centre above the origin"""
        X = np.atleast_2d(X); rr = np.hypot(X[:, 0], X[:, 1]); rr = np.maximum(rr, 1e-9); z = X[:, 2]; c = s.c
        q = np.hypot(rr, z - c); Q = np.hypot(rr, z + c); xi = np.log(Q/q); t = (rr**2 + z**2 - c*c)/(q*Q); t = np.clip(t, -1 + 1e-15, 1 - 1e-15)
        _, i, j = np.unique(np.stack([rr, z], 1).round(11), axis=0, return_index=True, return_inverse=True)        # one meridian is enough
        a = np.concatenate([s.amp(xi[i[k:k + 300]], t[i[k:k + 300]])[0] for k in range(0, len(i), 300)], 1)[:, j.ravel()]; m = s.m; cf, sf = X[:, 0]/rr, X[:, 1]/rr; Cm, Sm = (cf, sf) if m else (1., 0*sf)
        u = np.stack([a[6]*Cm*cf - a[9]*Sm*sf, a[6]*Cm*sf + a[9]*Sm*cf, a[3]*Cm], 1)
        L = np.zeros((len(X), 3, 3))                    # in r, f, z axes: L[i,j] = grad_j u_i
        L[:, 0, 0] = a[8]*Cm; L[:, 0, 1] = -(m*a[6] + a[9])*Sm/rr; L[:, 0, 2] = a[7]*Cm
        L[:, 1, 0] = a[11]*Sm; L[:, 1, 1] = (m*a[9] + a[6])*Cm/rr; L[:, 1, 2] = a[10]*Sm
        L[:, 2, 0] = a[5]*Cm; L[:, 2, 1] = -m*a[3]*Sm/rr; L[:, 2, 2] = a[4]*Cm
        T = np.zeros((len(X), 3, 3)); T[:, 0, 0] = cf; T[:, 0, 1] = -sf; T[:, 1, 0] = sf; T[:, 1, 1] = cf; T[:, 2, 2] = 1
        return u, np.einsum('pia,pab,pjb->pij', T, L, T), a[0]*Cm
def brenner(gap):
    a = np.arccosh(1 + gap); n = np.arange(1, int(40/a) + 5); k = 2*n + 1
    f = n*(n + 1)/((2*n - 1)*(2*n + 3))*((2*np.sinh(k*a) + k*np.sinh(2*a))/(4*np.sinh((n + .5)*a)**2 - k*k*np.sinh(a)**2) - 1) if a*k.max() < 700 else np.nan
    return 4/3*np.sinh(a)*f.sum()
if __name__ == '__main__':
    import sys, time
    for gap in [float(v) for v in sys.argv[1:]] or [.1]:
        t0 = time.time(); S0 = Sol(gap, 0).solve('z'); print('gap', gap, 'N', S0.N, 'res', '%.1e' % S0.res)
        print('  towards', *['%.10f' % (-S0.force(f)[0]/6/np.pi) for f in (0, .3, .7, 1)], 'Brenner %.10f' % brenner(gap))
        X = Sol(gap, 1).solve('x'); T = Sol(gap, 1).solve('ty'); print('  res %.1e %.1e' % (X.res, T.res))
        for f in (0, .3, .7, 1):
            fx, tx = X.force(f); ft, tt = T.force(f); print('  along %.10f  turning %.10f  cross %.10f %.10f' % (-fx/6/np.pi, -tt/8/np.pi, tx, ft))
        Y = Sol(gap, 1).solve('x', drop=True); print('  planted, no divergence told on the ball: towards %.5f along %.5f' % (-Sol(gap, 0).solve('z', drop=True).force(.5)[0]/6/np.pi, -Y.force(.5)[0]/6/np.pi))
        print('  near-contact formulas: along %.4f turning %.4f' % (-8/15*np.log(gap) + .9588, -.4*np.log(gap) + .3817), ' %.0f s' % (time.time() - t0))
