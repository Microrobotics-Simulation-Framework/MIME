"""Drag on a sphere (radius a) moving along the line of centres inside a fixed sphere (radius b), centres e apart. Bispherical series, mu = U = 1."""
import mpmath as mp
def drag(a, b, e, digits=40, tol=1e-14, full=False):
    mp.mp.dps = digits; a, b, e = mp.mpf(a), mp.mpf(b), mp.mpf(e)
    z2 = (b*b - a*a + e*e) / (2*e) ; z1 = z2 - e               # centres on the axis: outer z2, inner z1 = z2 - e
    c = mp.sqrt(z1*z1 - a*a); al = mp.asinh(c/a); be = mp.asinh(c/b)
    S = mp.mpf(0); n = 0
    while True:
        n += 1; p, q = n - mp.mpf(1)/2, n + mp.mpf(3)/2
        k = -c*c/2 * mp.mpf(n*(n+1)) / (2*(2*n+1)) * mp.sqrt(2)
        g = k*(2*mp.exp(-p*al)/(2*n-1) - 2*mp.exp(-q*al)/(2*n+3)); dg = k*(-p*2*mp.exp(-p*al)/(2*n-1) + q*2*mp.exp(-q*al)/(2*n+3))
        # unknown coefficients of e^{p(x-al)}, e^{-p(x-be)}, e^{q(x-al)}, e^{-q(x-be)}
        row = lambda x: [mp.exp(p*(x-al)), mp.exp(-p*(x-be)), mp.exp(q*(x-al)), mp.exp(-q*(x-be))]
        drow = lambda x: [s*v for s, v in zip((p, -p, q, -q), row(x))]
        X = mp.lu_solve(mp.matrix([row(al), drow(al), row(be), drow(be)]), mp.matrix([g, dg, 0, 0]))
        t = (2*n+1) * 2 * (X[0]*mp.exp(-p*al) + X[2]*mp.exp(-q*al)); S += t
        if n > 5 and abs(t) < tol*abs(S): break
    F = abs(2*mp.sqrt(2)*mp.pi/c*S)
    return (float(F), n) if full else float(F)
if __name__ == '__main__':
    import math
    l = 3/7; print('concentric', 6*math.pi*3*(1-l**5)/(1-9*l/4+5*l**3/2-9*l**5/4+l**6))
    for e in (1e-2, .5, 1, 2, 3, 3.5, 3.9, 3.99, 3.999):
        F, n = drag(3, 7, e, full=True); g = 4-e; Re = 3*7/(7-3)
        print(e, F, drag(3, 7, e, tol=1e-9), n, 'F*g/(6 pi Re^2)', F*g/(6*math.pi*Re**2))
