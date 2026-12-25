"""Force error of a panel body to first order in the wall's displacement, without solving on a kinked wall:
the force's response to smooth radial waves of the true disc (solved to rounding), applied to the panel body's
radial displacement.  Use: f2s.py [ECC]"""
import sys
import numpy as np
import w2
import f2


def wavy_points(c, k, eps, kind, n=720):
    t = 2 * np.pi * (np.arange(n) + 0.5) / n
    r = 1 + eps * (np.cos(k * t) if kind == 0 else np.sin(k * t))
    return np.stack((c[0] + r * np.cos(t), c[1] + r * np.sin(t)), 1)


def main():
    ecc = float(sys.argv[1]) if len(sys.argv) > 1 else 0.36
    c = (ecc * np.cos(0.6), ecc * np.sin(0.6))
    kw = dict(ni=220, no=260, rin=0.8)
    F0, r0 = f2.force(wavy_points(c, 0, 0.0, 0), c, **kw)
    KM = 28; eps = 2e-4
    L = np.zeros((KM + 1, 2, 2)); worst = 0.0
    for k in range(KM + 1):
        for kind in (0, 1):
            if k == 0 and kind == 1:
                continue
            Fp, rp = f2.force(wavy_points(c, k, eps, kind), c, **kw); Fm, rm = f2.force(wavy_points(c, k, -eps, kind), c, **kw)
            L[k, kind] = (Fp - Fm) / (2 * eps); worst = max(worst, rp, rm)
    nF = np.linalg.norm(F0)
    print('F2S gap %.2f: force (%.10f, %.10f), wall residual on the disc %.1e, worst on the waves %.1e | response to wave k = 0, 4, 8, 16, 24, 28 (relative, per unit amplitude): %s'
          % (3 - ecc - 1, F0[0], F0[1], r0, worst, ' '.join('%.2e' % (np.linalg.norm(L[k]) / nF) for k in (0, 4, 8, 16, 24, 28))))
    # check of the response itself: radius + 1e-6 (the direct solves of f2 gave 2.181 and 6.06 per unit)
    print('F2S response to a uniform growth of the radius: %.4f per unit' % (np.linalg.norm(L[0, 0]) / nF))
    s, w = np.polynomial.legendre.leggauss(48)
    for d in (1, 2, 3, 4, 6, 8):
        prev = None; row = []
        for K in (4, 8, 16, 32, 64):
            dF = np.zeros(2); area = 0.0; dmax = 0.0
            for q in range(K):
                p = w2.to_poly(w2.Arc(0, 0, 1.0, 1.0, 0.3 + 2 * np.pi * q / K, 0.3 + 2 * np.pi * (q + 1) / K), d)
                X, Y = p.body(s); dX, dY = p.dbody(s)
                r = np.hypot(X, Y); th = np.arctan2(Y, X); dth = (X * dY - Y * dX) / (r * r)
                dn = r - 1.0; dmax = max(dmax, np.abs(dn).max())
                area += np.sum(w * 0.5 * (X * dY - Y * dX))
                for k in range(KM + 1):
                    ck = np.sum(w * dn * np.cos(k * th) * dth) / (np.pi if k else 2 * np.pi)
                    sk = np.sum(w * dn * np.sin(k * th) * dth) / np.pi
                    dF += ck * L[k, 0] + sk * L[k, 1]
            e = np.linalg.norm(dF) / nF; ea = abs(area - np.pi) / np.pi
            row.append('K=%d: %.2e (area %.2e, wall off by %.1e)%s' % (K, e, ea, dmax, '' if prev is None else ' falls %.1f' % (prev / e)))
            prev = e
        print('F2S d=%d ' % d + ' | '.join(row))


if __name__ == '__main__':
    main()
