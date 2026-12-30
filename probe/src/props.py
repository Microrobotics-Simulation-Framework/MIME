"""props.py SCENE a key=value: jumps (81 places .001 apart along the path), own slope against differences, condition number, conjugate-gradient steps with every body's grid solved together exactly and the room apart, functions at a point"""
import sys, json, os, numpy as np, scipy.linalg as la, multi as m, go
from multi import held, EPS
name, a = sys.argv[1], float(sys.argv[2]); o = dict(v.split('=') for v in sys.argv[3:]); step = float(o.pop('step', .001)); n = int(o.pop('n', 81)); mid = float(o.pop('mid', 0)); what = o.pop('what', 'jgc'); m.KF = int(o.pop('KF', 11)); s, pose, _, _ = go.scene(name, dict(o, q=0)); C0 = pose(0.); mov = -1 if name in ('strand', 'three', 'pair') else 0; way = np.array([1, 1.]) / 2**.5 if name == 'pair' else np.array([1., 0]); k0 = 3 * (len(C0) + mov if mov < 0 else 0)
def at(q): C = C0 + 0 * q; C[mov, :2] = C[mov, :2] + q * way; return C
def J(q): return held(s, at(q), a)
if 'j' in what:
    Q = mid + step * (np.arange(n) - (n - 1) / 2); F = np.array([np.r_[np.diag(J(q))[k0:k0 + 3], s.nun] for q in Q]); x = np.linspace(-1, 1, n); out = []
    for i in range(3): p = np.polynomial.chebyshev.Chebyshev.fit(x, F[:, i], 14); r = F[:, i] - p(x); d = np.diff(F[:, i], 2); out.append((abs(r).max() / abs(F[:, i]).max(), abs(np.diff(r)).max() / abs(F[:, i]).max()))
    ev = np.flatnonzero(np.diff(F[:, 3])); print('jump: off a smooth curve, and largest step of that, share of the force', ['%.1e %.1e' % z for z in out], 'places where functions come or go', len(ev), 'unknowns', int(F[:, 3].min()), int(F[:, 3].max()))
if 'g' in what:
    for q in (mid + .0137, mid + .0613):
        s.rho, s.rb = a or 1., 0.; X, Y, A, fr = held(s, at(q), a, full=True); s.rho = a or 1.; _, _, dM, dK = s.assemble(at(q + 1j * EPS)); g = Y.T @ ((dM if a else 0) + dK) @ Y; e = []
        for h in (1e-3, 1e-4, 1e-5): e.append((J(q + h) - J(q - h)) / 2 / h)
        d = np.diag(X)[k0:k0 + 3]; print('slope at', q, 'own', np.diag(g)[k0:k0 + 3].round(5), 'own less differences (steps 1e-3, 1e-4, 1e-5), share of the force a unit of way', [(abs(np.diag(z - g)[k0:k0 + 3]) / abs(d)).max().round(8) for z in e], 'share of the slope', [(abs(np.diag(z - g)[k0:k0 + 3]) / (abs(np.diag(g)[k0:k0 + 3]) + 1e-9)).min().round(7) for z in e])
if 'c' in what:
    X, Y, A, fr = held(s, at(mid), a, full=True); B = A[np.ix_(fr, fr)]; d = np.diag(B)**-.5; B = B * d * d[:, None]; w = np.linalg.eigvalsh((B + B.T) / 2); b = -(A[np.ix_(fr, s.told[[k0]])][:, 0]) * d; ring = fr < s.r0; L1, L2 = la.cho_factor(B[np.ix_(ring, ring)]), la.cho_factor(B[np.ix_(~ring, ~ring)])
    def pcg(P):
        x = 0 * b; r = b.copy(); z = P(r); p = z; g = r @ z; n = 0; t = np.linalg.solve(B, b); e0 = t @ B @ t
        while n < 4000 and (x - t) @ B @ (x - t) > 1e-12 * e0: q = B @ p; al = g / (p @ q); x = x + al * p; r = r - al * q; z = P(r); g1 = r @ z; p = z + g1 / g * p; g = g1; n += 1
        return n
    def two(r): z = 0 * r; z[ring] = la.cho_solve(L1, r[ring]); z[~ring] = la.cho_solve(L2, r[~ring]); return z
    print('unknowns', len(fr), 'condition %.1e' % (w[-1] / w[0]), 'steps to 1e-6 in the energy norm: own scale', pcg(lambda r: r), 'rings exact, room exact, apart', pcg(two), 'at a point', s.per_point, 'points', sum(s.npt))
