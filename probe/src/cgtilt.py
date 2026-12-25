"""CG steps of the star + chain sweep on the slab with an uneven lower wall, beside a direct solve in the kernel of the rows."""
import sys, numpy as np, time
from tilt3 import Tilt, tri, chain
def cg(s, P, b, xd, tol=1e-8, mx=600):
    def cyc(r):
        x = np.zeros_like(r)
        for C, Y, _ in P + P[::-1]: x[C] += Y @ (Y.T @ (r[C] - s.Ks[C] @ x))
        return x
    x = np.zeros_like(b); r = b.copy(); z = cyc(r); p = z.copy(); g = g0 = r @ z; k = 0
    while k < mx and g > tol ** 2 * g0: Kp = s.Ks @ p; a = g / (p @ Kp); x += a * p; r -= a * Kp; z = cyc(r); g1 = r @ z; p = z + g1 / g * p; g = g1; k += 1
    d = x - xd; return k, np.sqrt((d @ (s.Ks @ d)) / (xd @ (s.Ks @ xd)))
n = int(sys.argv[1])
for nm, sl, e0, c in (('even', 0, 1e-6, .6), ('axis', 1e-6, 1e-6, 0), ('oblique', 1e-4, 1e-4, .6), ('oblique', 1e-6, 1e-6, .6), ('oblique', 1e-6, 1e-7, .6), ('oblique', 1e-8, 1e-8, .6)):
    hf = lambda x, y: (e0 + sl * (tri(x, n)[0] + c * tri(y, n)[0]), sl * tri(x, n)[1], c * sl * tri(y, n)[1]); s = Tilt(n, hf, e0 + (.5 + .5 * c) * n * sl, [1.0, .63]); st = s.stars(); ch = [chain(s, a, j, r) for a in (0, 1) for j in range(n) for r in (1, 2)]
    f = np.random.default_rng(1).standard_normal(s.N); Z = s.Z; H = Z.T @ (s.Ks @ Z); w, q = np.linalg.eigh(H)
    P = st + ch; M = np.zeros((s.N, 0))
    b = f; xd = Z @ (q @ ((q.T @ (Z.T @ b)) / w))
    # through-flow (held by no patch) taken out of the load and the answer: work with loads made of patch fields
    y = np.zeros(s.N)
    rng = np.random.default_rng(2)
    for C, Y, _ in P: y[C] += Y @ rng.standard_normal(Y.shape[1])
    b = s.Ks @ y; out = []
    for lab, Q in (('stars', st), ('stars + chains', P)): out.append('%s %d steps, error %.0e' % ((lab,) + cg(s, Q, b, y)))
    print('n %d %-8s slope %.0e least %.0e: ' % (n, nm, sl, e0), '; '.join(out), flush=True)
