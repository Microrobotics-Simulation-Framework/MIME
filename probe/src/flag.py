"""Does the law as this code uses it (assembled on one edge) hold a jump?  6th differences of ln(force) and of the scaled stiffness along ln(gap); threshold from rounding only.  Planted: a cap (pressure times 1 - 1e-10 below a gap) and a floor (the gap's slope changed by 1e-10 below a gap); 400 random places each"""
import numpy as np, json, sys
import law as La
C6 = np.array([1, -6, 15, -20, 15, -6, 1.]); X = np.array([[0., 0.], [1., 0.]]); E = np.array([[0, 1]]); eps = 2.2e-16
def curves(s, mode, size, at, lo, hi, n):
    l = La.Law(X, E, [(np.zeros(2), np.array([0., 1.]))], 1., s, 6, mode, size, at); g = np.exp(np.linspace(np.log(lo * s), np.log(hi * s), n)); F, K = np.empty(n), np.empty(n)
    for i, q in enumerate(g): G, R = l.deriv(np.array([[0., q], [1., q]])); F[i] = -G[2:].sum(); v = R @ np.r_[0, 0, 1., 1.]; K[i] = v @ v
    return g, F, K
def measure(g, F, K, s):
    z = g / s; r = K * g / F; o = []
    for y, c in ((np.log(F), 1 + np.abs(np.log(F)) + r), (r, r * (3 + r))): d = np.abs(np.convolve(y, C6, 'valid')); t = 256 * eps * np.convolve(c, np.ones(7) / 7, 'valid'); o.append(float((d / t).max()))
    return max(o)
if __name__ == '__main__':
    r = np.random.default_rng(5); out = {}
    for mode in ('law', 'cap', 'floor'):
        for size in ((0.,) if mode == 'law' else (1e-10, 1e-12, 1e-14)):
            m = []
            for _ in range(400): s = 10 ** r.uniform(-6, -2); at = 10 ** r.uniform(-2, 1); m.append(measure(*curves(s, mode, size, at, at / 1.3, at * 1.3, 500), s))
            out[f'{mode} {size:g}'] = [int((np.array(m) > 1).sum()), float(min(m)), float(max(m))]; print(mode, size, 'flagged', out[f'{mode} {size:g}'], flush=True)
    json.dump(out, open(sys.argv[1], 'w'))
