"""gcase.py: the cases. Two spheres (radii 3 and 7), a point 'off', a direction 'd', the gap and the number of levels."""
import re, functools, numpy as np
import casetab, cases3
CN = np.array([(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)])
GAPS = (.1, .03, .01)
def fresh(n=60, seed=90177): g = np.random.default_rng(seed); o = g.random((n, 3)); d = g.standard_normal((n, 3)); return o, d / np.linalg.norm(d, axis=1)[:, None]
def regions(off, d, ecc, L, m=3.):
    org = -8 * np.ones(3); mid = off + (ecc + 3 + (4 - ecc) / 2) * d; o, n = [np.zeros(3, int)], [16]
    for k in range(1, L + 1):
        hp = 1 / 2**(k - 1); hw = m / 2**k; lo = np.floor((mid - hw - org) / hp).astype(int); hi = np.ceil((mid + hw - org) / hp).astype(int); M = min(int((hi - lo).max()), n[-1]); lo = np.clip(lo, o[-1], o[-1] + n[-1] - M); o.append(2 * lo); n.append(2 * M)
    return o, n
@functools.lru_cache(None)
def near(kind, p, L=3):
    """a pose moved by under a tenth of a cell so that a sphere passes exactly through a hanging corner on a region's face (kind h) or touches a lattice edge inside it (kind e). Gives (off, d, ecc, unit step, cell size)"""
    O, D = fresh(12, 4411); off, d = O[p], D[p]; ecc = 3.97; reg = regions(off, d, ecc, L); best = []
    for k in range(1, L + 1):
        hk = 1 / 2**k; o, n = reg[0][k], reg[1][k]; I = np.array(np.meshgrid(*[np.arange(n + 1)] * 3, indexing='ij')).reshape(3, -1).T; I = I[((I == 0) | (I == n)).any(1)]
        if kind == 'h':
            J = I + o; I = J[(J % 2 != 0).any(1)]; X = -8 + hk * I                         # corners of fine cells on the region's face that are no corner of the coarser one
            for s, (c, r) in enumerate(((off + ecc * d, 3.), (off, 7.))):
                v = X - c; q = np.linalg.norm(v, axis=1); t = np.argsort(abs(q - r))[:3]
                for i in t: best.append((abs(q[i] - r) / hk, k, s, tuple(X[i]), tuple((q[i] - r) * v[i] / q[i]), tuple(v[i] / q[i])))
        else:
            for a in range(3):
                b = [j for j in range(3) if j != a]; Y = np.array(np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing='ij')).reshape(2, -1).T + o[b]
                for s, (c, r) in enumerate(((off + ecc * d, 3.), (off, 7.))):
                    v = -8 + hk * Y - c[b]; q = np.linalg.norm(v, axis=1); f = ((c[a] + 8) / hk) % 1; ok = 0 <= (c[a] + 8) / hk - o[a] < n and .2 < f < .8
                    if ok:
                        i = np.argmin(abs(q - r)); w = np.zeros(3); w[b] = v[i] / q[i]; best.append((abs(q[i] - r) / hk, k, s, (), tuple((q[i] - r) * w), tuple(w)))
    for z in sorted(best):
        of = off + np.array(z[4]); a, b = regions(of + 1e-3 * np.array(z[5]), d, ecc, L), regions(of - 1e-3 * np.array(z[5]), d, ecc, L)
        if all((x == y).all() and (x == w).all() for x, y, w in zip(a[0], b[0], reg[0])) and a[1] == b[1] == reg[1]: return of, d, ecc, np.array(z[5]), 1 / 2**z[1], z[:4]
    raise ValueError('no place')
def case(c):
    if c in casetab.CASES: q = casetab.CASES[c]; off, d, ecc, L = np.array(q['off'], float), np.array(q['d'], float), q['ecc'], 3
    elif m := re.fullmatch(r'r(\d+)', c):                                             # 60 fresh poses: gap and levels run through all 12 pairs
        i = int(m[1]); O, D = fresh(); off, d = O[i], D[i]; ecc = 4 - GAPS[i % 3]; L = 3 + (i // 3) % 4
    elif m := re.fullmatch(r'(h|e)(\d+)([mp]\d+|z)', c):                               # h0m6: 1e-6 of a cell on one side; p: on the other; z: exactly
        off, d, ecc, w, hk, _ = near(m[1], int(m[2])); t = 0. if m[3] == 'z' else (1 if m[3][0] == 'p' else -1) * 10.**-int(m[3][1:]); off = off + t * hk * w; L = 3
    elif m := re.fullmatch(r's(\d+)L(\d)g(\d+)', c):                                  # thin films: the gap in thousandths of the finest cell
        O, D = fresh(12, 4411); off, d = O[int(m[1])], D[int(m[1])]; L = int(m[2]); ecc = 4 - int(m[3]) / 1000 / 2**L
    elif m := re.fullmatch(r'q(\d+)s(\d)L(\d)', c):                                    # a second set of lattice shifts
        off, d = cases3.OFF[int(m[1])] + (.03, .11, .29)[int(m[2]) - 1] * np.array([1., .6180339887498949, .4142135623730951]), cases3.DIR[int(m[1])]; ecc, L = 3.97, int(m[3])
    elif c in ('u4', 'u0'):                                                           # two placements from another set (seed 12250245), region half-widths 1.85 .85 .35; u0 with the lattice halved
        g = np.random.default_rng(12250245); O, D = g.random((10, 3)), g.standard_normal((10, 3)); D /= np.linalg.norm(D, axis=1)[:, None]; i = int(c[1]); return dict(off=O[i], d=D[i], ecc=3.97, L=3, h=1. if i else .5, hw=(1.85, .85, .35))
    else: q = cases3.case(c); off, d, ecc, L = q['off'], q['d'], q['ecc'], q['L']
    return dict(off=off, d=d, ecc=float(ecc), L=L)
if __name__ == '__main__':
    for k in 'he':
        for p in range(4): print(k, p, near(k, p)[5], near(k, p)[4])
