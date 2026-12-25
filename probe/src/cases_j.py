"""cases_j.py: nested finer regions that share faces. scene('join:i'): 2 or 3 regions, a common face in 1, 2 or 3 directions, the shared faces at one side, both kinds of bodies"""
import numpy as np
import cases_s as c
SEED = 660317


def scene(name):
    fam, i = name.split(':'); i = int(i); r = np.random.default_rng([SEED, i]); u = r.uniform; g, near, w = c.body(r, i, u(-1.4, 1.4, 3)); m = int(r.integers(3, 6)); L = 2 + i // 2 % 2; n = 1 + i % 3
    o = c.about(r, near, m); g.L = L; g.o.append(2 * o); g.n.append(2 * m); D = r.permutation(3)[:n]; S = r.integers(0, 2, 3)
    for j in range(2, L + 1):
        a, q = g.o[-1], g.n[-1]; k = np.clip(np.round((near + 8) * 2**(j - 1) - 2).astype(int), a + 1, a + q - 5)
        for d in D: k[d] = a[d] if S[d] == 0 else a[d] + q - 4
        g.o.append(2 * k); g.n.append(8)
    return g, (-2, 2), w + ', %d regions with a common face in %d directions' % (L, n), False
