"""random field of thin discs round a disc of radius 1 in a round container (radius RC).  The disc's centre runs along y = 0 from -XM to XM; every thin disc keeps at least GMIN from the swept disc, from the others and 0.3 from the container."""
import numpy as np
RC, XM, GMIN = 4., 1., .01
def field(seed, n):
    """nested: the first n of one list.  Every 5th: exactly GMIN from the disc's swept band; every 5th: exactly GMIN from an earlier one; the rest anywhere, centres |x| < 2.4"""
    rng = np.random.default_rng(seed); S = []
    gap = lambda c, r: (np.hypot(c[0] - np.clip(c[0], -XM, XM), c[1]) - 1 - r)
    def ok(c, r, e=1e-12): return np.hypot(*c) + r < RC - .3 and gap(c, r) >= GMIN - e and all(np.hypot(c[0] - a, c[1] - b) - r - q >= GMIN - e for a, b, q in S)
    while len(S) < n:
        k = len(S) % 5; r = rng.uniform(.05, .1); m = 0
        while m < 100000:
            m += 1
            if k == 0: c = (rng.uniform(-XM, XM), rng.choice([-1, 1]) * (1 + GMIN + r))
            elif k == 1 and S: a, b, q = S[-1 if m < 200 else rng.integers(len(S))]; t = rng.uniform(0, 2 * np.pi); d = r + q + GMIN; c = (a + d * np.cos(t), b + d * np.sin(t))
            else: c = (rng.uniform(-2.4, 2.4), rng.uniform(-2.4, 2.4))
            if ok(c, r): break
        S.append((float(c[0]), float(c[1]), float(r)))
    return S
