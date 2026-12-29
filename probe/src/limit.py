"""largest curvature with least volume ratio (to 1.35 coats out) over .3, and the one that folds, by cell, wave, thickness; both phases"""
import numpy as np
from bend import least
K = [.1 * i for i in range(2, 19)]
for half in ((2., 1., .15), (2., 1., .05)):
    for h in (1., .5):
        for lam in (8., 4., 2.):
            k = 2 * np.pi / lam; r = [np.array(least(half, h, k, K, ph)).reshape(-1, 3)[:, 1] for ph in (0, np.pi / 4, np.pi / 2)]; m = np.min(r, 0); f = lambda v: next((np.interp(-v, -m[i:i + 2], K[i:i + 2]) for i in range(len(K) - 1) if m[i] >= v > m[i + 1]), np.nan); a, b = f(.3), f(0.); print('thick %.1f cell %.1f wave %.0f: over .3 up to K %.2f (radius %.2f cells, slope %.2f, speed %.1f %% of wave) ; folds at %.2f' % (2 * half[2], h, lam, a, 1 / a / h, a / k, 50 * (a / k)**2, b), flush=True)
