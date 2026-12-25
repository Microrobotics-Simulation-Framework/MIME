"""acases.py: placements by name. Families: casetab (n*, m*, x*, o*), cases3 (letter, pose, shift, L), cases2 with prefix u (u_f4: half-widths 1.85, .85, .35; u_f0h: the same at h 1/2; u_f4w: at h 2; u_b0m: births),
and 60 fresh ones, q00 to q59: seed 71225; off uniform (60, 3), then d normal (60, 3) made unit; gap by index i mod 3 (.1, .03, .01), levels 3 + (i // 3) mod 4.
t3 to t12: outer sphere centred at (s, s, s), s = 10^-3 to 10^-12: three caps of depth s, each over the four cells round a lattice vertex, gap .03.
w0 to w5: line of centres along a lattice axis (+x, -x, +y, ...), gaps .03 and .01 in turn, off of q40 to q45."""
import numpy as np, casetab, cases3, cases2
_g = np.random.default_rng(71225); OFF = _g.random((60, 3)); DIR = _g.standard_normal((60, 3)); DIR /= np.linalg.norm(DIR, axis=1)[:, None]
def case(k):
    h, hw = 1., None
    if k[0] == 'q':
        i = int(k[1:]); gap = (.1, .03, .01)[i % 3]; off, d, ecc, L = OFF[i], DIR[i], 4 - gap, 3 + (i // 3) % 4
    elif k[0] == 't': off, d, ecc, L = np.full(3, 10.**-int(k[1:])), DIR[0], 3.97, 3
    elif k[0] == 'w': i = int(k[1:]); off, L = OFF[40 + i], 3; d = np.roll([1. - 2 * (i % 2), 0., 0.], i // 2); ecc = 4 - (.03, .01)[i % 2]
    elif k.startswith('u_'):
        q = k[2:]
        if q[-1] in 'hw': h, q = dict(h=.5, w=2.)[q[-1]], q[:-1]
        c = cases2.CASES[q]; off, d, ecc, L, hw = np.array(c['off']), np.array(c['d']), c['ecc'], 3, (1.85, .85, .35)
    elif k in casetab.CASES: c = casetab.CASES[k]; off, d, ecc, L = np.array(c['off'], float), np.array(c['d'], float), c['ecc'], 3
    else: c = cases3.case(k); off, d, ecc, L = c['off'], c['d'], c['ecc'], c['L']
    nest = c['nest'] if k not in casetab.CASES and k[0] not in 'qutw' else off + (ecc + 3 + (4 - ecc) / 2) * d
    return dict(off=off, d=d, ecc=float(ecc), gap=float(4 - ecc), L=L, h=h, hw=list(hw or [3 * h / 2**j for j in range(1, L + 1)]), nest=nest)
