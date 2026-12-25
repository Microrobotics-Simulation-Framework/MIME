"""Fresh placements: seed 12250245. f0..f5 gap 0.03, n0..n2 gap 2, c0 concentric (gap 4)."""
import numpy as np
_g = np.random.default_rng(12250245)
_o, _d = _g.random((10, 3)), _g.standard_normal((10, 3))
_d /= np.linalg.norm(_d, axis=1)[:, None]
CASES = {('f%d' % i if i < 6 else 'n%d' % (i - 6)): dict(off=_o[i].tolist(), d=_d[i].tolist(), ecc=3.97 if i < 6 else 2.0) for i in range(9)}
CASES['c0'] = dict(off=_o[9].tolist(), d=_d[9].tolist(), ecc=0.0)


def _birth(i):
    """case f_i moved a little so that the vertex (multiple of 1/4) of the outer wall nearest to the gap lies on the outer sphere; m: 2.5e-10 inside (a new piece), p: outside."""
    c = CASES['f%d' % i]
    o, d = np.array(c['off']), np.array(c['d'])
    g = o + 7 * d
    q0 = np.round(4 * g) / 4
    Q = q0 + np.stack(np.meshgrid(*3 * [np.arange(-1, 2) / 4], indexing='ij'), -1).reshape(-1, 3)
    q = Q[np.argmin(abs(np.linalg.norm(Q - o, axis=1) - 7) + .2 * np.linalg.norm(Q - g, axis=1))]
    n = (q - o) / np.linalg.norm(q - o)
    for t, s in (('m', 2.5e-10), ('p', -2.5e-10)):
        CASES['b%d%s' % (i, t)] = dict(off=(q - (7 - s) * n).tolist(), d=c['d'], ecc=c['ecc'], vertex=q.tolist())


for _i in range(4):
    _birth(_i)

for _i in (0, 1):                                                  # the piece born at the vertex of b0, b1, grown: depth of the vertex under the wall, in units of 1/4
    _c = CASES['b%dm' % _i]
    _q = np.array(_c['vertex'])
    _n = _q - np.array(_c['off'])
    for _k in range(1, 9):
        CASES['s%d%d' % (_i, _k)] = dict(_c, off=(_q - (7 - .25 * 10.0**-_k) * _n / np.linalg.norm(_n)).tolist())
