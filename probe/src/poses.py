"""the poses: 'f..' level and centred (known values), 't01'.. 24 fresh ones from one seed: gap, tilt about x and y (degrees), place of the plate, lattice origin and turn (every second one turned)."""
import numpy as np
SEED = 50917
POSES = {'f1': dict(gap=.1, tilt=(0, 0, 0), at=(4., 4.)), 'f01': dict(gap=.01, tilt=(0, 0, 0), at=(4., 4.)), 'f03': dict(gap=.03, tilt=(0, 0, 0), at=(4., 4.)), 'f003': dict(gap=.003, tilt=(0, 0, 0), at=(4., 4.))}
_g = np.random.default_rng(SEED)
for _i, _gap in enumerate([.1] * 8 + [.03] * 6 + [.01] * 4 + [.003] * 6):
    _m = {.1: 10., .03: 5., .01: 3., .003: 2.}[_gap]; _t = _m * _g.uniform(-1, 1, 2)
    if _gap < .02: _t[_g.integers(2)] = 0.
    if _i in (3, 11, 16, 20): _t[:] = 0.
    POSES['t%02d' % (_i + 1)] = dict(gap=_gap, tilt=(float(_t[0]), float(_t[1]), 0), at=tuple((4 + _g.uniform(-1.2, 1.2, 2)).tolist()), org=tuple(_g.random(3).tolist()), turn=tuple(_g.uniform(0, 90, 3).tolist()) if _i % 2 else (0, 0, 0))
if __name__ == '__main__':
    for k, v in POSES.items(): print(k, {a: np.round(b, 3).tolist() for a, b in v.items()})
