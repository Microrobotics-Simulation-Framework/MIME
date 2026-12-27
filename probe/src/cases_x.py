"""fresh poses, one seed: P level plates 2 x 2 x .5, C cubes of side 1, T turned plates; gap, place, first lattice planes"""
import numpy as np
_g = np.random.default_rng(2026122603); CASES = {'K1': dict(gap=.1, half=(1, 1, .25), tilt=(0, 0, 0), at=(4., 4.), org=(-.5, -.5, -.5)), 'K2': dict(gap=.01, half=(1, 1, .25), tilt=(0, 0, 0), at=(4., 4.), org=(-.5, -.5, -.5))}
for _k, _gs in (('P', (.1, .1, .1, .03, .03, .01, .01)), ('C', (.1, .1, .03, .01, .01)), ('T', (.1, .1, .1, .1, .03, .03, .03, .01, .01, .01))):
    for _i, _gap in enumerate(_gs):
        _m = {.1: 10., .03: 5., .01: 2.5}[_gap] if _k == 'T' else 0.
        CASES[_k + str(_i + 1)] = dict(gap=_gap, half=(.5, .5, .5) if _k == 'C' else (1., 1., .25), tilt=tuple((_m * _g.uniform(-1, 1, 2)).round(4).tolist()) + (0.,), at=tuple((4 + _g.uniform(-1.2, 1.2, 2)).round(4).tolist()), org=tuple((-_g.random(3)).round(4).tolist()))
for _h in (.2, .14, .1, .07, .05): CASES['GP%g' % _h] = dict(gap=_h, half=(1, 1, .25), tilt=(0, 0, 0), at=(4., 4.), org=(0, 0, 0)); CASES['GC%g' % (_h / 2)] = dict(gap=_h / 2, half=(.5, .5, .5), tilt=(0, 0, 0), at=(4., 4.), org=(0, 0, 0))   # scan of the gap, for the thin-film limit
if __name__ == '__main__':
    for k, v in CASES.items(): print(k, v)
