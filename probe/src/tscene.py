"""Own scenes: eight driven paths (two a kind) and a closed box in steady motion with a disc in it (seen from two frames)."""
import numpy as np, copy
import gen
from iface import *
SEED = 40917263; T = 1.
KIND = dict(eda=('edges', 0), edb=('edges', 1), bia=('births', 0), bib=('births', 2), roa=('rotor', 1), rob=('rotor', 3), twa=('births', 3), twb=('births', 1))


def scenes(n):
    if n[:2] == 'fr':                                        # n = fr0: box at rest; fr1: box and disc both moved by V
        V = np.array([1., .3])*int(n[2]); w = wall(rect(0, 0, 9., 6.)); c = np.array([2.7, 2.6]); S = [frame(c, 3.2, 3.2, 2.4, 2.4, .2), disc(c+[-.4, -.2], .45, 1)]
        s = scene(n, 'frame', w, S, [dict(v=[*V, 0.]), dict(v=[*(V+[.7, .25]), 0.])], 1., [], T); return dict(s, off=[.21, .37])
    g, k = KIND[n]; s = gen.one(SEED, g, k, True); s['name'] = n; bad, G = check(s, np.linspace(0, T, 65), 9e-3); s['least'] = float(min(G)); s['bad'] = bad; return s


if __name__ == '__main__':
    for n in list(KIND)+['fr0', 'fr1']:
        s = scenes(n); h = np.array(s['wall']['hull']); e = h[1]-h[0]; v = [np.round(rate(s, 0.)[k], 2).tolist() for k in range(nbody(s))]; print(n, 'least gap %.4f' % s['least'] if 'least' in s else '', s.get('bad'), 'turned %.2f' % np.arctan2(e[1], e[0]), 'v', v, 'ends', nend(s), 'gaps at 0', check(s)[1])
