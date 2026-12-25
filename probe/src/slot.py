"""A piston in the unit box pushes fluid through side slots; force against thin-film law, volume carried by velocity alone and by tie flow."""
import sys, json, numpy as np
from geo import *; from one import *
from ev import rect


def flows(f, mode=1):
    """largest part of a wet face's flow carried by the tie; largest volume error of a bit by velocity alone, over speed x cell"""
    G = f.geo; U = f.U[:, mode]; p = f.p[:, mode]; res = f.C @ p
    if f.Dp is not None: res = res + f.Dp.T @ (f.kp * (f.Dp @ p))
    return float(np.abs(res[f.mean]).max() / G.h)


if __name__ == '__main__':
    out = sys.argv[1]; res = []
    for N in map(int, sys.argv[2].split(',')):
        h = 1 / N
        for L, nm in ((.4, 'long'), (.3 * h, 'thin')):
            for e in (.3, .1, .03, .01, .003, .001):
                g_ = e * h; y0 = .53 - L / 2 if nm == 'long' else (N // 2 + .4) * h; b = [(1, rect(g_, 1 - g_, y0, y0 + L))]
                W = 1 - 2 * g_; law = 12 * (W / 2 + g_ / 2) * L / g_ ** 3 * W                           # each slot takes half of the volume; wall moves with the body: + g/2
                for c in sys.argv[3].split(','):
                    fm, g = (c.split('/') + ['.01'])[:2]; f = run(N, b, fm, g=float(g), nq=10); r = f.R[1, 1] / law
                    res.append(dict(N=N, L=nm, e=e, cfg=c, ratio=float(r), Ety=float(f.Ety[1, 1] / f.R[1, 1]), vol=flows(f), res=float(f.res)))
                    print(N, nm, e, c, 'force over law %.3f tie share %.1e volume off by velocity alone %.1e res %.0e' % (r, res[-1]['Ety'], res[-1]['vol'], f.res), flush=True)
    json.dump(res, open(out, 'w'))
