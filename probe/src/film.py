"""Disc squeezed towards a wall: force over the half-plane closed form 4 pi / (a - tanh a), cosh a = 1 + gap / R; box walls add little when the film is thin."""
import sys, json, numpy as np
from geo import *; from one import *
out, Ns, fms = sys.argv[1:4]; res = []; R = .15
for N in map(int, Ns.split(',')):
    for off in (0., .37):                                     # wall on a lattice line, wall off it
        for e in (1, .3, .1, .03, .01, .001):
            g = e / N; y0 = off / N; b = [(1, disc((.47, y0 + g + R), R, 360))] + ([(0, np.array([[-.1, -.1], [1.1, -.1], [1.1, y0], [-.1, y0]]))] if off else [])
            a = np.arccosh(1 + g / R); law = 4 * np.pi / (a - np.tanh(a))
            for fm in fms.split(','):
                f = run(N, b, fm, nq=8); res.append(dict(N=N, off=off, e=e, form=fm, ratio=float(f.R[1, 1] / law), res=float(f.res))); print(N, off, e, fm, 'force over law %.4f' % res[-1]['ratio'], flush=True)
    json.dump(res, open(out, 'w'))
