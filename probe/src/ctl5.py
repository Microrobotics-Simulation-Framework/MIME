"""planted fault: the solve stopped before it keeps its volume (cycles 0). Does the lost-volume number say so? And do two sizes?"""
import numpy as np, ref, iface
from iface import *
w = wall(rect(0, 0, 9, 6))
for g in (.03, .01, .003, .001):
    s = comb((4.5, g + .6), 4, .25, .2, 1., .2); o = []
    for h in (.5, .4):
        f = ref.flow(scene('', '', w, [s]), np.zeros((1, 3)), **dict(ref.size(ref.REST, h, {}), h=h)); F = []; L = []
        for c in (0, 8): x = f.solve([0, 1, 0], cycles=c); L.append(f.volume(x, f.f0.vec)); f.lifts(); F.append(-f.force(x)[1])
        o.append((F[0] / F[1] - 1, L[0], F[1], F[0]))
    print('gap %g: fault %.2e %.2e, lost volume says %.2e %.2e, two sizes of the faulty one differ by %.1e, of the mended by %.1e' % (g, o[0][0], o[1][0], o[0][1], o[1][1], abs(o[0][3] / o[1][3] - 1), abs(o[0][2] / o[1][2] - 1)), flush=True)
