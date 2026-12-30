"""hold8.py SCENES: the reference's own error of the HOLDING force: two grids x old flow handed over as in the file / at half its sampling (corner values only, straight between)"""
import sys, time, numpy as np, score8, ref8
from scene8 import Scene
for n in sys.argv[1].split(','):
    S = Scene('scenes/%s.json' % n); V = np.array(S.hold['V'], float); j = [2] if V[2] else [0, 1]; o = S.old; G, T, u = o.G.copy(), o.T, o.u.copy(); out = {}
    for smp in ('file', 'half'):
        if smp == 'half':
            c = u.copy(); c[G[:, 3]] = (u[G[:, 0]]+u[G[:, 1]])/2; c[G[:, 4]] = (u[G[:, 1]]+u[G[:, 2]])/2; c[G[:, 5]] = (u[G[:, 2]]+u[G[:, 0]])/2; o.u = c
        for q in (1.45, 1.): t = time.time(); F = ref8.solved(S, ref8.tris(S, q), 'pardiso'); out[smp, q] = score8.held(S, F.P)
        o.u = u
    b = out['file', 1.]; print(n, 'held', np.round(b, 3), ' '.join('%s/%g: %.3f %%' % (*k, 100*np.linalg.norm((v-b)[j])/np.linalg.norm(b[j])) for k, v in out.items()), flush=True)
