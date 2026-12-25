"""python t4.py NAME LEVEL STEPS h:p:eps:lay:quad,.. : a path of the trial draw, knob by knob against the last one"""
import sys, time, numpy as np, ref, gen, measure
from iface import nbody
n, lv, N = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); sc = next(s for s in gen.scenes(90210, True) if s['name'] == n); dt = gen.steps(sc)[lv][0]; o = []
for z in sys.argv[4].split(','):
    h, p, e, l, q = z.split(':'); t = time.time(); r = ref.path(sc, float(h), dt=dt, steps=N, p=int(p), eps=float(e), lay=float(l), quad=int(q)); F = r['F'].copy(); F[..., 2] /= np.array(measure.speeds(sc, sc['solids'])[2:3 * nbody(sc):3]); o.append((z, F)); print(n, z, 'n', r['n'], 'lost %.0e' % r['leak'], '%.1f s a step' % ((time.time() - t) / N), flush=True)
for z, F in o[:-1]:
    for k in range(F.shape[1]): q = measure.kick(F[:, k], o[-1][1][:, k]); print('  %s body %d top %.1e at %d level %.1e err %.1e' % (z, k, q['top'], q['at'], q['level'], q['err']), 'force errors', np.round((F[2:, k] - o[-1][1][2:, k]) / np.sqrt((o[-1][1][:, k] ** 2).sum(1).mean()), 4).tolist() if k == 0 else '', flush=True)
