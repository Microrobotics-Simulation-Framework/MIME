"""python t3.py NAME steps_a_unit steps h:p:eps:lay,.. : an open path, one size against the next (kick measure and error)"""
import sys, time, json, numpy as np, ref, iface, measure
n, d, N = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]); sc = iface.examples()[n]; X, c = iface.points(dict(sc, solids=[]), n=4); S = []; T = []
for z in sys.argv[4].split(','):
    h, p, e, l = z.split(':'); t = time.time(); r = ref.path(sc, float(h), dt=1 / d, steps=N, pts=X, every=max(1, N // 4), p=int(p), eps=float(e), lay=float(l)); T.append(time.time() - t); S.append(r); print(n, z, 'n', r['n'], 'missed', r['miss'], '%.1f s a step' % (T[-1] / N), flush=True)
rh = np.array(measure.speeds(sc, sc['solids'])[2:3 * iface.nbody(sc):3]); F = [r['F'] / np.stack([1 + 0 * rh, 1 + 0 * rh, rh], 1) for r in S]
for z, r, f in zip(sys.argv[4].split(',')[:-1], S, F):
    for k in range(f.shape[1]): q = measure.kick(f[:, k], F[-1][:, k]); print('  %s body %d' % (z, k), {a: float('%.2g' % b) for a, b in q.items()}, flush=True)
    print('   speed at points %.1e' % np.nanmax(np.abs(r['u'] - S[-1]['u'])), 'Q %.1e' % (abs(r['Q'] - S[-1]['Q']).max() if r['Q'].size else 0), 'pose %.1e' % abs(r['pose'] - S[-1]['pose']).max(), flush=True)
