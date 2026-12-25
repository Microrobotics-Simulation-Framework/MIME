"""python t2.py NAMES h:p:eps,.. : open scenes at rest, one size against the next"""
import sys, time, numpy as np, ref, iface, measure
E = iface.examples(); N = list(E) if sys.argv[1] == 'all' else sys.argv[1].split(',')
for n in N:
    sc = E[n]; X, c = iface.points(sc); o = []
    for z in sys.argv[2].split(','):
        h, p, e = z.split(':'); t = time.time()
        try: r = ref.rest(sc, float(h), pts=X, p=int(p), eps=float(e))
        except Exception as x: print(n, z, 'FAILS', repr(x)[:200], flush=True); continue
        o.append(r); print('%-12s %-9s n %6d %5.1fs asym %.0e res %.0e div %.0e miss %d rooms %d' % (n, z, r['n'], time.time() - t, r['asym'], r['res'], r['div'], r['miss'], r['rooms']), flush=True)
    for a in o[:-1]: b = o[-1]; print('   error force %.1e' % measure.force(a['R'], b['R'])[0], 'joint %.1e %.1e' % measure.joint(a['R'], b['R'], iface.nbody(sc)), 'speed', {k: '%.1e' % v for k, v in measure.speed(a['u'], b['u'], c, measure.speeds(sc, sc['solids'])).items()}, flush=True)
