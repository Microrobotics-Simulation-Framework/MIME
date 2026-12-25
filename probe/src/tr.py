"""rest scenes of own.py against the fitted reference: kind list, first, count, seed, h list"""
import sys, json, time, traceback
import numpy as np, iface, measure, own, present, ref
def out(**k): print(json.dumps({a: (np.asarray(b).tolist() if isinstance(b, (np.ndarray, np.generic)) else b) for a, b in k.items()}), flush=True)
for kd in sys.argv[1].split(','):
    for j in range(int(sys.argv[2]), int(sys.argv[2])+int(sys.argv[3])):
        try:
            s = own.draw(kd, j, int(sys.argv[4])); bad, g = iface.check(s)
            if bad or min(g) < 9e-4: out(name=s['name'], skip=str(bad), gap=min(g)); continue
            X, c = iface.points(s); sc = measure.speeds(s, s['solids']); t = time.time(); a, b = [ref.rest(s, h, None, 0., X, p=p, eps=e) for h, p, e in ((.5, 5, .02), (.4, 6, .01))]; own_e = measure.force(a['R'], b['R'])[0], measure.speed(a['u'], b['u'], c, sc)['cell']; rec = dict(name=s['name'], gap=min(g), ref=own_e, rsec=time.time()-t)
            for h in map(float, sys.argv[5].split(',')):
                t = time.time()
                try:
                    r = present.rest(s, h, s['off'], 0., X); f = measure.force(r['R'], b['R']); q = measure.speed(r['u'], b['u'], c, sc); jn = measure.joint(r['R'], b['R'], iface.nbody(s)) if iface.nbody(s) else (0, 0)
                    rec['h%g' % h] = dict(force=f[0], where=f[1], cell=q['cell'], probe=q['probe'], joint=jn, warn=r['warn'], marks={k: float(v) for k, v in r['marks'].items()}, cells=r['cells'], points=r['points'], matrix=r['matrix'], fill=r['fill'], sec=time.time()-t)
                except Exception as e: rec['h%g' % h] = dict(bad=repr(e) if isinstance(e, iface.Refused) else traceback.format_exc()[-300:])
            out(**rec)
        except Exception: out(name='%s-%d' % (kd, j), bad=traceback.format_exc()[-500:])
