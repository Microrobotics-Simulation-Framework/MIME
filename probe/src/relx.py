"""relx.py form|ref OUT key=value ...: the sheared soft block of sc/release.json let go. Forms through the soft march of the round (sft.py; store=grid as frozen in round 8, store=mid its repaired strain); ref through soft.py (another program)"""
import sys, json, numpy as np
import os; d = json.load(open('sc/%s.json' % os.environ.get('REL', 'release'))); F0 = np.array(d['F0']); o = dict(v.split('=') for v in sys.argv[3:]); c, s = np.cos(d['th']), np.sin(d['th']); R = np.array([[c, -s], [s, c]])
if sys.argv[1] == 'ref':
    import soft, scn, resource, time
    dt, T, f = float(o['dt']), float(o['T']), float(o.get('f', 1)); m = soft.Soft(scn.box(2*d['h'][0], 2*d['h'][1]), (R@F0).tolist(), np.array(d['c']), d['G'], scn.rect(8, 6), d['rho'], dt, 2, f, {}); m.cn = m.shape_corners(); rows = []; t0 = time.time()
    for i in range(int(round(T/dt))):
        r = m.step(); rows.append(dict(t=r['t'], E=r['E'], W=r['W'], corners=m.corners().tolist())); json.dump(rows, open(sys.argv[2], 'w'))
        if i % 10 == 0: print('%.4f E %.4f W %.4f' % (r['t'], r['E'], r['W']), round(time.time()-t0), 's', flush=True)
else:
    import soft_scenes as Z, sft
    Z.C['fresh'] = dict(rho=d['rho'], T=float(o.get('T', 1.)), bodies=[Z.soft(tuple(d['h']), tuple(d['c']), d['th'], G=d['G'], F0=F0)], start=lambda X: (X@F0.T, np.tile(F0, (len(X), 1, 1)))); sft.run('fresh', sys.argv[2], dict(o, form=sys.argv[1]))
