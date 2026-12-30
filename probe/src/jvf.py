"""planted faults through the velocity form's own march: plain carrying term, and no carrying at all"""
import numpy as np, jscn, api, march2
d = jscn.load('vsd'); m = jscn.march(d); bd, rm = api.make('disc', .5, R=d['R'])
for k in (dict(), dict(skew=False), dict(nocarry=True)):
    O = march2.march('told', dict(pose=m['pose'], rate=m['rate']), bd, rm, d['rho'], .05, .4, **k); E = 0; b = []
    for o in O: b.append(100*(o['E']-E-o['W']+o['D'])/(abs(o['E']-E)+abs(o['W'])+abs(o['D']))); E = o['E']
    print(k, 'torque', [round(float(o['F'][2]), 2) for o in O], 'rise over the work, % of the turnover', np.round(b, 3))
