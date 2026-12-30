"""warm.py SCENE POINT dt cell: FADEcut's march started at t = .4 from the TRUE flow (its best fit in the form's own functions, by mass); its own march() with only the start replaced. Force error of steps 1, 2, 3, ... against the truth's mean over each step is read by warmscore"""
import sys, json, inspect, numpy as np, scene8, scene9, two
from run9 import form
n, p = sys.argv[1:3]; dt, cell = map(float, sys.argv[3:5]); d = json.load(open('sc/%s.json' % n)); P = np.array(d['rest']); rho = scene9.POINT[p]; box = len(P) == 4; b = dict(box=tuple(np.ptp(P, 0))) if box else dict(R=float(np.hypot(*P[0]))); q0, V = np.array(d['q0']), np.array(d['V']); ra = scene9.ramp; s = form('box' if box else 'disc', cell, rho/dt, L=tuple(d['room']), rho=rho, rb=0., **b); F = scene8.Field('st/%s-%s-start.npz' % (n, p)); T0 = .4
src = inspect.getsource(two.march); a = "xo = x\n"; assert src.count(a) == 1; src = src.replace(a, "xo = x = START(s, c, x, M0, act)\n")
def START(s, c, x, M, act):
    b = np.zeros(s.N)
    for i, G, w in s.rows(c):
        X, y = s.xy.pop(0); u = F(np.c_[X, y]); b += np.bincount(i.ravel(), (s.rho*w[:, None]*(G[1]*u[:, :1]-G[0]*u[:, 1:])).ravel(), s.N)
    x = x.copy(); f = act[3:]; x[f] = two.factor(M[f][:, f])((b-M@x)[f]); e = x@(M@x)/2; print('energy of the fit', e); return x
ns = dict(two.__dict__, START=START); exec(src, ns)
O = ns['march'](s, dt, 1.-T0, lambda t: q0+ra(t+T0)[0]*V, lambda t: ra(t+T0)[1]*V); json.dump([dict(t=float(r['t']+T0), F=np.asarray(r['F']).tolist(), E=float(r['E']), W=float(r['W']), loss=float(r['loss'])) for r in O], open('out/warm-%s-%s-%g-%g.json' % (n, p, dt, cell), 'w')); print(n, p, dt, cell, [np.round(r['F'][:2], 1).tolist() for r in O[:4]])
