"""a whole straight path in motion, every event on it. args: seed body form dt out [speed=5 L=0.6]: per step force, births, deaths, misfit"""
import sys, json, time, numpy as np
from bf import *
from mot import setup, misfit
from audit import events
seed, bname, form, dt, out = int(sys.argv[1]), sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5]
kw = dict(a.split('=') for a in sys.argv[6:]); sp_ = float(kw.get('speed', 5)); L = float(kw.get('L', 0.6))
me, body, c0, dr = setup(seed, bname)
ev = events(me, body, c0, dr, L); tt = time.time()
R = Motion(me, body, c0, sp_ * dr, 1.0, 1.0, form).run(0.0, dt, int(round(L / sp_ / dt)), twin=False)
F = np.array([r['F'] for r in R]); m = np.linalg.norm(misfit(F), axis=1); fn = np.median(np.linalg.norm(F, axis=1))
t = np.array([r['t'] for r in R]); g = t > 0.2 * t[-1]
b = np.array([len(r['births']) > 0 for r in R]); d = np.array([len(r['deaths']) > 0 for r in R])
json.dump(dict(args=sys.argv[1:], F=F.tolist(), t=t.tolist(), births=[r['births'] for r in R], deaths=[r['deaths'] for r in R], ev=[(float(e[0]) / sp_, e[1]) for e in ev], mis=m.tolist(), umax=[r['umax'] for r in R]), open(out, 'w'))
print('%d %s %-5s dt %g events %d births %d deaths %d F %.2f | after the first fifth: largest misfit/F %.2e, sum misfit x dt / F %.2e, steps over 1e-5 F: %d of %d | sec %.0f' % (seed, bname, form, dt, len(ev), (b & g).sum(), (d & g).sum(), fn, m[g].max() / fn, m[g].sum() * dt / fn, (m[g] > 1e-5 * fn).sum(), g.sum(), time.time() - tt), flush=True)
print('largest old field read, over the wall speed: %s; at the six largest misfits: %s' % (max(r['umax'][0] for r in R), [(int(i), float('%.1e' % (m[i] / fn)), R[i]['umax']) for i in np.argsort(-m * g)[:6]]), flush=True)
