"""addmove.py mode rule H D rat dt density [skew]: disc travelling and turning with inertia (told), room 12 x 12"""
import sys, json, time, resource, os
from two import *
m, ru, H, D, rat, dt, rho = sys.argv[1], sys.argv[2], *map(float, sys.argv[3:8]); fault = sys.argv[8] if len(sys.argv) > 8 else None
s = Two(H=H, D=D, mode=m, rule=ru, rat=rat, h0=.02, g=.5, rho=rho, rb=0.); V = np.array([.9, .4, .5]); tr = .25
w = lambda t: (tr * ((t / tr)**3 - (t / tr)**4 / 2) if t < tr else tr / 2 + t - tr); v = lambda t: ((t / tr)**2 * (3 - 2 * t / tr) if t < tr else 1.); t0 = time.time()
o = march(s, dt, 1., lambda t: np.array([5.6, 5.8, 0]) + w(t) * V, lambda t: v(t) * V, fault=fault); F = np.array([r['F'] for r in o]); k = np.array([r['t'] for r in o]) >= .5
r = dict(args=sys.argv[1:], F_end=F[-1], F=F, book=max(abs(r['book']) for r in o), gain=max((r['E'] - (o[i - 1]['E'] if i else 0) + r['D'] - r['W']) for i, r in enumerate(o)), W=sum(r['W'] for r in o), loss=sum(r['loss'] for r in o), born=[r['born'] for r in o], dropped=[r['dropped'] for r in o], n=[r['n'] for r in o], pts=[min(r['pts'] for r in o), max(r['pts'] for r in o)], sec=time.time() - t0, gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
print({k: v for k, v in r.items() if k not in 'F born dropped n'.split()}, flush=True); os.makedirs('out', exist_ok=True); json.dump({k: np.asarray(v).tolist() for k, v in r.items()}, open('out/mv-%s.json' % '-'.join(sys.argv[1:]), 'w'))
