"""cjump.py WHO SCENE N SPAN [JOBS]: does the holding force jump? body and its flow moved together by small steps along a slanted line; force against a smooth curve"""
import sys, json, copy, math, os, numpy as np, one, scene8, scene9
from concurrent.futures import ProcessPoolExecutor
who, n, N, span = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]); d0 = json.load(open('sc/%s.json' % n)); V = np.array([math.cos(.7), math.sin(.7)]); L = np.linspace(0, span, N)
def f(x):
    d = copy.deepcopy(d0); b = d['bodies'][0]; b['outline'] = (np.array(b['outline'])+x*V).tolist(); o = (np.array(b['pose']['c'])+x*V).tolist(); b['pose']['c'] = o; J = float(d['loads'][2]['parts'][0]['f'][0].split('(1/')[1][:-1]); d['loads'][2]['parts'][0]['f'] = ['-(y-%.17g)*(1/%.17g)' % (o[1], J), '(x-%.17g)*(1/%.17g)' % (o[0], J)]; d['rho'] = 2000.; S = scene8.Scene(d); S.old = one.Moved(scene8.Field('st/%s-FLAGSHIP-start.npz' % d['flow']), np.array(d['shift'])+x*V, d.get('carry', 0)); P, c = one.solve(who, S, 1.); return [*scene9.holding(S, P)[:2], c['n'], c['pts']]
if __name__ == '__main__' and len(sys.argv) > 6:      # part k/n: print each place as it comes
    k, m = map(int, sys.argv[6].split('/'))
    for i in range(k, N, m): z = f(L[i]); print('place', who, n, span, N, i, repr(L[i]), *map(repr, map(float, z)), flush=True)
elif __name__ == '__main__':
    with ProcessPoolExecutor(int(sys.argv[5]) if len(sys.argv) > 5 else 2, max_tasks_per_child=4) as p: Z = np.array(list(p.map(f, L)))
    F = Z[:, :2]; u = np.linspace(-1, 1, N); r = F-np.polynomial.chebyshev.chebval(u, np.polynomial.chebyshev.chebfit(u, F, 5)).T; s = np.linalg.norm(F, axis=1).mean(); print('jump', who, n, 'span', span, 'places', N, '| stray from a smooth curve %.4f %% of the holding force, largest step %.4f %%' % (100*np.linalg.norm(r, axis=1).max()/s, 100*np.linalg.norm(np.diff(r, axis=0), axis=1).max()/s), '| functions', sorted(set(Z[:, 2].astype(int)))[:12], 'points', int(Z[:, 3].min()), int(Z[:, 3].max())); print(np.round(r, 5).tolist())
