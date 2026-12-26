"""the harness's own scenes: t1.py's search, then its three flags again with more points: python again.py FORM SCENE H A PLACES"""
import sys, json, os, numpy as np, near, t1, scenes, acc
fm, k, h, a, N = sys.argv[1], sys.argv[2], *map(float, sys.argv[3:5]), int(sys.argv[5]); os.makedirs('out', exist_ok=True); form = near.FORMS[fm](); y = t1.asker(form, scenes.MOVE[k], h, a); r = dict(test=1, form=fm, scene=k, h=h, a=a); r.update(t1.search(y, N)); r['verdict'] = t1.verdict(r)
if a and k in scenes.FORCE: r['kick'] = t1.kick(r)
name = 'out/t1_%s_%s_%g_%g.json' % (fm, k, h, a); print(json.dumps(r['verdict']), 'kick', r.get('kick'), 'spread', r['spread'], 'sec', r['sec'], flush=True)
for R in r['zoom']: print(' '.join('%.0e:%.1e,%.1e' % (q['m'], *q['d']) for q in R))
json.dump(r, open(name, 'w')); acc.setmore(fm); L = t1.Look(y); L.e = np.abs(np.array(r['E'])).mean(0); L(.31); L(.62); L.v = np.sqrt(np.mean([(c[1]**2).sum(1) for c in L.c.values()], 0)); r['again'] = []
for R in r['zoom']:
    z, m, Q = R[0]['at'], R[0]['m'], []; Q.append(dict(at=z, m=m, d=t1.size(L.inc(z, z+m))))
    while m > 1.01e-6:
        m /= 4; g = [z+j*m for j in range(5)]; G = [L.inc(p, q) for p, q in zip(g[:-1], g[1:])]; med = tuple(np.median([c[i] for c in G], 0) for i in (0, 1)); j = int(np.argmax([t1.both((c[0]-med[0], c[1]-med[1])) for c in G])); z = g[j]; Q.append(dict(at=z, m=m, d=t1.size(G[j])))
    z = R[-1]; r['again'].append(dict(zoom=Q, same_place=t1.size(L.inc(z['at'], z['at']+z['m'])))); print('more points', ' '.join('%.0e:%.1e,%.1e' % (q['m'], *q['d']) for q in Q), 'at the first place', r['again'][-1]['same_place'], flush=True); json.dump(r, open(name, 'w'))
