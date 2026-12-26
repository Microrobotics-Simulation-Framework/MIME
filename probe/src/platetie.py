"""python platetie.py A/B: thin turned plates at random poses in a closed room: resistance with each way of joining cut cells, and in quarter cells"""
import sys, os, json, gzip, numpy as np, iface
from resttie_ import one
from run import plain
a, b = map(int, sys.argv[1].split('/')); r = np.random.default_rng(71); o = []; os.makedirs('out', exist_ok=True)
J = [(float(r.choice([.02, .005])), float(r.uniform(.8, 1.8)), float(r.uniform(0, np.pi)), r.uniform([2., 1.4], [3., 2.1]).tolist()) for _ in range(120)]
for t, L, th, c in J[a::b]:
    s = iface.scene('', '', iface.wall(iface.rect(0, 0, 5., 3.5)), [iface.box(tuple(c), L, t, th)]); q = {v: one(s, 1., (.21, .37), v) for v in ('base', 'smooth', 'untied')}
    if len(sys.argv) < 3 and 'R' in q['base'] and 'R' in q['untied'] and np.abs(np.diag(np.array(q['untied']['R']))/np.diag(np.array(q['base']['R']))-1).max() > 1e-4: q['fine'] = one(s, .25, (.21, .37), 'base')
    o.append(dict(t=t, L=L, th=th, c=c, **q)); print(t, L, th, [q[v].get('error', '')[-80:] or np.diag(q[v]['R']) for v in q], flush=True)
gzip.open('out/plate_%s%d.json.gz' % ('n' if len(sys.argv) > 2 else '', a), 'wt').write(json.dumps(plain(o)))
