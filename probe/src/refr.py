"""references from film1.py for a list of cases: python refr.py CASES.json OUT.json : closing at three small steps and its limit; opening; sliding"""
import json, sys, numpy as np, film1 as f
def one(c):
    r = {}
    if c.get('release'):
        for d in (.02, .01): o = dict(f.DEF, dt0=.002, grow_t=1.1, **{k: c[k] for k in c if k in f.DEF}); o.update(dtmax=.05, dtev=d, dt0=.002, grow_t=1.1, shear=1); q = f.run(o); T = np.array([a['t'] for a in q['hist']]); G = np.array([a['gmin'] for a in q['hist']]); i = T > o['release']; r['open%g' % d] = [float(np.interp(z, G[i], T[i]) - o['release']) for z in (3, 6, 10)]
        return r
    if c.get('side'): o = dict(f.DEF, **{k: c[k] for k in c if k in f.DEF}); o.update(dt0=.01, grow_t=1.2, dtmax=.2, tend=c['tend'], shear=1); q = f.run(o); P = f.par(o)[1]; u = f.rolling(o, np.array(q['h'])); v = f.rolling(o, np.array(q['h']), out=0); r['slide'] = [u[0] * c['side'] * P, u[1] * c['side'] * P * o['R'] if 0 else u[1] * c['side'] * P, v[0] * c['side'] * P, v[1] * c['side'] * P]; return r
    for d in (.04, .02, .01): o = dict(f.DEF, **{k: c[k] for k in c if k in f.DEF}); o.update(dt0=.002, grow_t=1.05, dtmax=d); q = f.run(o); r[str(d)] = [q['times']['0.5'], q['times']['0.9']]
    r['lim'] = [2 * a - b for a, b in zip(r['0.01'], r['0.02'])]; return r
if __name__ == '__main__':
    C = json.load(open(sys.argv[1])); C = {k: C[k] for k in sys.argv[3:]} if len(sys.argv) > 3 else C; R = {}
    for k, c in C.items(): R[k] = one(c); print(k, json.dumps(R[k]), flush=True)
    json.dump(R, open(sys.argv[2], 'w'), indent=0)
