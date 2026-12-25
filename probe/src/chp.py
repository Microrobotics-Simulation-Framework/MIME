"""python chp.py SEED NAMES LEVEL [MAXSTEPS]  driven paths: two separate fitted solvers, same steps; kick of one against the other"""
import sys, json, numpy as np, gen, ref, mine, measure as me
from iface import *
L = {s['name']: s for s in gen.scenes(int(sys.argv[1]), True)}; lev = int(sys.argv[3]); out = open('out.jsonl', 'a')
for n in sys.argv[2].split(','):
    s = L[n]; dt, N = gen.steps(s)[lev]; k0 = 0
    if len(sys.argv) > 4: k0 = max(0, N-int(sys.argv[4])); N -= k0
    rh = np.array(me.speeds(s, s['solids'])[2:3*nbody(s):3]); F = {}
    for k, f in dict(ref5=lambda: ref.path(s, .5, dt=dt, steps=N, t0=k0*dt), ref4=lambda: ref.path(s, .4, dt=dt, steps=N, t0=k0*dt), mine=lambda: mine.path(s, dt=dt, steps=N, t0=k0*dt)).items():
        try: a = np.array(f()['F']); a[..., 2] /= rh; F[k] = a
        except Exception as e: print(json.dumps(dict(scene=n, who=k, error=repr(e)[-300:])), flush=True)
    for x, y in (('ref5', 'ref4'), ('mine', 'ref4')):
        if x in F and y in F: q = [me.kick(F[x][:, b], F[y][:, b]) for b in range(nbody(s))]; z = json.dumps(dict(scene=n, lev=lev, steps=N, pair=x+'/'+y, kick=max(v['top'] for v in q), err=max(v['err'] for v in q), true=max(v['true'] for v in q)), default=float); print(z, flush=True); out.write(z+'\n'); out.flush()
