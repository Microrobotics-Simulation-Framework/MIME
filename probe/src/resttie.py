"""python resttie.py scenes SEED A/B | leak x A/B: resistances at rest with each way of joining cut cells"""
import sys, os, json, gzip, time, traceback, numpy as np, presentx as px, gen, iface
from var import setv
from run import plain
kind = sys.argv[1]; a, b = map(int, sys.argv[3].split('/')); os.makedirs('out', exist_ok=True); o = []
def one(bare, h, off, v):
    setv(v); t = time.time()
    try: r = px.rest(bare, h=h, off=tuple(np.array(off)*h)); return dict(R=r['R'], young=r['marks']['young'], nyoung=r['marks']['nyoung'], warn=r['warn'], sec=time.time()-t)
    except Exception: return dict(error=traceback.format_exc()[-500:])
if kind == 'scenes':
    S = gen.scenes(int(sys.argv[2]), False); S = S[3::len(S)//30][:30]
    for sc in S[a::b]:
        bare = {k: v for k, v in sc.items() if k not in ('name', 'group', 'travel', 'probe', 'least', 'tries', 'off', 'off2')}; bare.update(name='', group='', travel=0., probe=[])
        o.append(dict(name=sc['name'], **{v: one(bare, 1., sc['off'], v) for v in ('base', 'smooth', 'untied')})); print(sc['name'], flush=True)
else:
    D = lambda p: iface.scene('', '', iface.ledges(6., 3., p, ends=(iface.LEFT(3.), iface.RIGHT(6., 3.))), [iface.disc((1., 1.5), .2)])
    J = [('tip', t, H, [(3.1, 3.1+t, H, 'low')]) for t in (.02, .001) for H in np.r_[1.3701, 1.375, np.linspace(1.4, 2.3, 10)]]+[('slit', t, e, [(3.1, 3.1+t, 1.5, 'low'), (3.1, 3.1+t, 1.5-e, 'up')]) for t in (.02,) for e in (.3, .1, .03, .01)]
    J = [j for j in J]
    for nm, t, x, p in J[a::b]:
        bare = D(sorted(p)); r = dict(name=nm, t=t, x=x)
        for v in ('base', 'smooth', 'untied'): r[v] = one(bare, 1., (.21, .37), v)
        r['fine'] = one(bare, .25, (.21, .37), 'base'); o.append(r); print(nm, t, x, [r[v].get('R', r[v].get('error')) if 'error' in r[v] else np.diag(r[v]['R'])[-2:] for v in ('base', 'smooth', 'untied', 'fine')], flush=True)
gzip.open('out/rest_%s_%d.json.gz' % (kind, a), 'wt').write(json.dumps(plain(o)))
