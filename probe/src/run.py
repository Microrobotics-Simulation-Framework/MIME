"""run.py GROUP [k of n]: the cases of a group, one JSON line each, into out_GROUP_k.jsonl"""
import sys, json, time, traceback, warnings
import numpy as np
import porous, shear, visco
warnings.filterwarnings('ignore')
K9 = [1, .1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]


def groups():
    g = {}
    L = porous.layer
    g['lay'] = [(L, (m, k, f, 1), {}) for m in ('plain', 'ridge', 'layer') for k in [100, 10] + K9 for f in (.11, .37, .5, .74, .98)]
    g['lay'] += [(L, (m, k, .37, q), {}) for m in ('plain', 'ridge', 'layer') for k in (1, 1e-2, 1e-4) for q in (1, 2, 4, 8, 16)]
    g['lay'] += [(L, (m, k, f, 1), {}) for m in ('ridge', 'layer') for k in (1e-2, 1e-4) for f in np.linspace(.001, .999, 31)]
    g['lay2'] = [(L, ('layer2', k, f, 1), {}) for k in [100, 10] + K9 for f in (.11, .37, .5, .74, .98)] + [(porous.pmarch, ('layer2', k, s, 12), dict(free=fr)) for k in (1, 1e-2, 1e-4, 1e-8) for s in range(3) for fr in (None, 1e-3)]
    for N in (12, 24, 48):
        for m in ('plain', 'ridge', 'layer'):
            g['dsc%s%d' % (m[0], N)] = [(porous.disc, (m, k, s, N), {}) for k in K9 for s in range(5 if N < 48 else 3)] + [(porous.limit, (m, s, N), {}) for s in range(3)]
        g['dst%d' % N] = [(porous.disc, ('layer2', k, s, N), {}) for k in K9 for s in range(5 if N < 48 else 3)] + [(porous.limit, ('layer2', s, N), {}) for s in range(3)]
        g['rig%d' % N] = [(porous.disc, ('rigid', 0, s, N), {}) for s in range(5)]
    g['pled'] = [(porous.pmarch, (m, k, s, 12), dict(free=fr)) for m in ('ridge', 'layer') for k in (1, 1e-2, 1e-4, 1e-8) for s in range(3) for fr in (None, 1.0, 1e-3)]
    g['pbad'] = [(porous.pmarch, (m, k, s, 12), dict(wrong='drag_as_storage', steps=20)) for m in ('ridge',) for k in (1, 1e-2, 1e-8) for s in range(10)]
    P = [dict(law='power', n=n) for n in (.2, .3, .5, .8, 1.5, 2.0)]; C = [dict(law='carreau', n=n, lam=l) for n in (.3, .5) for l in (1., 10., 1e3)]
    g['chan'] = [(shear.channel, (ny, h), d) for d in P + C for ny in (4, 5, 8, 16, 32) for h in ('newton', 'secant')]
    g['chan'] += [(shear.channel, (8, h), dict(g=10.0 ** e, law='carreau', n=.4, lam=1.0)) for e in range(-8, 5, 2) for h in ('newton', 'secant')]
    g['chan'] += [(shear.channel, (8, 'newton'), dict(law='power', n=n, dl=dl)) for n in (.3, .5, 1.5, 2.0) for dl in (1e-1, 1e-2, 1e-4, 1e-6, 1e-8)]
    for N in (12, 24, 48):
        g['spin%d' % N] = [(shear.spin, (N, h, n), dict(seed=s)) for n in (.3, .5, .8, 1.5) for s in range(3) for h in ('newton', 'secant')]
        g['stir%d' % N] = [(shear.stir, (N, h, 10.0 ** e), dict(law='carreau', n=.4, lam=1.0)) for e in range(-6, 5, 2) for h in ('newton', 'secant')]
        g['stir%d' % N] += [(shear.stir, (N, h, F), dict(law='power', n=n, seed=s)) for n in (.3, .5, 1.5) for F in (1e-4, 1.0) for s in range(2) for h in ('newton', 'secant')]
    g['sled'] = [(shear.march, (12, F, .05, 20), dict(seed=s, **d)) for F in (1., 100.) for s in range(3) for d in (dict(law='carreau', n=.4, lam=3.), dict(law='power', n=.5), dict(law='power', n=1.5))]
    g['sbad'] = [(shear.march, (12, F, .05, 12), dict(seed=s, wrong='visc_as_storage', law='carreau', n=.4, lam=3.)) for F in (1., 100.) for s in range(10)]
    g['upst'] = [(visco.startup, (ny, dt, E), {}) for E in (.1, 1., 10., 100.) for ny, dt in ((8, .02), (16, .01), (32, .005), (64, .0025), (32, .02), (32, .01), (8, .0025))]
    g['upbad'] = [(visco.startup, (8, .02, E), dict(wrong='spring_as_heat', T=2., g=q)) for E in (.1, .3, 1., 3., 10.) for q in (.1, 1., 8., 50.)]
    for N, dts in ((12, (.05, .025)), (24, (.05, .025)), (48, (.025,))):
        for m in ('up', 'log'):
            g['cou%s%d' % (m, N)] = [(visco.couette, (N, m, dt, Wi), {}) for dt in dts for Wi in (.5, 1., 2., 4.)] + [(visco.couette, (N, m, dts[0], 1.), dict(seed=s)) for s in (1, 2)]
            g['cav%s%d' % (m, N)] = [(visco.cavity, (N, m, l), dict(dt=.02, T=6.)) for l in (.1, 1., 10., 100.)] + ([(visco.cavity, (N, m, 1.), dict(dt=dt, T=6.)) for dt in (.04, .01)] + [(visco.cavity, (N, m, 10.), dict(dt=.02, T=6., F=200.))] if N < 48 else [])
    g['cavbad'] = [(visco.cavity, (12, 'up', l), dict(wrong='spring_as_heat', T=.4, seed=s)) for l in (.1, 1., 10.) for s in range(7)]
    g['dual'] = [(shear.channel, (ny, 'dual'), d) for d in P for ny in (4, 5, 8, 16, 32)]
    for N in (12, 24, 48):
        g['dual%d' % N] = [(shear.spin, (N, 'dual', n), dict(seed=s)) for n in (.3, .5, .8, 1.5) for s in range(3)] + [(shear.stir, (N, 'dual', F), dict(law='power', n=n, seed=s)) for n in (.2, .3, .5) for F in (1e-4, 1.0) for s in range(3)]
    g['laySG'] = [(L, ('layerS', k, f, 1), {}) for k in [100, 10] + K9 for f in (.11, .37, .5, .74, .98, .001, .02, .999)]
    for N in (12, 24, 48):
        g['dsS%d' % N] = [(porous.disc, ('layerS', k, s, N), {}) for k in K9 for s in range(5 if N < 48 else 3)]
    g['free'] = [(porous.pmarch, ('layerS', k, s, 12), dict(free=fr, lift=li)) for k in (1, 1e-4, 1e-8, 1e-12) for s in range(2) for fr in (1.0, 1e-3) for li in (False, True)]
    g['stop'] = [(shear.march, (12, F, .05, 20), dict(seed=s, how=h, itmax=60, law='power', n=n)) for F in (1., 100.) for s in range(3) for n in (.3, .5) for h in ('newton', 'dual')]
    g['ways'] = [(visco.startup, (ny, dt, E), dict(way=w)) for w in ('oned', 'up') for E in (1., 10., 100.) for ny, dt in ((8, .02), (16, .01), (32, .005), (32, .02), (8, .0025))]
    g['cavT'] = [(visco.cavity, (N, 'up', l), dict(dt=dt, T=6.)) for l in (.1, 1., 10., 100.) for N, dt in ((12, .02), (12, .2), (12, 1.0), (24, .05))] + [(visco.cavity, (12, 'up', 1e4), dict(dt=.05, T=6., F=2e3))]
    return g


if __name__ == '__main__':
    g = groups()
    if len(sys.argv) < 2:
        print({k: len(v) for k, v in g.items()}); sys.exit()
    name = sys.argv[1]; k, n = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, 1)
    with open('out_%s_%d.jsonl' % (name, k), 'w') as f:
        for fn, a, kw in g[name][k::n]:
            t = time.time()
            try: o = fn(*a, **kw)
            except Exception as e: o = dict(case=fn.__name__, args=[str(x) for x in a], kw={q: str(z) for q, z in kw.items()}, error=repr(e)[:200])
            o['sec'] = round(time.time() - t, 1)
            f.write(json.dumps(o, default=lambda z: z.item() if hasattr(z, 'item') else str(z)) + '\n'); f.flush()
