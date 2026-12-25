"""python run.py SCENE p:cg:n[:shift] ...: resistance matrix of a scene at several resolutions; out/SCENE.json. shift moves the first body by that much along z.
SCENE a name in scenes.json, or fin,key=value,... or tube (bare rod): shapes in a closed round tube."""
import gc, json, math, os, resource, sys, time
import numpy as np
from bi import *


film = False                                                      # set by a rule that starts with f: '8:f1/3:1'


def build(sc, cg, n, shift, cf=None):
    if sc.startswith('fin'):
        kw = {k: (int(v) if k in ('m', 'nt', 'nr', 'k', 'kc', 'mw') else float(v)) for k, v in (q.split('=') for q in sc.split(',')[1:])}
        kw['m'] = n
        kw.setdefault('c', cg)
        rod, wall, bod = finned(**kw)
        return [rod, wall], bod
    if sc.startswith('tube'):
        kw = {k: float(v) for k, v in (q.split('=') for q in sc.split(',')[1:])}
        rc, ends, l = kw.get('rc', .35), kw.get('ends', .3), kw.get('l', 1.4)
        a, b = tube(0, ends, ends + l, rc, n, 2 * n, 4), tube(-1, 0, 2 * ends + l, 1., n, 2 * n)
        return near([a, b], cg), [((0, 0, ends + l / 2), kw.get('len', .9))]
    S = json.load(open('scenes.json'))[sc]
    W, bod = [], []
    for i, b in enumerate(S['bodies']):
        d = np.array([0, 0, shift if i == 0 else 0.])
        if b['kind'] == 'ellipsoid':
            W.append(ball(i, d + b['c'], b['axes'], np.array(b['R']), n))
            a = sorted(b['axes'])
            W[-1].scale = a[0]**2 / a[-1] if a[-1] > a[0] else a[0]
        elif b['kind'] == 'capsule':
            p, q = d + b['p'], d + b['q']
            W.append(capsule(i, p, q, b['r'], n, max(1, math.ceil(np.linalg.norm(q - p) / b['r'] / float(os.environ.get('ROD', 3.5)))) * n))
        else:
            W.append(box(i, d + b['c'], b['half'], np.array(b['R']), 2 * n))
        bod.append((d + b['centre'], b['length']))
    if S['cavity']:
        Q = np.linalg.qr(np.random.default_rng(5).standard_normal((3, 3)))[0]
        Q *= np.sign(np.linalg.det(Q))                            # control: the cavity's patches turned, the shape unchanged
        W.append(ball(-1, S['cavity']['c'], S['cavity']['r'], Q if os.environ.get('CAVTURN') else np.eye(3), n=n))
    return near(W, cg, cf=cf, film=film), bod


sc, recs = sys.argv[1], []
os.makedirs('out', exist_ok=True)
for q in sys.argv[2:]:
    film = 'f' in q
    v = q.replace('f', '').split(':')
    cf = float(v[1].split('/')[1]) if '/' in v[1] else None
    p, cg, n, shift = int(v[0]), float(v[1].split('/')[0]), int(v[2]), float(v[3]) if len(v) > 3 else 0.
    W, bod = build(sc, cg, n, shift, cf)
    N = 3 * p * p * sum(len(w.kd) for w in W)
    print(sc, q, 'patches', [len(w.kd) for w in W], 'n', N, flush=True)
    if N > 33500:
        print('too large', flush=True)
        recs.append(dict(res=q, n=N, skipped=True))
    else:
        B = BI(W, bod, p, **json.loads(os.environ.get('QUAD', '{}')))
        recs.append(dict(res=q, n=N, patches=[len(w.kd) for w in W], boxes=int(B.nbox), asym=B.asym, vol=B.vol, R=B.R.tolist()))
        print(np.array2string(np.diag(B.R)[:6], precision=9), flush=True)
        del B
        gc.collect()                                              # the old matrix must be gone before the next
    json.dump(dict(scene=sc, runs=recs, peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024), open('out/%s%s.json' % (os.environ.get('TAG', ''), sc.replace(',', '_').replace('=', '')), 'w'))
