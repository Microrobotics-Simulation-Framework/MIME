"""A free sheet that bends by its own law (scene.py), in the unchanged march (march3.py).   python swim.py CASE key=value..
The law enters by what is stored: the point keeps F A^-1, not F. When the law's rest stretch goes from A0 to A1 the stored stretch becomes (F A0^-1) A0 A1^-1. The march's load hook is called once a share, at the share's middle time, before it reads its store."""
import sys, os, json, time, numpy as np, scene3 as sc, scene
from march3 import March, Place
kv = dict(v.split('=', 1) for v in sys.argv[2:]); ev = lambda k, d: eval(kv[k]) if k in kv else d
o = dict(scene.C[sys.argv[1]]); o['c'] = tuple(np.array(o['c']) + ev('at', (0, 0, 0))); [o.update({k: ev(k, 0)}) for k in ('G', 'K', 'rho') if k in kv]; dt, T = 1 / ev('per', 24) * o['P'], ev('T', o['T'])
Place.six = bool(ev('six', 1)); M = March(dict(name='s', room=list(scene.ROOM), bodies=[sc.box('s', 1, o['c'], o['h'])]), [o['G']], o['rho'], None, **{k: ev(k, d) for k, d in dict(h=1., near=(.05, .15), n=5, nr=5, its=6, tol=1e-3, mh=.5, ct=3e-6).items()})
class Law:                                          # the whole law: 6 lines
    a, work = None, 0.
    def __call__(s, X, of, t):
        a = scene.stretch(o, X, t); r = np.ones((len(a), 3)); r0 = s.a / a if s.a is not None else 1 / a; r[:, 0], r[:, 2] = r0, 1 / r0; F = M.F * r[:, None]; s.work += .5 * o['G'] * float(M.Va @ ((F**2).sum((1, 2)) - (M.F**2).sum((1, 2)))); M.F, s.a = F, a
        return np.zeros_like(X)
law = Law(); pr = scene.probes(o); x0 = M.m.bd[0].fwd(pr)[0]; rows = []; os.makedirs('out', exist_ok=True); tag = kv.get('tag', 'form_' + sys.argv[1]); print(o, 'stored points', len(M.x), 'even', M.m.mir, flush=True); lim = time.time() + 60 * ev('min', 300)
for i in range(int(round(T / dt))):
    w0 = law.work; stop = None
    try: r = M.step(dt, law)
    except Exception as e: stop = repr(e)[:300]
    if stop is None:
        r['drive'] = law.work; r['bal'] -= law.work - w0; r['P'] = (M.m.bd[0].fwd(pr)[0] - x0).tolist(); r['c'], r['v'] = r['b0']['c'], r['b0']['v']; r['vmax'] = float(np.sqrt((M.v**2).sum(1).max())); r['pm'] = (o['rho'] * M.Va @ M.v).tolist()
        if ev('wit', 1): K, R, r['vb3'] = M.third(M.e * dt); r['K3'], r['R3'] = K / max(r['K_water'], 1e-300) - 1, R / max(r['rub_last'], 1e-300) - 1
        rows.append(r); print(' '.join('%s %.4g' % (k, r[k]) for k in ('t', 'K_water', 'K3', 'R3', 'K_body', 'E', 'drive', 'lost', 'bal', 'strain', 'strain_rms', 'det', 'mapgap', 'dmin', 'vol', 'vmax', 'sec', 'mem') if k in r), 'c', np.round(r['c'], 5), 'v', np.round(r['v'], 5), 'end', np.round([r['P'][q][2] for q in (0, 2, 4, 6, 8)], 3), 'it', r['it'], 'cg', r['cgit'], 'N', r['N'], r['npt'], 'tim', r['tim'], flush=True)
        if r['dmin'] < .05: stop = 'the coat folds'
        elif time.time() > lim: stop = 'time'
    json.dump(dict(case=o, args=sys.argv[1:], rows=rows, stopped=stop), open('out/%s.json' % tag, 'w'))
    if stop: print('STOPPED at step', i + 1, stop); break
