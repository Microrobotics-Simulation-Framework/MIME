"""python pr2.py A B [A B ..]: laws taken out in PAIRS (files made unreadable, entries dropped). A run that finishes shows little; so the answer is held against another route to the same physics: the pair kept, but so weak (1e-9 of itself) that it does nothing. 'volume' is told apart: taken out means volume cannot change, so its other route is stiffness 1e9.
'-' = nothing taken out"""
import sys, os, gc, time, importlib, numpy as np, core, kit
from core import Field
from core.opt import OPT
OPT.update(nq=8, fac=1.8); here = os.path.dirname(os.path.abspath(__file__)); room = kit.turn([[0, 0], [3.6, 0], [3.6, 2.3], [0, 2.3]], .3); A = kit.turn([[.5, .3], [1.4, .5], [1.3, 1.], [.4, .8]], .3); B = kit.turn([[2.1, .9], [2.9, .7], [3., 1.2], [2.2, 1.5]], .3); push = lambda k: lambda q: np.stack([k*np.ones(len(q.x)), 0*q.w])
def stuffs(w):
    f = lambda n: w.get(n, 1.); return [[('viscosity', 'Viscosity', (f('viscosity'),)), ('inertia', 'Inertia', (f('inertia'),)), ('conduct', 'Conduct', (f('conduct'), 'T')), ('keep', 'Keep', (f('keep'), 'T'))],
        [('viscosity', 'Viscosity', (2*f('viscosity'),)), ('inertia', 'Inertia', (3*f('inertia'),)), ('volume', 'Volume', (5*f('volume'),)), ('conduct', 'Conduct', (5*f('conduct'), 'T')), ('keep', 'Keep', (2*f('keep'), 'T')), ('swell', 'Swell', (.03*f('swell'), 'T')), ('given', 'Given', ('force', push(3*f('given'))))],
        [('viscosity', 'Viscosity', (1.*f('viscosity'),)), ('viscosity', 'Viscosity', (4*f('viscosity'), 1., .3, 's')), ('sieve', 'Sieve', (30.*f('sieve'), 'v', 's')), ('drag', 'Drag', (2.*f('drag'),)), ('conduct', 'Conduct', (.2*f('conduct'), 'T'))]]
old = type('M', (), dict(memory={}, recall=lambda s, f, X, r, what: np.full(len(X), .4+.5*(r == 1)) if f == 'T' else np.stack([.2+0*X[:, 0], .1+0*X[:, 0]])))()
def run(gone=(), weak=()):
    w = {n: 1e9 if n == 'volume' else 1e-9 for n in weak}; laws = [[getattr(importlib.import_module('laws.'+m), c)(*a) for m, c, a in L if m not in gone] for L in stuffs(w)]; o = core.solve(dict(room=room, ends=[1], polys=[A, B], laws=laws, fields=[Field('v', 'flow', ('force',), net='volume rate'), Field('s', 'flow', where=(2,)), Field('T', 'plain', ('heating', 'loss'))], rate=10.), 1., (.37, .21), old); d = dict(N=o.sp.N, loops=o.sp.loops, left=o.sp.left)
    for k, P in ((1, A), (2, B)): X = kit.cen(P)+.6*(np.concatenate([P, (P+np.roll(P, -1, 0))/2])-kit.cen(P)); d['v%d' % k] = o.value('v', X)[-1]; d['T%d' % k] = o.value('T', X)[-1]
    d['s2'] = o.value('s', X)[-1]; return d
a = sys.argv[1:]
for pair in zip(a[::2], a[1::2]):
    t = time.time(); gone = tuple(sorted(set(pair)-{'-'})); r = dict(out=gone)
    for how in ('gone', 'weak'):
        for k in [k for k in sys.modules if k.startswith('laws.')]: del sys.modules[k]
        if how == 'gone': [os.rename(f'{here}/laws/{m}.py', f'{here}/laws/{m}.gone') for m in gone]
        importlib.invalidate_caches(); gc.collect()
        if how == 'weak' and 'viscosity' in gone: r[how] = 'not run'; continue
        try: r[how] = run(gone) if how == 'gone' else run((), gone)
        except Exception as e: r[how] = type(e).__name__+' '+str(e)[:90]
        if how == 'gone': [os.rename(f'{here}/laws/{m}.gone', f'{here}/laws/{m}.py') for m in gone]
        importlib.invalidate_caches()
    x, y = r['gone'], r['weak']; o = dict(out=gone)
    for how in ('gone', 'weak'): o[how] = r[how] if isinstance(r[how], str) else dict(N=r[how]['N'], loops=r[how]['loops'], left=float('%.2g' % r[how]['left']), T1=float('%.4g' % r[how]['T1'].mean()), v1=float('%.4g' % r[how]['v1'].mean()))
    if not isinstance(x, str) and not isinstance(y, str): o['differ_pct'] = {k: float('%.3g' % (100*abs(x[k]-y[k]).max()/max(abs(y[k]).max(), 1e-300))) for k in ('v1', 'v2', 's2', 'T1', 'T2')}
    o['sec'] = round(time.time()-t); kit.say(o)
