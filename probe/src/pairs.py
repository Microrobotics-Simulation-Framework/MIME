"""python pairs.py: deletion test. One scene with every law; then each law is taken out (its file made unreadable, its entries dropped from the materials) and the rest must still run. Pair lines = lines outside a law's own file that name it, in laws/ and core/, plus a failed run.
Control: a law of heat that reads the flow law's number by name (planted) must be caught"""
import sys, os, re, json, time, importlib, numpy as np, mscene as ms, core
from core import Field
here = os.path.dirname(os.path.abspath(__file__)); T = lambda P: ms.rot(P, .3)+np.array([1.1, .7]); room = T(ms.PLAIN); A, B = T(ms.drop(ms.bar(2.2, 0, 1.4, .6, .2), .1)), T(ms.bar(4.2, 1.8, 1.2, .8, .4))
push = lambda q: np.stack([3*np.ones(len(q.x)), 0*q.w])
STUFFS = [[('viscosity', 'Viscosity', (1.,)), ('inertia', 'Inertia', (1.,)), ('conduct', 'Conduct', (1., 'T')), ('keep', 'Keep', (1., 'T')), ('sound', 'Squeeze', (1.,)), ('sound', 'Rush', (1.,))],
          [('viscosity', 'Viscosity', (2.,)), ('inertia', 'Inertia', (3.,)), ('volume', 'Volume', (5.,)), ('conduct', 'Conduct', (5., 'T')), ('keep', 'Keep', (2., 'T')), ('swell', 'Swell', (.3, 'T')), ('given', 'Given', ('force', push)), ('sound', 'Squeeze', (3.,)), ('sound', 'Rush', (3.,))],
          [('viscosity', 'Viscosity', (4., 1., .3, 's')), ('sieve', 'Sieve', (30., 'v', 's')), ('drag', 'Drag', (2.,)), ('conduct', 'Conduct', (.2, 'T')), ('sound', 'Squeeze', (2.,)), ('sound', 'Rush', (1.,))]]
PLANT = '''"""planted: conductivity taken from the flow law of the same stuff"""
from laws.conduct import Conduct as C
class Conduct(C):
    def rows(s, q): mu = next(l.mu for l in q.sp.laws[q.r] if type(l).__name__ == 'Viscosity'); return super().rows(q)+[r for r in super().rows(q) if mu < 0]
'''
def run(gone=(), plant=False):
    make = lambda m, c, a: getattr(importlib.import_module('planted_heat' if plant and m == 'conduct' else 'laws.'+m), c)(*a); laws = [[make(*x) for x in L if x[0] not in gone] for L in STUFFS]
    o = core.solve(dict(room=room, ends=[1], polys=[A, B], laws=laws, fields=[Field('v', 'flow', ('force',), net='volume rate'), Field('s', 'flow', where=(2,)), Field('T', 'plain', ('heating', 'loss')), Field('p', 'plain')], rate=10.), 1.); z = o.Z[:, -1]; return dict(N=o.sp.N, loops=o.sp.loops, power=float(z@o.F[:, -1]), ok=bool(np.isfinite(z).all()))
def names(m, files):
    """lines that name a law's file or classes; the word for a role or a quantity is not a name of a law"""
    own = re.findall(r'^class (\w+)', open(os.path.join(here, 'laws', m+'.py')).read(), re.M); hit = []
    for f in files:
        for i, l in enumerate(open(f), 1):
            if re.search(r'laws\.%s\b|from \.%s\b|\b(%s)\b' % (m, m, '|'.join(own)), l): hit.append('%s:%d' % (os.path.relpath(f, here), i))
    return hit
if __name__ == '__main__':
    t = time.time(); L = sorted({x[0] for S in STUFFS for x in S}); files = [os.path.join(here, d, f) for d in ('core', 'laws') for f in os.listdir(os.path.join(here, d)) if f.endswith('.py')]; print(json.dumps(dict(all=run(), sec=round(time.time()-t))), flush=True); words = 'viscos fluid heat sound rigid tissue temperature voltage density porous solid soft body water gas elastic magnet'.split()
    print(json.dumps(dict(words_in_core=[(os.path.basename(f), i, w) for f in files if '/core/' in f for i, l in enumerate(open(f), 1) for w in words if w in l.lower()])), flush=True)
    for plant in (False, True):
        open(os.path.join(here, 'planted_heat.py'), 'w').write(PLANT)
        for m in (L if not plant else ['viscosity', 'drag']):
            for k in [k for k in sys.modules if k.startswith('laws.')]: del sys.modules[k]
            f = os.path.join(here, 'laws', m+'.py'); hit = names(m, [g for g in files if g != f]+([os.path.join(here, 'planted_heat.py')] if plant else [])); os.rename(f, f+'.gone'); importlib.invalidate_caches()
            try: r = run((m,), plant)
            except Exception as e: r = dict(fails=type(e).__name__+' '+str(e)[:80])
            finally: os.rename(f+'.gone', f); importlib.invalidate_caches()
            print(json.dumps(dict(out=m, planted=plant, named_at=hit, run=r, sec=round(time.time()-t))), flush=True)
    os.remove(os.path.join(here, 'planted_heat.py'))
