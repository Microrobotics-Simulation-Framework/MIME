"""wt.py: held-out cases for the second code, three forms side by side. python wt.py suite i-list level-list forms [nq]"""
import sys, json, os, traceback, numpy as np
import base, arm
SEED = 5820417739
FORMS = dict(P=(0, 0), S=(1, 0), W=(1, 1))
class Fixed:
    """stands for the generator that base.build draws its four offsets from"""
    def __init__(s, v): s.v = np.array(v, float)
    def random(s, n): return s.v[:n].copy()
class Rng:
    v = None
    def __getattr__(s, k): return getattr(np.random, k)
    def default_rng(s, *a): return Fixed(s.v)
class NP:
    random = Rng()
    def __getattr__(s, k): return getattr(np, k)
def case(nm, i, lv):
    g = np.random.default_rng([SEED, 100 + ['fin', 'hel', 'rod', 'par'].index(nm), i]); R = lambda a, b: float(g.uniform(a, b)); v = g.random(4); c = dict(base.CASE, h0=.25, L=lv, sr=.25 / 2**lv, sf=.5 / 2**lv, sc=.5 / 2**lv, beta=1., fix=2)
    if nm == 'fin': c.update(kind='ext', nz=2, rc=R(.15, .45), rf=R(.7, .92), nf=1 + i % 3 if i < 12 else 1 + i % 2, dl=10**R(-5, -1.5))
    if nm == 'hel': c.update(kind='hel', rf=(.9, .97)[i % 2], tz=(.03, .1)[(i // 2) % 2])
    if nm == 'rod': c.update(kind='hel', nf=0, rc=R(.35, .7), N=1)
    if nm == 'par':
        d = (1e-9, 1e-7, 1e-5, 1e-3)[i % 4] * (1 if i < 4 or i > 11 else -1); c.update(kind='hel', rf=.9, tz=.1); v[2] = ((.5 if i < 8 else 1. if i < 12 else .8) + d / .25 - .05) / .9      # an end plane d above a lattice plane
    return c, v
if __name__ == '__main__':
    nm, I, LV, forms = sys.argv[1], eval(sys.argv[2]), eval(sys.argv[3]), sys.argv[4]; nq = int(sys.argv[5]) if len(sys.argv) > 5 else 4; os.makedirs('out', exist_ok=True); base.np = NP()
    for i in I:
        for lv in LV:
            for f in forms:
                c, v = case(nm, i, lv); sp, li = FORMS[f]; c.update(split=sp, nq=nq); Rng.v = v; o = 'out/%s_%d_%d_%s.json' % (nm, i, lv, f)
                try:
                    arm.main(o, c, 'rows', 1e4, ['settled'], 0, bool(li)); d = json.load(open(o)); d['off'] = v.tolist(); d['nm'] = [nm, i, lv, f]
                except Exception as e: traceback.print_exc(); d = dict(nm=[nm, i, lv, f], case=c, error=repr(e)[:300])
                for r in d.get('runs', {}).values(): r.pop('E_steps', None); r['history'] = r['history'][-3:]
                json.dump(d, open(o, 'w'))
