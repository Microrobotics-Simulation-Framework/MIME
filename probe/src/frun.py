"""python frun.py SCENE [options of run.py] [hb=.5 near=(..)]: run.py on the drawn scenes; the answer at every number of points is kept (file.nN.npz)"""
import sys, numpy as np, fscene, lay, scene3 as sc
o = [a for a in sys.argv if a[:3] in ('hb=', 'nea')]; sys.argv = [a for a in sys.argv if a not in o]; o = {a.split('=', 1)[0]: eval(a.split('=', 1)[1]) for a in o}; B = lay.Model
if o:
    class M(B):
        def __init__(s, S, h, hb, near, *a, **k): B.__init__(s, S, h, o.get('hb', hb), o.get('near', near), *a, **k)
    lay.Model = M
sv = np.savez_compressed
def keep(f, **k): import json; sv(f, **k); sv(f.replace('.npz', '.n%d.npz' % json.loads(k['row'])['n']), **k)
np.savez_compressed = keep; exec(open('run.py').read())
