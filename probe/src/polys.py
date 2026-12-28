"""python polys.py FORM out.jsonl N:B ..: an oval (half axes .5, .5 B) drawn with N sides, stiffness 10, gap .1; the answer may not jump as N grows"""
import sys, json, time, math, importlib, traceback, numpy as np, mscene as ms, mref
from mjudge import score
form = importlib.import_module(sys.argv[1])
for q in sys.argv[3:]:
    n, b = q.split(':'); n = int(n); b = float(b); a = 2*math.pi*(np.arange(n)+.3)/n; P = ms.drop(ms.rot(np.stack([.5*np.cos(a), .5*b*np.sin(a)], 1), .3)+[3, 0], .1); sc = ms.scene('o', ms.PLAIN, [(P, ms.mat(10.))]); d = dict(poly=form.__name__, n=n, b=b); t = time.time(); r = mref.sample(sc, mref.Ref(sc, .6))
    try: o = form.solve(sc, 1., (.37, .21)); d['sec'] = round(time.time()-t, 1); z = score(sc, o, r); d.update(bad=z['bad'], single=max(z.get('single', [9]), key=abs), mix=z.get('mix'), flow=max(z.get('flow', [9])))
    except NotImplementedError as e: d['cannot'] = str(e)
    except Exception: d['crash'] = traceback.format_exc()[-150:]
    print(json.dumps(d), flush=True); open(sys.argv[2], 'a').write(json.dumps(d)+'\n')
