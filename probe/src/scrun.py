"""python scrun.py h offx,offy out.jsonl scene .. -- FORM ..   each form against the fitted mesh (finer of two), which first tells its own error. FORM 'none': the reference alone; 'two': the second reference against the first"""
import sys, json, time, traceback, importlib, resource, numpy as np, mscene as ms, mref, mjudge, scs
from t_conv import compare
nice = lambda v: float('%.4g' % v)
def truth(sc):
    q = .4 if any(b['mat']['lam'] is not None for b in sc['bodies']) else .7; a, b = (mref.Ref(sc, x) for x in (q, q/2)); A, B = mref.sample(sc, a), mref.sample(sc, b); c = compare(sc, A, B); return B, {k: nice(v) if not isinstance(v, list) else v for k, v in c.items()}
class Two:
    def __init__(s, r): s.r, s.P, s.W, s.F, s.flow, s.warn, s.mark, s.info = r, r.Pm, r.W, r.F, r.flow, False, 0., dict(unknowns=r.nv*2)
def run(form, sc, h, off):
    if form == 'two': import two; return Two(two.ref(sc))
    return importlib.import_module(form).solve(sc, h=h, off=off)
def main():
    k = sys.argv.index('--'); h = float(sys.argv[1]); off = tuple(map(float, sys.argv[2].split(','))); out = open(sys.argv[3], 'a')
    for n in sys.argv[4:k]:
        sc = scs.get(n); t = time.time(); r, own = truth(sc); d0 = dict(scene=n, own=own, tref=round(time.time()-t, 1), T=np.asarray(r['P']).tolist())
        for f in sys.argv[k+1:]:
            d = dict(d0, form=f, h=h, off=off); t = time.time()
            if f != 'none':
                try: o = run(f, sc, h, off); d['sec'] = round(time.time()-t, 1); d.update(mjudge.score(sc, o, r)); d.update(Pm=np.asarray(o.P).tolist() if h > .4 else None, warn=bool(o.warn), mark=nice(o.mark or 0), info={a: v for a, v in o.info.items() if isinstance(v, (int, float))}, gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6, 2))
                except NotImplementedError as e: d['cannot'] = str(e)
                except Exception: d['crash'] = traceback.format_exc()[-400:]
            m = lambda z: 100*max(np.ravel(d.get(z) or [0.]), key=abs); print(n, f, 'own', own, '|', d.get('cannot') or d.get('crash') or 'single %.2f mix %.2f W %.2f F %.2f vol %.3f net %.2f inside %.1f flow %.1f near %.1f warn %s %.2g' % (*map(m, 'single mix W F vol net squeeze flow near'.split()), d.get('warn'), d.get('mark', 0)), d.get('sec'), flush=True); out.write(json.dumps(d)+'\n'); out.flush()
if __name__ == '__main__': main()
