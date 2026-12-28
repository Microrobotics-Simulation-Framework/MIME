"""python mjudge.py FORM h offx offy out.jsonl scene ..   FORM = module name with solve(sc, h, off, old). Scenes: names of the open set, or fresh:SEED:NAME, or march:NAME. Truth made on the spot."""
import sys, json, time, traceback, importlib, numpy as np, mscene as ms, mref
from t_conv import worst, rms
def nice(v): return float('%.4g' % v)
def score(sc, o, r):
    """o: Answer, r: truth (sample). All as fractions"""
    X, Y = ms.points(sc); m = len(sc['loads']); nl = any(x['n'] != 1 for x in [sc['fluid']]+[c['mat'] for c in sc['bodies']]); z = {}; A = o.flow(X); B = o.flow(Y) if len(Y) else np.zeros((m+1, 0, 2)); z['bad'] = bool(not (np.isfinite(A).all() and np.isfinite(B).all() and np.isfinite(o.P).all()))
    if m: d = np.diag(o.P)/np.diag(r['P'])-1; z['single'] = d.round(5).tolist(); e = d if nl else worst(np.asarray(o.P), r['P']); z['mix'] = [nice(e.min()), nice(e.max())]
    if abs(r['W']) > 1e-12: z['W'] = nice(o.W/r['W']-1)
    if abs(r['F']).sum() > 0: z['F'] = nice(abs(np.asarray(o.F)-r['F']).max()/abs(r['F']).max())
    c = [j for j in range(m+1) if rms(r['A'][j:j+1]) > 1e-12]; z['flow'] = [nice(rms(A[j:j+1]-r['A'][j:j+1])/rms(r['A'][j:j+1])) for j in c]; z['near'] = [nice(rms(B[j:j+1]-r['B'][j:j+1])/rms(r['B'][j:j+1])) for j in c] if B.shape[1] else []
    kept, net = [], []
    for b, body in enumerate(sc['bodies']):
        p = np.array(body['poly']); w = ms.outline(p); f = np.einsum('jnd,nd->j', o.flow(w[:, :2]), w[:, 2:]); a = body['mat']['rate']*ms.area(p); hard = body['mat']['lam'] is None or body['mat']['mu'] is None
        for j in c: sl = max(abs(r['vol'][:, j]).max(), .1*float(np.sqrt((r['B'][j]**2).sum(1)).max())); (kept if hard else net).append(abs(f[j]-((a if j == m else 0.) if hard else r['vol'][b, j]))/sl)
        if not hard: y = r['div'][b]; x = ms.divergence(o.flow, p); q = np.sqrt((y**2).mean(1)); z['squeeze'] = [nice(np.sqrt(((x[j]-y[j])**2).mean())/max(q[j], .1*q.max())) for j in c]
    if kept: z['vol'] = nice(max(kept))
    if net: z['net'] = nice(max(net))
    return z
def scenes(names):
    O = ms.openset()
    for n in names:
        if n.startswith('fresh:'): import mfresh; _, s, k = n.split(':'); yield n, mfresh.fresh(int(s))[k]
        else: yield n, O[n]
def main():
    form = importlib.import_module(sys.argv[1]); h = float(sys.argv[2]); off = (float(sys.argv[3]), float(sys.argv[4])); out = open(sys.argv[5], 'a')
    for n, sc in scenes([x for x in sys.argv[6:] if not x.startswith('march:')]):
        t = time.time(); d = dict(form=sys.argv[1], scene=n, h=h, off=off, tag=sc['tag'])
        try: o = form.solve(sc, h=h, off=off); d['sec'] = round(time.time()-t, 1); r = mref.sample(sc, mref.Ref(sc, .4 if any(b['mat']['lam'] is not None for b in sc['bodies']) else .7)); d.update(score(sc, o, r)); d.update(warn=bool(o.warn), mark=nice(o.mark or 0), info={k: v for k, v in o.info.items() if isinstance(v, (int, float))}, ref=round(time.time()-t-d['sec'], 1))
        except NotImplementedError as e: d['cannot'] = str(e)
        except Exception: d['crash'] = traceback.format_exc()[-300:]
        print(json.dumps(d), flush=True); out.write(json.dumps(d)+'\n'); out.flush()
    import mmarch
    for n in [x[6:] for x in sys.argv[6:] if x.startswith('march:')]:
        t = time.time(); q = ms.marches()[n] if ':' not in n else __import__('mfresh').marches(int(n.split(':')[0]))[n.split(':')[1]]; d = dict(form=sys.argv[1], march=n, h=h, off=off)
        try: d['a'] = mmarch.march(lambda sc, old: form.solve(sc, h=h, off=off, old=old), q)
        except NotImplementedError as e: d['cannot'] = str(e)
        except Exception: d['crash'] = traceback.format_exc()[-700:]
        if 'a' in d: d['r'] = mmarch.march(lambda sc, old: mref.solve(sc, .7, old), q)
        d['sec'] = round(time.time()-t, 1); out.write(json.dumps(d)+'\n'); out.flush()
if __name__ == '__main__': main()
