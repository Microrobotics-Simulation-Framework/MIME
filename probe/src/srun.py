"""python srun.py h out.jsonl scene .. -- FORM[,OPT=value..] ..: every form against one truth. Scenes: open set, X_.., arcsc names, fresh:SEED:NAME"""
import resource, sys, json, time, traceback, os, pickle, tempfile, importlib, numpy as np, mscene as ms, mref, mjudge, arcsc, xsc
def get(n): return __import__('sfsc').get(n) if n[:3] == 'sf_' else xsc.get(n) if n[:2] == 'X_' else arcsc.get(n) if n.split('_')[0] in ('cut', *arcsc.SH) else next(mjudge.scenes([n]))[1]
def truth(n, sc):
    D = os.path.join(tempfile.gettempdir(), 'srf_ref'); os.makedirs(D, exist_ok=True); f = os.path.join(D, n.replace(':', '_')+'.pkl')
    if os.path.exists(f): return pickle.load(open(f, 'rb'))
    r = mref.sample(sc, mref.Ref(sc, .4 if any(b['mat']['lam'] is not None for b in sc['bodies']) else .7)); pickle.dump(r, open(f, 'wb')); return r
def main():
    k = sys.argv.index('--'); h = float(sys.argv[1]); out = open(sys.argv[2], 'a')
    for n in sys.argv[3:k]:
        sc = get(n); r = None
        for v in sys.argv[k+1:]:
            p = v.split(','); m = importlib.import_module(p[0]); keep = dict(m.OPT); t = time.time(); d = dict(form=v, scene=n, h=h, off=(.37, .21), tag='need', warn=False)
            for q in p[1:]: a, b = q.split('='); m.OPT[a] = type(m.OPT[a])(float(b))
            try: o = m.solve(sc, h); d['sec'] = round(time.time()-t, 1); r = r or truth(n, sc); d.update(mjudge.score(sc, o, r)); d['warn'] = bool(o.warn); d['P'] = np.diag(o.P).tolist(); d['info'] = dict(o.info, gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6, 2))
            except Exception: d['crash'] = traceback.format_exc()[-160:]
            m.OPT.clear(); m.OPT.update(keep); out.write(json.dumps(d)+'\n'); out.flush(); mx = lambda k: round(100*max(d.get(k) or [0], key=abs), 2)
            print(n, v, d.get('crash') or ('single %s mix %s W %.2f vol %.3f inside %s flow %s near %s' % (mx('single'), mx('mix'), 100*d.get('W', 0), 100*d.get('vol', 0), mx('squeeze'), mx('flow'), mx('near')), d['info'], d['sec']), flush=True)
if __name__ == '__main__': main()
