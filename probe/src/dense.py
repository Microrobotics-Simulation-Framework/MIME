"""python dense.py FORM out.jsonl hst:SEED ..  one step in very dense fluid: the body's own true flow one step earlier is given (own enclosure's flow); force against the enclosure's. Scenes and truth of the attack seat (wscn.py, encl.py)"""
import os, sys, json, time, importlib, traceback, numpy as np, mscene as ms, encl, wscn
class Old:
    def __init__(s, e): s.e = e
    def flow(s, X): return np.asarray(s.e.flow(np.asarray(X, float))[0])[None]
def one(form, n):
    sc, s0 = wscn.make(n); e0 = encl.Enc(s0, 1.5, units=False); e0.above(); old = Old(e0); d = dict(form=form.__name__, scene=n, a=sc['a']); t = time.time()
    e = encl.Enc(sc, 1. if sc['a'] < 1e3 else 2., old=lambda X: e0.flow(X)[0], nq=12).run(); F = np.asarray(e.F, float).ravel()[:3]; d['truth'] = F.tolist(); d['tsec'] = round(time.time()-t, 1)
    for h in (1., .5):
        t = time.time()
        try: o = form.solve(sc, h=h, off=(.37, .21), old=old); f = np.asarray(o.F, float)[0]; d['h%g' % h] = dict(F=f.tolist(), err=float(100*abs(f-F).max()/abs(F).max()), warn=bool(o.warn), W=float(o.W), sec=round(time.time()-t, 1))
        except Exception: d['h%g' % h] = dict(crash=traceback.format_exc()[-400:])
    return d
if __name__ == '__main__':
    if os.environ.get('PTS'):
        import zpot_space; zpot_space.OPT.update(zip(('nq', 'nqo', 'nlow'), map(int, os.environ['PTS'].split(',')))); print(zpot_space.OPT)
    form = importlib.import_module(sys.argv[1])
    for n in sys.argv[3:]:
        try: d = one(form, n)
        except Exception: d = dict(scene=n, crash=traceback.format_exc()[-500:])
        print(json.dumps(d), flush=True); open(sys.argv[2], 'a').write(json.dumps(d)+'\n')
