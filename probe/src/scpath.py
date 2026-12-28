"""python scpath.py FORM h out.jsonl NAME ..   paths of scenes at rest (path:SEED:NAME) and steps with inertia (mv:SEED:NAME, or scx:NAME). FORM ref: the reference on its finer mesh, with its own error"""
import os, sys, json, time, traceback, importlib, numpy as np, mscene as ms, mref, scs, scx, mmarch
from t_conv import worst
def main():
    f, h, out = sys.argv[1], float(sys.argv[2]), open(sys.argv[3], 'a'); S = importlib.import_module(f).solve
    for n in sys.argv[4:]:
        k, *q = n.split(':'); t = time.time(); d = dict(form=f, h=h, path=n, var=os.environ.get('VARIANT', '')); sq = lambda a: np.sqrt((a**2).mean((1, 2)))
        if k == 'path':
            o = []
            for i, sc in enumerate(scs.paths(int(q[0]))[q[1]]):
                t1 = time.time(); X, Y = ms.points(sc); n1 = len(mref.mesh(sc, 1.)[1]); e = dict(i=i, tri=n1); b = None        # very narrow gaps: the mesh grows without end; then no reference
                if n1 < 2e5: a, b = (mref.Ref(sc, z) for z in ((.7, .35) if n1 < 12e3 else (1.4, 1.))); A = b.flow(X)[:-1]; e.update(T=np.diag(b.Pm).tolist(), own=float(abs(worst(a.Pm, b.Pm)).max()), ownflow=(sq(a.flow(X)[:-1]-A)/sq(A)).tolist())
                try:
                    if f == 'mform_none': raise NotImplementedError('no form')
                    r = S(sc, h=h, off=(.37, .21)); e.update(P=np.diag(r.P).tolist(), warn=bool(r.warn), mark=float(r.mark or 0))
                    if b is not None: w = worst(np.asarray(r.P), b.Pm); e.update(mix=[float(w.min()), float(w.max())], flow=(sq(r.flow(X)[:-1]-A)/sq(A)).tolist())
                except NotImplementedError as x: e['cannot'] = str(x)
                except Exception: e['crash'] = traceback.format_exc()[-300:]
                a = b = None; e['sec'] = round(time.time()-t1, 1); o.append(e); print(n, i, {a: (np.round(np.asarray(v, float), 5).tolist() if a not in ('cannot', 'crash') else v) for a, v in e.items()}, flush=True)
            d['a'] = o
        else:
            seq = scs.moves(int(q[0]))[q[1]] if k == 'mv' else scx.paths(0)[q[0]]; R = lambda z: mmarch.march(lambda sc, old: mref.solve(sc, z, old), seq)
            try: d['a'] = mmarch.march(lambda sc, old: S(sc, h=h, off=(.37, .21), old=old), seq)
            except NotImplementedError as x: d['cannot'] = str(x)
            except Exception: d['crash'] = traceback.format_exc()[-500:]
            d['r1'], d['r'] = R(.7), R(.35)
        d['sec'] = round(time.time()-t, 1); out.write(json.dumps(d)+'\n'); out.flush()
        if 'crash' in d or 'cannot' in d: print(d.get('crash') or d.get('cannot'), flush=True)
if __name__ == '__main__': main()
