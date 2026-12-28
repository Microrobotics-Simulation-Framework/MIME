"""fresh random poses at rest: python fr.py OUT FORM H,H.. NUMBERS   FORM lean, leanb, Z; the seed from FS"""
import sys, json, time, importlib, numpy as np, fresh, iface
form = sys.argv[2]
for i in map(int, sys.argv[4].split(',')):
    sc, off, inf = fresh.pose(i)
    for h in map(float, sys.argv[3].split(',')):
        t = time.time(); d = dict(key='p%d' % i, form=form, h=h, **inf)
        try:
            if form == 'Z': import zpot; r = zpot.rest(sc, h=h, off=tuple(off*h), pts=np.zeros((1, 2))+.01); d.update(R=np.array(r['R']).tolist(), matrix=r['matrix'], solver=r['solver'], unknowns=r['unknowns'], warn=bool(r['warn']))
            else:
                L = importlib.import_module(form); S = iface.placed(sc, np.zeros((iface.nbody(sc), 3))); s = L.Space([np.array(sc['wall']['rooms'][0], float)]+[L.ring(q['disc'][:2], q['disc'][2]) if q['disc'] else np.array(q['rim'][0], float) for q in S], [q['ref'] for q in S], off*h, h); d.update(R=s.R().tolist(), matrix=s.nnz, unknowns=s.n, pts=s.npt)
        except Exception as e: d['stop'] = repr(e)[:200]
        d['sec'] = round(time.time()-t); open(sys.argv[1], 'a').write(json.dumps(d)+'\n'); print(d, flush=True)
