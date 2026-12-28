"""python arcrun.py FORM h offx offy out.jsonl scene ..   as mjudge.py, scenes of arcsc.py or of the open set; also counts functions at a point"""
import sys, json, time, traceback, importlib, numpy as np, mscene as ms, mref, arcsc
from mjudge import score, nice
def main():
    form = importlib.import_module(sys.argv[1]); h = float(sys.argv[2]); off = (float(sys.argv[3]), float(sys.argv[4])); out = open(sys.argv[5], 'a'); C = []; old = form.Form.cells
    def cells(s, X, r):
        for g in old(s, X, r): C.append((len(g[0]), len(g[1]))); yield g
    form.Form.cells = cells; O = ms.openset()
    for n in sys.argv[6:]:
        sc = O[n] if n in O else arcsc.get(n); t = time.time(); d = dict(form=sys.argv[1], scene=n, h=h, off=off, tag='need'); C.clear()
        try:
            o = form.solve(sc, h=h, off=off); d['sec'] = round(time.time()-t, 1); c = np.array(C); d['fun'] = [int((c[:, 0]*c[:, 1]).sum()/c[:, 0].sum()), int(c[:, 1].max())]; r = mref.sample(sc, mref.Ref(sc, .5)); d.update(score(sc, o, r)); d.update(faces=len(o.form.G.pieces), P=np.asarray(o.P).ravel().tolist(), R=np.asarray(r['P']).ravel().tolist(), info=o.info)
        except NotImplementedError as e: d['cannot'] = str(e)
        except Exception: d['crash'] = traceback.format_exc()[-400:]
        print(json.dumps({k: v for k, v in d.items() if k not in 'PR'}), flush=True); out.write(json.dumps(d)+'\n'); out.flush()
if __name__ == '__main__': main()
