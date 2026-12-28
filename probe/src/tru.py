"""python tru.py out.jsonl SCENE ..  is the bench's truth right? the enclosure of the attack seat (both sides) against the bench's own reference, load by load"""
import sys, json, time, traceback, numpy as np, mscene as ms, mref, mfresh, encl
def get(n):
    if n.startswith('fresh:'): _, s, k = n.split(':'); return mfresh.fresh(int(s))[k]
    return ms.openset()[n]
for n in sys.argv[2:]:
    d = dict(scene=n)
    try:
        sc = get(n); t = time.time(); e = encl.Enc(sc, .7).run(); d.update(up=np.diag(e.Eup).tolist(), lo=np.diag(e.Elo).tolist(), jump=float(e.jump), sec=time.time()-t, mu=str(sc['bodies'][0]['mat']))
        for h0 in (.4, .2):
            r = mref.solve(sc, h0)
    except Exception: d['crash'] = traceback.format_exc()[-600:]
    print(json.dumps(d), flush=True); open(sys.argv[1], 'a').write(json.dumps(d)+'\n')
