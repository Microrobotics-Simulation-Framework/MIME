"""python runr.py out.json scene gap p eps / ...: reference matrices and probe velocities."""
import sys, json, time, numpy as np, ref
from scenes import make
f = open(sys.argv[1], 'a')
for c in ' '.join(sys.argv[2:]).split('/'):
    name, g, p, e = c.split(); t = time.time()
    try:
        nm, _, al = name.partition('@'); al = float(al) if al else 0.; sc, Q = make(nm, float(g)); o = ref.resist(sc, int(p), alpha=al, eps=float(e), probe=[tuple(map(float, q)) for q in Q])
        r = dict(name=name, g=float(g), p=int(p), eps=float(e), N=o[1], div=o[2], R=o[0].tolist(), v=np.array(o[3]).tolist(), t=round(time.time() - t, 1))
    except Exception as x: r = dict(case=c, error=repr(x)[:300])
    f.write(json.dumps(r) + '\n'); f.flush(); print({k: v for k, v in r.items() if k not in ('R', 'v')}, np.round(np.diag(r['R']), 5).tolist() if 'R' in r else '', flush=True)
