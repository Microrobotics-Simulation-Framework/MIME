"""fitted reference work matrices: python refr.py A,.. KEY,..  (two sizes: their difference is the reference's own error)"""
import sys, json, os, time, zlib, numpy as np, ref, fresh, iface
os.makedirs('out', exist_ok=True); o = []
for key in sys.argv[2].split(','):
    sc, _ = fresh.get(key)
    for a in map(float, sys.argv[1].split(',')):
        r = dict(key=key, a=a); t = time.time()
        try:
            M = []
            for h in (.45, .3) if a < 1e3 else (.5, .4):
                k = ref.size(ref.REST, h, {}); p = k.pop('p'); f = ref.flow(sc, np.zeros((iface.nbody(sc), 3)), p, a, h=h, **k); f.lifts(); G = f.units(); m = np.array([-f.force(s) for s in G]); M.append((m+m.T)/2); r['dofs'] = int(f.n)
            r['R'] = M[1].tolist(); r['own'] = float(np.abs(np.linalg.eigvals(np.linalg.solve(M[1], M[0]))-1).max())
        except Exception as e: r['stop'] = repr(e)[:300]
        r['sec'] = round(time.time()-t); o.append(r); print(json.dumps(r), flush=True); json.dump(o, open('out/ref_%x.json' % zlib.crc32(' '.join(sys.argv[1:]).encode()), 'w'))
