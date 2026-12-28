"""fitted reference work matrices of the scenes with many bodies: python refn.py A KIND,N ..  (two sizes)"""
import sys, json, os, time, zlib, numpy as np, ref, many, iface
os.makedirs('out', exist_ok=True); o = []; a = float(sys.argv[1]); SZ = os.environ.get('SZ')
for key in sys.argv[2:]:
    kind, n = key.split(','); sc = many.get(kind, int(n)); r = dict(kind=kind, nb=int(n), a=a); t = time.time()
    try:
        M = []
        for h in tuple(map(float, SZ.split(','))) if SZ else ((.45, .3) if int(n) < 5 else (.45, .35) if int(n) < 10 else (.6, .45)) if not a else (.5, .4) if a < 1e3 and int(n) < 5 else (.7, .6):
            k = ref.size(ref.REST, h, {}); p = k.pop('p'); f = ref.flow(sc, np.zeros((iface.nbody(sc), 3)), p, a, h=h, **k); f.lifts(); G = f.units(); m = np.array([-f.force(s) for s in G]); M.append((m+m.T)/2); r['dofs'] = int(f.n); print(key, h, f.n, round(time.time()-t), flush=True); r['R'] = M[-1].tolist()
        r['own'] = float(np.abs(np.linalg.eigvals(np.linalg.solve(M[1], M[0]))-1).max())
    except Exception as e: r['stop'] = repr(e)[:300]
    r['sec'] = round(time.time()-t); o.append(r); print(json.dumps(r)[:300], flush=True); json.dump(o, open('out/refn_%x.json' % zlib.crc32(' '.join(sys.argv[1:]).encode()), 'w'))
