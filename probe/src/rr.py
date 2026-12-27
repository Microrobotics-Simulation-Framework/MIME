"""fitted reference: python rr.py rest A KEY,.. | python rr.py walk CASE H"""
import sys, json, os, time, numpy as np, ref, fresh, iface
os.makedirs('out', exist_ok=True); t = time.time()
if sys.argv[1] == 'walk':
    n, h = sys.argv[2], float(sys.argv[3]); S = int(sys.argv[4]) if len(sys.argv) > 4 else 32; r = ref.path(fresh.trip(n), h=h, dt=1/32, steps=S); json.dump(dict(case=n, h=h, F=np.array(r['F']).tolist()), open('out/refwalk_%s_%g.json' % (n, h), 'w')); print(n, h, time.time()-t)
else:
    a = float(sys.argv[2])
    for key in sys.argv[3].split(','):
        sc, _ = fresh.get(key); X = fresh.points(sc); M = []; U = []
        for h in (.45, .3):
            k = ref.size(ref.REST, h, {}); p = k.pop('p'); f = ref.flow(sc, np.zeros((iface.nbody(sc), 3)), p, a, h=h, **k); f.lifts(); G = f.units(); m = np.array([-f.force(s) for s in G]); M.append((m+m.T)/2); U.append(f.at(G, X, np.eye(len(G)).reshape(len(G), -1, 3)))
        own = float(np.abs(np.linalg.eigvals(np.linalg.solve(M[1], M[0]))-1).max()); json.dump(dict(key=key, a=a, R=M[1].tolist(), own=own, u=np.round(U[1], 8).tolist(), uown=float(np.sqrt(((U[1]-U[0])**2).sum((1, 2))/(U[1]**2).sum((1, 2))).max())), open('out/ref_%s_%g.json' % (key.replace(':', '_'), a), 'w')); print(key, a, own, np.diag(M[1]).round(3), round(time.time()-t), flush=True)
