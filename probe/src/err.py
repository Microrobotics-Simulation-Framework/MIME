"""errors at rest or in one dense step: python err.py FORM A KEY,KEY.. H,H..  -> out/err_*.json: force matrix and flow at given points, six lattice corners each"""
import sys, json, os, time, zlib, numpy as np, near, iface, fresh
fm, a, H = sys.argv[1], float(sys.argv[2]), [float(x) for x in sys.argv[4].split(',')]; PLUS = 'plus' in sys.argv; F = near.FORMS[fm]();
if PLUS and fm == 'Z': import zpot_space; zpot_space.OPT.update(nq=14, nqo=10, nlow=9)
if PLUS and fm == 'V': import vform; vform.OPT.update({k: int(round(v*1.4)) for k, v in vform.OPT.items() if k in ('nq', 'nqo', 'nt')})
if PLUS and fm == 'P': import present; present.NG = 14
os.makedirs('out', exist_ok=True); o = []
for h in H:
    for key in sys.argv[3].split(','):
        sc, _ = fresh.get(key); X = fresh.points(sc); n = 3*iface.nbody(sc); u = np.eye(n); D = [(i, i) for i in range(n)]+[(i, j) for i in range(n) for j in range(i+1, n)]; q = [(u[i]+u[j] if i != j else u[i]).reshape(-1, 3).tolist() for i, j in D]
        for k, off in enumerate(fresh.offs(h)):
            t = time.time(); r = dict(form=fm, a=a, key=key, h=h, k=k, plus=PLUS)
            try:
                E, V = F.near(sc, np.zeros((n//3, 3)), off, h, q, [None]*len(q), a, X); E = dict(zip(D, 2*E)); r['R'] = [[E[i, i] if i == j else (E[min(i, j), max(i, j)]-E[i, i]-E[j, j])/2 for j in range(n)] for i in range(n)]; r['u'] = np.round(V[:n], 7).tolist(); r['cells'] = len(F.info['sizes']); r['n'] = int(F.info['unknowns'])
            except Exception as e: r['stop'] = repr(e)[:200]
            r['sec'] = round(time.time()-t, 1); o.append(r); print({z: v for z, v in r.items() if z not in 'Ru'}, np.diag(r['R']).round(3) if 'R' in r else '', flush=True)
            json.dump(o, open('out/err_%s_%x.json' % (fm, zlib.crc32(' '.join(sys.argv[1:]).encode())), 'w'))
