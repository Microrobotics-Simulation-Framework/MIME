import sys, numpy as np, scipy.linalg as la, jscn, jnw, json
for a in sys.argv[1:]:
    sc, cell, dt = a.split(':'); cell, dt = float(cell), float(dt); d = jscn.load(sc); m = jscn.march(d); s = jnw.make('N', d, cell, dt, tuple(int(v) for v in m['room'])); out = []
    for k in range(1, 5):
        c0, c1 = m['pose'](k*dt), m['pose']((k+1)*dt); a0, a1 = s.lists(c0)[0], s.lists(c1)[0]; act = np.intersect1d(a0, a1); act = act[act > 2]; M = [s.mats(c)[0].tocsr()[act][:, act].toarray() for c in (c0, c1)]; g = 1/np.sqrt(np.diag(M[0]).clip(1e-300)); A, B = (g[:, None]*M[i]*g for i in (1, 0)); B += 1e-14*np.eye(len(act))
        try: e = la.eigh(A, B, eigvals_only=True, subset_by_index=[len(act)-3, len(act)-1]); lo = la.eigvalsh(B, subset_by_index=[0, 0])[0]
        except Exception as x: out.append(str(x)[:40]); continue
        out.append(('%.3g' % e[-1], '%.1e' % lo))
    print(a, len(act), out, flush=True)
