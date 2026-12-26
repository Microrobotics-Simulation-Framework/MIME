"""local look at test 2: python go2.py SCENE H gaps [key=val]"""
import sys, json, time, numpy as np, near, scenes, vform
for z in sys.argv[4:]: k, v = z.split('='); vform.OPT[k] = type(vform.OPT[k])(float(v))
F = near.FORMS['V'](); sn, h = sys.argv[1], float(sys.argv[2]); ref = json.load(open('ref_%s.json' % sn)); u = np.eye(3)
for g in sys.argv[3].split(','):
    sc, P, off = scenes.FILM[sn](float(g)); t = time.time(); D = {(i, j): (u[i]+u[j] if i != j else u[i]) for i in range(3) for j in range(i, 3)}; E, _ = F.near(sc, P, off, h, [[d.tolist()] for d in D.values()], [None]*6, 0., np.zeros((1, 2))); E = dict(zip(D, 2*E)); R = np.array([[E[i, i] if i == j else (E[min(i, j), max(i, j)]-E[i, i]-E[j, j])/2 for j in range(3)] for i in range(3)])
    Q = np.array(ref[g]['R']); w = 100*(np.sort(np.linalg.eigvals(np.linalg.solve(Q, R)).real)[[0, -1]]-1); print('%-5s h %g gap %-6s low %7.2f high %7.2f  one by one' % (sn, h, g, *w), np.round(100*(np.diag(R)/np.diag(Q)-1), 2), F.info['unknowns'], F.info['rows'], F.info['points'], 'res %.0e' % F.info['res'], '%.1fs' % (time.time()-t), ['%.0e' % x for x in F.po.sp[0].hist], flush=True)
