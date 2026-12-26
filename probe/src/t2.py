"""Test 2. python t2.py FORM SCENE H GAP,..  Work matrices at fixed cell size; counts, and the count foretold for 3-D (each plane cell of size s stands for length / s cells)."""
import sys, json, os, time, numpy as np, near, scenes
fm, sn, h = sys.argv[1], sys.argv[2], float(sys.argv[3]); more = 'more' in sys.argv; F = near.FORMS[fm](); os.makedirs('out', exist_ok=True); o = []
if more:                                                               # more points: the check on the counting of integrals
    if fm == 'V': import vform; vform.OPT.update(nq=12, nqo=6, k=.5, cut=.2)
    elif fm == 'Z': import zpot_space; zpot_space.OPT.update(nq=14, nqo=10, nlow=9)
    else: import present; present.NG = 14
Q = [[[1., 0, 0]], [[0, 1., 0]], [[0, 0, 1.]]]
for g in map(float, sys.argv[4].split(',')):
    sc, P, off = scenes.FILM[sn](g); t = time.time(); D = {}; u = np.eye(3)
    try:
        for i in range(3):
            for j in range(i, 3): D[i, j] = u[i]+u[j] if i != j else u[i]
        ks = list(D); E, _ = F.near(sc, P, off, h, [[D[k].tolist()] for k in ks], [None]*6, 0., np.zeros((1, 2))); E = dict(zip(ks, 2*E)); R = np.array([[E[i, i] if i == j else (E[min(i, j), max(i, j)]-E[i, i]-E[j, j])/2 for j in range(3)] for i in range(3)])
        s = np.array(F.info['sizes']); r = dict(gap=g, R=R.tolist(), unknowns=F.info['unknowns'], rows=F.info['rows'], cells=len(s), least=float(s.min()), cells3=float((scenes.LONG[sn]/s).sum()))
    except Exception as e: r = dict(gap=g, stop=repr(e)[:300])
    r['sec'] = round(time.time()-t); o.append(r); print(json.dumps(r), flush=True)
    json.dump(dict(test=2, form=fm, scene=sn, h=h, more=more, rows=o), open('out/t2_%s_%s_%g%s.json' % (fm, sn, h, '_more' if more else ''), 'w'))
