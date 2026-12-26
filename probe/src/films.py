"""Reference work matrices for test 2: python films.py SCENE GAP,.."""
import sys, json, os, numpy as np, ref, scenes
os.makedirs('out', exist_ok=True); n = sys.argv[1]; o = {}
for g in map(float, sys.argv[2].split(',')):
    sc, P, off = scenes.FILM[n](g); a = []
    for h in (.5, .4, .3): a.append(np.array(ref.rest(sc, h)['R'])); a[-1] = (a[-1]+a[-1].T)/2; print(n, g, h, np.diag(a[-1]), flush=True)
    w = [float(np.abs(np.linalg.eigvals(np.linalg.solve(a[-1], b))-1).max()) for b in a[:-1]]; print('own change', w, flush=True); o['%g' % g] = dict(R=a[-1].tolist(), own=w)
    json.dump(o, open('out/ref_%s.json' % n, 'w'))
