import json, numpy as np, ref, outline as ol, scene10 as sc
for k in json.load(open('mixed.json')):
    d = sc.load(k, 'mixed.json'); S = ref.setup(d, 100., {})
    for b, P in zip(d['bodies'], S['shapes']): x, y = P.T; a = ((x*np.roll(y, -1)-y*np.roll(x, -1)).sum())/2; t = ref.rm.turn(P); print(k, b, 'corners', len(P), 'area off %.1e' % (a/ol.moments(ol.shape(b))[0]-1), 'sharp', (t > .3).sum(), 'least side %.1e' % np.hypot(*(P-np.roll(P, 1, 0)).T).min(), 'skin off %.1e' % abs(ol.dist(ol.shape(b), P)[0]).max())
