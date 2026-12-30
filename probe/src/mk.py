"""mk.py wide DENSITY | sheet DENSITY THICK [far|near] | both DENSITY THICK: makes the scene and its reference (two meshes)
wide: the ball of ball-100 in a room twice as wide (16 x 12), old flow made anew. sheet: that room, the old flow is only a thin double layer 3 above the ball's middle (2.2 from its face, 2.9 from the wall). both: the two together"""
import sys, json, numpy as np, ref8, fem8, score8
k, rho = sys.argv[1], float(sys.argv[2]); d = json.load(open('scenes/ball-%d.json' % rho)); C = np.array([8.3, 6.1]); mv = C-np.array(d['bodies'][0]['pose']['c']); b = d['bodies'][0]; b['pose']['c'] = C.tolist(); b['outline'] = (np.array(b['outline'])+mv).tolist(); d['room'] = [16., 12.]
for l in d['loads']:
    for p in l.get('parts', []): p['f'] = [f.replace('y-3.0499999999999998', 'y-6.1').replace('x-4.1500000000000004', 'x-8.3') for f in p['f']]
n = 'wide-%d' % rho
if k != 'wide': t = float(sys.argv[3]); n = '%s-%d-%s' % (k, rho, sys.argv[3]); d['sheet'] = dict(c=[8.3, 9.1], R=1.4, thick=t, speed=1.)
d['name'] = n; d['old'] = None if k == 'sheet' else 'old/wide-%d.npz' % rho
import os
if k == 'both': d['old'] = 'old/%s.npz' % n
json.dump(d, open('scenes/%s.json' % n, 'w'))
if k == 'both': e = dict(d); e.pop('sheet'); json.dump(e, open('scenes/tmp.json', 'w')); ref8.march('scenes/tmp.json')
if k != 'wide': fem8.FINE = (np.array([8.3, 9.1]), 1.4, t)
ref8.one('scenes/%s.json' % n, {})
