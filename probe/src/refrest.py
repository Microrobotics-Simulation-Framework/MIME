"""Reference for one instant by fitted elements: python refrest.py OUT.json m|p|t|q nt nr sharp modes : six motions, at rest and one step from still fluid (mid: density/step 200, dense: 4e4)."""
import sys, json, numpy as np
import scenes
b = {'m': (4, (1.93, 2.07, 1.9), (.8, .6, .5)), 'p': (4, (1.93, 2.07, .4), (.8, .6, .3)), 't': (3, (1.46, 1.54, 1.42), (.6, .45, .4)), 'q': (3, (1.46, 1.54, .35), (.6, .45, .25))}[sys.argv[2]]; c = b[1]; o = dict(a=sys.argv[2:], rest=[], mid=[], dense=[])
room = dict(kind='box', lo=(0., 0., 0.), hi=(float(b[0]),) * 3); body = dict(kind='box', half=b[2]); dt = dict(rest=.025, mid=.05, dense=.025)
for k in range(6):
    e = np.eye(6)[k]
    for n, d in (('Rrest%d', 0), ('Qmid%d', .05), ('Qdense%d', .025)):
        scenes.BASE[n % k] = dict(room=room, body=body, start='slow' if d == 0 else 'still', path=dict(c0=tuple(np.array(c) - d * e[:3]), d=tuple(e[:3]), tilt=(tuple(e[3:]) if k > 2 else (0, 0, 1), -np.degrees(d) if k > 2 else 0.), spin=tuple(e[3:])))
import fem
mode = sys.argv[6].split('+'); sharp = float(sys.argv[5])
for k in range(6):
    for q, n in (('rest', 'Rrest%d-thin-c'), ('mid', 'Qmid%d-mid-b'), ('dense', 'Qdense%d-dense-c')):
        if q not in mode: continue
        fem.march(scenes.scene(n % k), int(sys.argv[3]), int(sys.argv[4]), 1, 'tmp.npz', sharp=sharp); z = np.load('tmp.npz'); v = np.r_[z['F0'], z['T0']] if q == 'rest' else np.r_[z['F'][0], z['T'][0]]; o[q].append(v.tolist()); print(q, k, np.round(v, 4), flush=True); json.dump(o, open(sys.argv[1], 'w'))
