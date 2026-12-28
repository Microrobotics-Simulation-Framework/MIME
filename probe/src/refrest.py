"""Reference for one instant by fitted elements: python refrest.py OUT.json S|P nt nr sharp : six motions, at rest and one dense step from still fluid."""
import sys, json, numpy as np
import scenes
c = {'S': (2.4, 3.07, 2.9), 'P': (2.4, 3.07, .7)}[sys.argv[2]]; o = dict(a=sys.argv[2:], rest=[], dense=[])
for k in range(6):
    e = np.eye(6)[k]; r = np.degrees(.025)
    scenes.BASE['R%d' % k] = dict(room=scenes.ROOM, body=scenes.BOX, path=dict(c0=c, d=tuple(e[:3]), tilt=((0, 0, 1), 0.), spin=tuple(e[3:])))
    scenes.BASE['Q%d' % k] = dict(room=scenes.ROOM, body=scenes.BOX, start='still', path=dict(c0=tuple(np.array(c) - .025 * e[:3]), d=tuple(e[:3]), tilt=(tuple(e[3:]) if k > 2 else (0, 0, 1), -r if k > 2 else 0.), spin=tuple(e[3:])))
import fem
mode = sys.argv[6]; sharp = float(sys.argv[5])
for k in range(6):
    for q, n in (('rest', 'R%d-thin-c'), ('dense', 'Q%d-dense-c')):
        if q not in mode: continue
        fem.march(scenes.scene(n % k), int(sys.argv[3]), int(sys.argv[4]), 1, 'tmp.npz', sharp=sharp); z = np.load('tmp.npz'); v = np.r_[z['F0'], z['T0']] if q == 'rest' else np.r_[z['F'][0], z['T'][0]]; o[q].append(v.tolist()); print(q, k, np.round(v, 4), flush=True); json.dump(o, open(sys.argv[1], 'w'))
