"""addhold.py SCENE ...: FADEcut, force that holds a gliding body when the matter brings its true flow; CELLS"""
import sys, json, math, time, numpy as np, scene8, scene9, os
from two import held
from run9 import form
class Moved:
    def __init__(s, F, h, tau=0): s.F, s.h, s.tau = F, h, tau
    def __call__(s, x):
        y = np.atleast_2d(x)-s.h; u = s.F(y)
        for _ in range(3 if s.tau else 0): u = s.F(y-s.tau*u)
        return u
for n in sys.argv[1:]:
    d = json.load(open('sc/%s.json' % n)); P = np.array(d['bodies'][0]['rest']); po = d['bodies'][0]['pose']; box = len(P) == 4; k = dict(box=tuple(np.ptp(P, 0))) if box else dict(R=float(np.hypot(*P[0]))); h = np.array(d['shift'])
    for p in ('FLAGSHIP', 'HARD'):
        F = scene8.Field('st/%s-%s-start.npz' % (d['flow'], p))
        for cell in [float(c) for c in os.environ.get('CELLS', '1 .5 .25').split()]:
            t = time.time(); a = scene9.POINT[p]/.05; s = form('box' if box else 'disc', cell, a, L=tuple(d['room']), **k); f = held(s, (*po['c'], po['th']), a, d['hold']['V'], Moved(F, h, d.get('carry', 0))); print(json.dumps(dict(who='add', scene=n, point=p, cell=cell, k={}, F=dict(hold=np.asarray(f)[:2].tolist()), n=int(s.nun), pts=int(sum(s.npt)), sec=round(time.time()-t), gib=0)), flush=True)
