"""small moves of one of two bodies along a line: python tiny.py OUT FORM H A X0 STEP COUNT [turn] [nq=..]   every window's edge passes over the other body, walls and lattice lines on the way"""
import sys, json, time, numpy as np, leanw, many, fresh
from rest import form
from iface import rect
kw = {q[:2]: int(q[3:]) for q in sys.argv if q[:3] == 'nq='}; z, h, a, x0, st, m = sys.argv[2], *map(float, sys.argv[3:7]), int(sys.argv[7]); th = .3 if 'turn' in sys.argv else 0.
def rot(P, t, c): u = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]); return np.asarray(P, float)@u+c
for i in range(m):
    x = x0+st*i; c = [(2.2, 1.6), (x, 1.9+.13*(x-4.))]; P = [np.array(rect(0, 0, 10., 5.), float), rot(rect(-.8, -.45, .8, .45), th, c[0]), rot([[-.8, -.5], [.8, -.5], [.1, .6]], th, c[1])]; t = time.time(); s = leanw.Space(P, c, (.37, .21), h, a, **form(z), **kw); d = dict(tiny=1, kw=kw, form=z, h=h, a=a, x=x, st=st, th=th, R=s.R().tolist(), n=s.n, sec=round(time.time()-t, 1)); open(sys.argv[1], 'a').write(json.dumps(d)+'\n')
    if i % 10 == 0: print(z, x, d['n'], d['sec'], np.diag(np.array(d['R'])).tolist(), flush=True)
