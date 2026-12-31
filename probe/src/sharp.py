"""sharp.py VAR NAME1+NAME2 GAPS LEVELS: two sharp bodies as in twotri.py; VAR A: slope term; N: none; C: none, and the tables carry the film's own factor:
gA = fA x len/(DA + DB) x (1 - fB (1 - (1 - tA)^2)); the bodies' motions keep the plain weights. P: planted, C with 1 - tA for its square (slip on the partner)."""
import os, sys, json, time; os.environ['TAU'] = '0'
import numpy as np
import twotri; from twotri import *
class New(Two):
    VAR = 'C'
    def fields(s, X):
        if s.VAR in 'AN': return super().fields(X)
        x, y = T.xy(X); A, B = s.A, s.B; DA, DB = A.dist(x, y), B.dist(x, y); g = DA+DB; gi = g.inv(); t = DA*gi; h = H3(t); fA, fB = fade(DA, FADE), fade(DB, FADE); wA = fA-fA*fB*h; wB = fB-fA*fB*(1-h); wR = (1-fA)*(1-fB); lf = []
        q = (lambda z: z) if s.VAR == 'P' else (lambda z: z*z); gA = fA*gi*.5*(1-fB*(1-q(1-t))); gB = fB*gi*.5*(1-fA*(1-q(t)))
        if s.VAR == 'D': gA = wA*gi*.5*(1+2*t).inv(); gB = wB*gi*.5*(3-2*t).inv()
        for b, D, w in ((A, DA, wA), (B, DB, wB)): X1, Y1 = x-b.c[0], y-b.c[1]; lf += [w*a for a in (Y1, -X1, (X1*X1+Y1*Y1)*(-.5))]+[w]
        return DA, DB, gA.d2(), gB.d2(), wR.d2(), [z.d2() for z in lf]
var, name = sys.argv[1:3]; S = (0., 1280.); T0 = time.time()
for g in [float(v) for v in sys.argv[3].split(',')]:
    for lev in sys.argv[4].split(','):
        for v in var:
            New.VAR = v; A, B = bodies(name, g, 0., int(lev)); A.inside, B.inside = inside(A.P), inside(B.P); p = New(A, B, int(lev), slope=v == 'A'); O = ownmat(p)
            for a in S: o = weaksolve(p, a, EPS, O, cond=True); print(json.dumps(dict(who='ours', var=v, name=name, gap=g, lev=int(lev), theta=TH, ng=NG, eps=EPS, a=a, R=np.round(o['R'], 6).tolist(), n=o['n'], cond=float('%.1e' % o['cond']), pieces=p.pieces, area=round(p.area, 9), t=round(time.time()-T0))), flush=True)
