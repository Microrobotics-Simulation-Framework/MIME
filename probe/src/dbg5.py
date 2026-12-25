import sys, numpy as np
from bf import *
from mot import setup
from audit import events, state
seed, b, t0, t1 = int(sys.argv[1]), sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
me, body, c0, dr = setup(seed, b); Q = Quad(8)
ev = events(me, body, c0, dr, .6)
for e in ev:
    if t0 <= e[0] / 5 <= t1: print('event t %.6f' % (e[0] / 5), e[1:])
st = {}
for t in np.linspace(t0, t1, int(sys.argv[5])):
    P = Pose(me, [polybody(c0 + 5 * t * dr, *body)], 1.0, 'BS'); S = Sys(P, Q, {})
    sm = [(n, round(float(S.area[n]), 7), [(f, round(float(P.fd[f]['l']), 5), len(P.fd[f]['bits'])) for f, _ in me.cf[n] if P.fd[f]]) for n in np.where(P.wet)[0] if S.area[n] < 1e-2]
    tf = [(f, round(float(D['l']), 6)) for f, D in enumerate(P.fd) if D and D['l'] < 0.02]
    F = [Sys(Pose(me, [polybody(c0 + 5 * t * dr, *body)], 1.0, g), Q, {}).drag(dr)[0] for g in ('none', 'BS')]
    print('t %.6f' % t, 'steady F', [round(float(np.linalg.norm(x)), 4) for x in F], 'small pieces', sm, 'small faces', tf)
