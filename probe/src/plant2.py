"""plant2.py OUT SEED FAM I G: one finished check, then errors planted in its stored numbers one at a time. Seen by: the check itself (its verdict or a word), and by two questions it does not ask:
whole: all bodies moved as one ask nothing of any room (no body leaves the vessel); names: the middle of a piece on one axis lies in the same room by another axis"""
import json, os, sys, time, warnings
import numpy as np
import build, rooms
from one import make
warnings.simplefilter('ignore')
out, seed, fam, i, g = sys.argv[1:]
os.makedirs(out, exist_ok=True)
c = build.draw(int(seed), int(i), fam, float(g))
R = rooms.Rooms(*make(c))
G = R.g
M = np.zeros((6 * G.nb, 6))
for j, b in enumerate(G.bodies):
    d = b.centre - G.bodies[0].centre
    M[6 * j:6 * j + 6] = np.block([[np.eye(3), np.array([np.cross(e, d) for e in np.eye(3)]).T], [np.zeros((3, 3)), np.eye(3)]])
whole = lambda: bool(R.judge(M)[2].any())
v0 = R.judge()[2]
o = dict(scene=c['name'], g=float(g), nr=R.nr, whole_clean=whole(), numbers={}, names={})
big = [t for t in np.ndindex(*R.net.shape) if abs(R.net[t]) > 1e-3 * R.size.max()]
for e in (1e-8, 1e-6, 1e-4, 1e-2, 1.):
    n = seen = said = wrong = 0
    for t in big:
        x = R.net[t]
        R.net[t] = x * (1 - e)
        n += 1
        seen += whole()
        v = R.judge()[2]
        wrong += bool((v != v0).any())
        wv = bool((v.any(0) != v0.any(0)).any())
        said += 0                                                   # judge() and refuse() hold no test of the numbers: nothing can be said
        R.net[t] = x
    o['numbers']['%.0e' % e] = dict(planted=n, verdict_of_a_room_changed=wrong, whole_sees=seen)
print(o, flush=True)
t0 = time.process_time()
r = np.random.default_rng(5)
A, B, to = R.ax[1], R.ax[0], R.maps[1]
P = []
for l, h, q, at in A.strips:
    for z, t in zip(q.cells, at):
        L = G.segs(A.k, np.array([.5 * (z[0] + z[1])]), np.array([q.b]))[0]
        if len(L) == len(z[2]):
            for m, x in enumerate(L):
                if A.room[t + m] < A.nr:
                    p = np.zeros(3)
                    p[(A.k + 1) % 3], p[(A.k + 2) % 3], p[A.k] = .5 * (z[0] + z[1]), q.b, .5 * (x[0] + x[1])
                    P.append((int(to[A.room[t + m]]), p, min(h - l, z[1] - z[0], x[1] - x[0])))
pick = r.permutation(len(P))[:150]
w = [(P[i][0], B.where(P[i][1])) for i in pick]
o['names'] = dict(pieces=len(P), asked=len(w), same=sum(a == b for a, b in w), no_answer=sum(b < 0 for a, b in w), other=sum(b >= 0 and a != b for a, b in w), wrong_name_would_be_seen=sum(b >= 0 for a, b in w), seconds=time.process_time() - t0)
print(o['names'], flush=True)
json.dump(o, open('%s/plant2_%s.json' % (out, c['name']), 'w'))
