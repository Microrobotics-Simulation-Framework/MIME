"""plrun.py OUT GAP LEVELS [LATTICE]: velocity-pressure solver on the moving plate over the floor of the room of 8: resistance of six motions."""
import os, sys
os.environ['BODY_R'] = '3.0'; os.environ['CUT'] = '1e-12'; os.environ['LEAN_TRIM'] = '1'
import json, time, resource
import numpy as np
import mine, boxrig, lean, space
from facemap import FaceMap
from geom import G8, W8, GUARD


class Moving(boxrig.BoxRig):
    def shares(s, X):
        ph, g = np.zeros(len(X)), np.zeros((len(X), 3))
        for d in range(3):
            for t, e in ((X[:, d] - s.lo[d], 1.), (s.hi[d] - X[:, d], -1.)): t = np.maximum(t, GUARD); ph += 1 / t; g[:, d] -= e / t ** 2
        a, b = s.boxes[0]; v = np.maximum(X - b, 0) - np.maximum(a - X, 0); t = np.maximum(np.linalg.norm(v, axis=1), GUARD); return ph, g, 1 / t, -v / t[:, None] ** 3

    def fields(s, X):
        p, g, q, k = s.shares(X); w = 1 / (1 + s.h * (p + q)); S = p + q; return w, -s.h * w[:, None] ** 2 * (g + k), q / S, (p[:, None] * k - q[:, None] * g) / S[:, None] ** 2

    def V(s, X):
        o = np.zeros((len(X), 3, 6)); r = X - s.mid
        for t in range(3): o[:, t, t] = 1; o[:, :, 3 + t] = np.cross(np.eye(3)[t], r)
        return o

    def gradV(s):
        g = np.zeros((3, 3, 6))
        for d in range(3):
            for t in range(3): g[d, :, 3 + t] = np.cross(np.eye(3)[t], np.eye(3)[d])
        return g

    def face_quad(s, x0, L, d):
        A = boxrig.BoxRig.face_quad(s, x0, L, d)[0]; u, v = (d + 1) % 3, (d + 2) % 3; a, b = s.boxes[0]; P, W = np.zeros((0, 3)), np.zeros(0)
        if a[d] < x0[d] < b[d]:
            lo, hi = np.maximum(a, x0), np.minimum(b, x0 + L)
            if hi[u] > lo[u] and hi[v] > lo[v]: P = np.zeros((64, 3)); P[:, d] = x0[d]; P[:, u] = np.repeat(lo[u] + (hi[u] - lo[u]) * G8, 8); P[:, v] = np.tile(lo[v] + (hi[v] - lo[v]) * G8, 8); W = np.outer((hi[u] - lo[u]) * W8, (hi[v] - lo[v]) * W8).ravel()
        return A, (P, W)


if __name__ == '__main__':
    fn, g, L = sys.argv[1], sys.argv[2], sys.argv[3]; t0 = time.time(); q = mine.wallplate('th:W:%s:%s' % (g, L))
    lo, hi, box = q.lo, q.hi, q.boxes
    if len(sys.argv) > 4: z = np.random.default_rng(int(sys.argv[4])).random(3) - np.array([.5, .5, .5]); assert L == '0'; lo, hi, box = lo + z, hi + z, [(a + z, b + z) for a, b in box]
    r = Moving(box, int(L), list(zip([tuple(int(v) // 2 for v in o) for o in q.o[1:]], [n // 2 for n in q.n[1:]])), lo=lo, hi=hi); r.mid = sum(r.boxes[0]) / 2;
    Y = lean.LDisc(r); Y.assemble(); P = lean.face_map(Y, FaceMap); d = P.fo.route(Y.net)[0], Y.gm; S = lean.LSlots(Y); U, H, hit = lean.loop(S, Y, P, Y.load, d, 60, D0=Y.D0)
    o = dict(gap=float(g), L=int(L), leaves=Y.nl, R=np.asarray(H[-1]['E']).tolist(), steps=hit, ran=len(H) - 1, left={k: H[-1][k] for k in ('whole', 'rows', 'energy')}, NQ=os.environ.get('NQ', '4'), peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, t=time.time() - t0); json.dump(o, open(fn, 'w')); print(json.dumps(o)); print(np.round(np.diag(H[-1]['E']), 4))
