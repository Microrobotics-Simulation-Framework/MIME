"""bi3.py OUT P RAT FIRST POSE...: slow flow in a room of 8 round a tilted plate over the floor, single layer on the whole scene (no mirror), kernels of bi.py unchanged. FIRST: first strip next to an edge over the film's thickness there; RAT: ratio of strips."""
import sys, json, time, numpy as np, bi
from bi import Wall, lin
from pf import Pose, HALF
from poses import POSES


def strips(L, w, rat, big):
    """breaks from 0 to L with first width w"""
    o = [0.]
    while o[-1] + 1.5 * w < L: o.append(o[-1] + w); w = min(w * rat, big)
    return o + [L]


def span(w0, w1, rat, big=.7):
    """breaks on [-1, 1], graded to both ends"""
    a = [-1 + v for v in strips(1., w0, rat, big)]; b = [1 - v for v in strips(1., w1, rat, big)][::-1]; return a + b[1:]


def graded(t, k=4): return [(t[0], t[1] - t[0], k, 0., 1.)] + [lin(a, b) for a, b in zip(t[1:-2], t[2:-1])] + [(t[-1], t[-2] - t[-1], k, 0., 1.)]


def scene(po, rat, first):
    R, c = po.R, po.c; w = Wall(0, .25); hgt = lambda x, y: (c + R @ np.array([x, y, -.25]))[2]; cl = lambda t: float(np.clip(first * t, 1e-4, .5)); T = {(d, s): cl(min(hgt(*((s, q) if d == 0 else (q, s))) for q in (-1, 1))) for d in (0, 1) for s in (-1, 1)}; br = [span(T[d, -1], T[d, 1], rat) for d in (0, 1)]
    face = lambda n, i, j, o, A, B: [w.put(2, c + R @ o, np.column_stack([R[:, i], R[:, j], R[:, n]]), (), a, b, lambda X, v=R @ np.sign(np.where(np.arange(3) == n, o, 0)): v) for a in A for b in B]
    face(2, 0, 1, np.array([0, 0, -.25]), graded(br[0]), graded(br[1])); top = graded([-1, -.5, .5, 1]); face(2, 0, 1, np.array([0, 0, .25]), top, top)
    for d in (0, 1):
        for s in (-1, 1):
            o = np.zeros(3); o[d] = s; v = [-.25 + q for q in strips(.3, min(T[d, s], .15), rat, .3)] + [.25]; along = graded(br[1 - d]) if T[d, s] < .1 else top; A, B = along, graded(v)
            face(d, 1 - d, 2, o, A, B)
    W = Wall(-1, 1.); E = np.eye(3); q = np.array([[c + R @ np.array([x, y, -.25]) for y in (-1, 1)] for x in (-1, 1)]); g = []
    for d in (0, 1):
        lo, hi = (q[0, :, 0].mean(), q[1, :, 0].mean()) if d == 0 else (q[:, 0, 1].mean(), q[:, 1, 1].mean()); m, k = (lo + hi) / 2, (hi - lo) / 2
        g.append([lo - v for v in strips(lo, max(T[d, -1], .02), rat, 1.6)][::-1] + [m + k * v for v in br[d][1:-1]] + [hi + v for v in strips(8 - hi, max(T[d, 1], .02), rat, 1.6)])
    for a in zip(g[0], g[0][1:]):
        for b in zip(g[1], g[1][1:]): W.put(2, [0, 0, 0], E, (), lin(*a), lin(*b), lambda X: np.array([0, 0, 1.]))
    f = [0, 2, 4, 6, 8.]; z = [0, .9, 2.6, 5, 8.]
    for a in zip(f, f[1:]):
        for b in zip(f, f[1:]): W.put(2, [0, 0, 8.], E, (), lin(*a), lin(*b), lambda X: np.array([0, 0, -1.]))
        for b in zip(z, z[1:]):
            for d in (0, 1):
                for s in (0., 8.): o = np.zeros(3); o[d] = s; n = np.zeros(3); n[d] = 1 if s == 0 else -1; W.put(2, o, np.column_stack([E[1 - d], E[2], E[d]]), (), lin(*a), lin(*b), lambda X, n=n: n)
    return [w, W]


if __name__ == '__main__':
    fn, p, rat, first = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]); out = {}
    for k in sys.argv[5:]:
        P = POSES[k]; po = Pose(P['gap'], P['tilt'], P['at']); t = time.time(); s = scene(po, rat, first); print(k, P, [len(x.kd) for x in s], flush=True); B = bi.BI(s, [(po.c, 1.)], p); R = (B.R + B.R.T) / 2; out[k] = dict(R=R.tolist(), asym=B.asym, n=B.n, p=p, rat=rat, first=first, t=time.time() - t); json.dump(out, open(fn, 'w')); print(np.diag(R), flush=True); del B
