"""truth.py OUT P RAT FIRST CASE...: slow flow in the room of 8 round one box of any turn over the floor; single layer (bi.py unchanged) on patches laid here: every face cut in strips that grow from each edge by RAT, the first FIRST times the least height of that edge (floor side) or .12; the floor cut under the plate's outline by its height above it."""
import sys, json, time, itertools, numpy as np, bi
from bi import Wall, lin
from cases_x import CASES
from tod import turn


def strips(L, w, rat, big):
    """0 to L, first width w growing by rat up to big"""
    o = [0.]
    while o[-1] + w * 1.3 < L: o.append(o[-1] + w); w = min(w * rat, big)
    return np.array(o + [L])


def both(L, wa, wb, rat, big):
    """breaks of [-L, L], graded to both ends"""
    a, b = strips(L, min(wa, L * .6), rat, big), strips(L, min(wb, L * .6), rat, big); return np.concatenate([a - L, (L - b)[::-1][1:]])


def maps(t, k=4): return [(t[0], t[1] - t[0], k, 0., 1.)] + [lin(a, b) for a, b in zip(t[1:-2], t[2:-1])] + [(t[-1], t[-2] - t[-1], k, 0., 1.)]


def scene(c, rat, first):
    R, H = turn(*c['tilt']), np.array(c['half'], float); K = np.array(list(itertools.product((-1, 1), repeat=3))) * H @ R.T; z = c['gap'] - K[:, 2].min(); C = np.array([c['at'][0], c['at'][1], z]); w = Wall(0, float(H.min())); E = np.eye(3); z_ = lambda v: (C + R @ (np.array(v, float) * H))[2]; cl = lambda t: float(np.clip(first * t, 2e-3, .4))
    W = {}                                                       # first width at the edge between faces (d, s) and (e, t): its least height over the floor
    for d in range(3):
        for s_ in (-1, 1):
            for e in range(3):
                if e == d: continue
                for t in (-1, 1): f = 3 - d - e; v = np.zeros(3); v[d], v[e] = s_, t; v[f] = 1; a = z_(v); v[f] = -1; W[d, s_, e, t] = cl(min(a, z_(v))) if 2 in (d, e) else max(cl(min(a, z_(v))), .12)   # upright edges: no film along them
    for d in range(3):
        i, j = (d + 1) % 3, (d + 2) % 3
        for s_ in (-1, 1):
            A = maps(both(H[i], W[d, s_, i, -1], W[d, s_, i, 1], rat, .5)); B = maps(both(H[j], W[d, s_, j, -1], W[d, s_, j, 1], rat, .5)); n = s_ * R[:, d]
            for a in A:
                for b in B: w.put(2, C + n * H[d], np.column_stack([R[:, i], R[:, j], R[:, d]]), (), a, b, lambda X, n=n: n)
    Q = Wall(-1, 1.); g = []
    for d in (0, 1):
        q = [[(C + R @ (H * np.array([(sd if d == 0 else o), (sd if d == 1 else o), -1.]))) for o in (-1, 1)] for sd in (-1, 1)]; lo, hi = np.mean([p[d] for p in q[0]]), np.mean([p[d] for p in q[1]]); wa, wb = [max(cl(min(p[2] for p in e)), .01) for e in q]; m, L = (lo + hi) / 2, (hi - lo) / 2; g.append(np.concatenate([(lo - strips(lo, 2 * wa, rat, 1.6))[::-1], m + both(L, wa, wb, rat, .5)[1:-1], hi + strips(8 - hi, 2 * wb, rat, 1.6)]))
    ls = lambda t: [lin(a, b) for a, b in zip(t[:-1], t[1:])]
    for a in ls(g[0]):
        for b in ls(g[1]): Q.put(2, [0, 0, 0], E, (), a, b, lambda X: E[2])
    f = np.linspace(0, 8, 5); u = np.array([0, .8, 2.2, 4.6, 8.])
    for a in ls(f):
        for b in ls(f): Q.put(2, [0, 0, 8.], E, (), a, b, lambda X: -E[2])
        for b in ls(u):
            for d in (0, 1):
                for x in (0., 8.): o = np.zeros(3); o[d] = x; n = E[d] * (1 if x == 0 else -1); Q.put(2, o, np.column_stack([E[1 - d], E[2], E[d]]), (), a, b, lambda X, n=n: n)
    return [w, Q], C


if __name__ == '__main__':
    fn, p, rat, first = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]); out = {}
    for k in sys.argv[5:]:
        t = time.time(); s, C = scene(CASES[k], rat, first); print(k, [len(w.kd) for w in s], 'unknowns', 3 * p * p * sum(len(w.kd) for w in s), flush=True); B = bi.BI(s, [(C, 1.)], p); R = (B.R + B.R.T) / 2; out[k] = dict(R=R.tolist(), asym=float(B.asym), n=int(B.n), p=p, rat=rat, first=first, t=time.time() - t); print(k, np.diag(R).round(4).tolist(), 'asym %.1e' % B.asym, round(time.time() - t), flush=True); json.dump(out, open(fn, 'w'))
