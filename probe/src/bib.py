"""bib.py OUT P RAT FIRST SCENE GAP [GAP2]: slow flow in a room of 8 round level boxes over the floor (cube: side 1; two: two plates 2 x 2 x .5 one over the other), single layer, strips graded to every edge; kernels of bi.py unchanged. Known-value check: SCENE plate."""
import sys, json, time, numpy as np, bi
from bi import Wall, lin
from bi3 import strips, graded


def span(L, w, rat, big):
    a = [-L + v for v in strips(L, w, rat, big)]; return a + [-v for v in a[::-1]][1:]


def scene(boxes, rat, first):
    """boxes: (centre, half) from below"""
    E = np.eye(3); out = []; n = len(boxes); g = [boxes[0][0][2] - boxes[0][1][2]] + [boxes[k + 1][0][2] - boxes[k + 1][1][2] - boxes[k][0][2] - boxes[k][1][2] for k in range(n - 1)] + [1.]; cl = lambda t, H: float(min(first * t, H / 2))
    for k, (c, H) in enumerate(boxes):
        w = Wall(k, float(H[2])); f = lambda n_, i, j, o, A, B, v: [w.put(2, c + o, np.column_stack([E[i], E[j], E[n_]]), (), a, b, lambda X, v=v: v) for a in A for b in B]; br = {}
        for sd, gp in ((-1, g[k]), (1, g[k + 1])): b = graded(span(H[0], cl(min(gp, .3), H[0]), rat, .5 * H[0])); br[sd] = b; f(2, 0, 1, np.array([0, 0, sd * H[2]]), b, b, np.array([0, 0, float(sd)]))
        lo = [0.] + strips(H[2], cl(min(g[k], .3), H[2]), rat, .3)[1:]; up = strips(H[2], cl(min(g[k + 1], .3), H[2]), rat, .3); v = graded([-H[2] + q for q in lo] + [H[2] - q for q in up[::-1]][1:])
        for d in (0, 1):
            for s_ in (-1., 1.):
                o = np.zeros(3); o[d] = s_ * H[d]
                for sd, half in ((-1, v[:len(lo) - 1]), (1, v[len(lo) - 1:])): f(d, 1 - d, 2, o, br[sd], half, np.sign(o))
        out.append(w)
    W = Wall(-1, 1.); c, H = boxes[0]; t = span(H[0], cl(g[0], H[0]), rat, .5 * H[0]); far = strips(4 - H[0], max(cl(g[0], H[0]), .02), rat, 1.6); q = [4 - H[0] - v for v in far][::-1] + [4 + v for v in t[1:-1]] + [4 + H[0] + v for v in far]; f = [0, 2, 4, 6, 8.]; z = [0, .9, 2.6, 5, 8.]
    for a in zip(q, q[1:]):
        for b in zip(q, q[1:]): W.put(2, [0, 0, 0], E, (), lin(*a), lin(*b), lambda X: np.array([0, 0, 1.]))
    for a in zip(f, f[1:]):
        for b in zip(f, f[1:]): W.put(2, [0, 0, 8.], E, (), lin(*a), lin(*b), lambda X: np.array([0, 0, -1.]))
        for b in zip(z, z[1:]):
            for d in (0, 1):
                for s_ in (0., 8.): o = np.zeros(3); o[d] = s_; n_ = np.zeros(3); n_[d] = 1 if s_ == 0 else -1; W.put(2, o, np.column_stack([E[1 - d], E[2], E[d]]), (), lin(*a), lin(*b), lambda X, n_=n_: n_)
    return out + [W]


if __name__ == '__main__':
    fn, p, rat, first, name, gap = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), sys.argv[5], float(sys.argv[6]); g2 = float(sys.argv[7]) if len(sys.argv) > 7 else 0; pl = np.array([1, 1, .25]); h = np.full(3, .5)
    bx = dict(plate=[(np.array([4, 4, gap + .25]), pl)], cube=[(np.array([4, 4, gap + .5]), h)], two=[(np.array([4, 4, gap + .25]), pl), (np.array([4, 4, gap + .75 + g2]), pl)])[name]; t = time.time(); s = scene(bx, rat, first); print([len(w.kd) for w in s], 'unknowns', 3 * p * p * sum(len(w.kd) for w in s), flush=True); B = bi.BI(s, [(c, 1.) for c, _ in bx], p); R = (B.R + B.R.T) / 2
    json.dump(dict(R=R.tolist(), asym=B.asym, n=B.n, p=p, rat=rat, first=first, scene=name, gap=gap, gap2=g2, t=time.time() - t), open(fn, 'w')); print(np.diag(R).tolist(), flush=True)
