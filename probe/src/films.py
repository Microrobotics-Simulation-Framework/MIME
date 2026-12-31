"""films.py: how many points does a film between two outlines need, when a piece is halved until it is no wider than theta x (DA + DB)?
psi = wA lA + wB lB (+ slope terms), wA = 1 - h(t), wB = h(t): no fades, so only the film's own weights are tested. Sums over the film's region between the outlines, every piece of straight sides or the arc itself."""
import sys, numpy as np
from taylor import T, H3
from shapes import Disc, Star
class Poly(Star):
    def __init__(s, P, c): s.P = np.array(P, float); s.c = np.array(c, float); s.true = False
def fields(A, B, X, slope=True):
    x, y = T.xy(X); DA, DB = A.dist(x, y), B.dist(x, y); g = DA + DB; t = DA * g.inv(); h = H3(t); k = (t * (1 - t)) * (t * (1 - t)) * g * (-2.); lf = []
    for b, D, w in ((A, DA, 1 - h), (B, DB, h)):
        X1, Y1 = x - b.c[0], y - b.c[1]; l = [Y1, -X1, (X1 * X1 + Y1 * Y1) * (-.5)]; q = [D.dy(), -D.dx(), -(X1 * D.dx() + Y1 * D.dy())]
        lf += [(w * a + k * z if slope else w * a) for a, z in zip(l, q)] + [w, w * D * D]
    return np.stack([q.d2() for q in lf], 2), g.c[0]
def shapes(kind, gap):
    """A below, B above, x range, lower and upper outline as functions of x, breaks"""
    lo = hi = None; dA = Disc([0, 0], 1., 0, 8); lo = lambda x: np.sqrt(1 - x * x)
    if kind == 'discs': return dA, Disc([0, 2 + gap], 1., 0, 8), .5, lo, lambda x: 2 + gap - np.sqrt(1 - x * x)
    if kind == 'wall': return dA, Poly([[50, 1 + gap], [50, 60], [-50, 60], [-50, 1 + gap]], [0, 30.]), .5, lo, lambda x: 1 + gap + 0 * x
    tip = lambda a, z, s: Poly((np.array([[0, 0], [np.sin(a), np.cos(a)], [-np.sin(a), np.cos(a)]]) * [1, s] + [0, z])[::int(s)], [0, z + .6 * s]); a = np.deg2rad(dict(needle=8.5, square=45, needles=8.5, squares=45)[kind]); c = 1 / np.tan(a)
    if kind in ('needle', 'square'): return dA, tip(a, 1 + gap, 1), .1, lo, lambda x: 1 + gap + abs(x) * c
    return tip(a, 0., -1), tip(a, gap, 1), .1, lambda x: -abs(x) * c, lambda x: gap + abs(x) * c
def run(kind, gap, theta, ng, slope=True, corner=0):
    A, B, xm, lo, hi = shapes(kind, gap); nx = 10; P = [(x0, x0 + xm / 5, 0., 1.) for x0 in np.linspace(-xm, xm, nx + 1)[:-1]]; P = np.array(P); done = []; m = 0
    ctr = [np.array(q) for q in ([[0., 1 + gap]] if kind in ('needle', 'square') else [[0., 0.], [0., gap]] if kind[-3:] in ('les', 'res') else [])]
    pt = lambda x, l: np.stack([x, lo(x) + l * (hi(x) - lo(x))], -1)
    while len(P):
        x = np.stack([P[:, 0], P[:, 1], (P[:, 0] + P[:, 1]) / 2], 1); l = np.stack([P[:, 2], P[:, 3], (P[:, 2] + P[:, 3]) / 2], 1); X = pt(np.repeat(x, 3, 1), np.tile(l, 3)); xs, ys = T.xy(X.reshape(-1, 2)); g = sum(np.nan_to_num(q.dist(xs, ys).c[0]) for q in (A, B)).reshape(-1, 9).min(1)
        wx = P[:, 1] - P[:, 0]; Y = X.reshape(-1, 3, 3, 2); wx = np.hypot(*(Y[:, 1] - Y[:, 0]).transpose(2, 0, 1)).max(1); wy = np.hypot(*(Y[:, :, 1] - Y[:, :, 0]).transpose(2, 0, 1)).max(1); lim = theta * g
        for q in ctr[:2 * bool(corner)]: d = np.hypot(*(X - q).transpose(2, 0, 1)).min(1); lim = np.minimum(lim, np.maximum(corner * gap, theta * 2 * d))
        bad = np.maximum(wx, wy) > lim; done.append(P[~bad]); P = P[bad]; sx = (wx >= wy)[bad]; n = P.copy(); mx, ml = (P[:, 0] + P[:, 1]) / 2, (P[:, 2] + P[:, 3]) / 2; n[sx, 0] = mx[sx]; P[sx, 1] = mx[sx]; n[~sx, 2] = ml[~sx]; P[~sx, 3] = ml[~sx]; P = np.concatenate([P, n]); m += 1
    P = np.concatenate(done); z, w = np.polynomial.legendre.leggauss(ng); z = (z + 1) / 2; w = w / 2; K = 0
    for c in range(0, len(P), 4000):
        p = P[c:c + 4000]; x = (p[:, :1] + (p[:, 1] - p[:, 0])[:, None] * z)[:, :, None] * np.ones(ng); l = (p[:, 2:3] + (p[:, 3] - p[:, 2])[:, None] * z)[:, None, :] * np.ones((ng, 1)); X = pt(x, l).reshape(-1, 2); W = ((p[:, 1] - p[:, 0]) * (p[:, 3] - p[:, 2]))[:, None, None] * w[:, None] * w * (hi(x) - lo(x)); F, _ = fields(A, B, X, slope); W = W.ravel()[:, None]
        a, b = F[3] - F[5], 2 * F[4]; K = K + (a * W).T @ a + (b * W).T @ b
    return K, len(P)
def least(K):                                        # B moves (slide, approach, turn) with A held, everything else free
    e = [5, 6, 7]; f = [3, 4, 9]; return K[np.ix_(e, e)] - K[np.ix_(e, f)] @ np.linalg.solve(K[np.ix_(f, f)], K[np.ix_(f, e)])
if __name__ == '__main__':
    for kind in sys.argv[1].split(','):
        for gap in map(float, sys.argv[2].split(',')):
            sharp = kind not in ('discs', 'wall'); R, n = run(kind, gap, .25, 10, corner=1e-5 * sharp); r2, _ = run(kind, gap, .35, 9, corner=1e-4 * sharp); d = np.sqrt(np.diag(R)); ap = lambda K: (abs(K - R) / np.outer(d, d)).max(); L = np.diag(least(R)); al = lambda K: 100 * (np.diag(least(K)) / L - 1); print('%s gap %g: reference, two of them apart by %.1e of an entry, %s %% of the least energies; pieces %d' % (kind, gap, ap(r2), np.array2string(al(r2), precision=1), n), flush=True)
            for th, ng in ((2, 6), (1, 6), (.5, 6), (.25, 6), (.5, 1), (.5, 3)): K, n = run(kind, gap, th, ng); print('   theta %-5g points %2d: worst entry %.1e, least energies of slide, approach, turn off by %s %%, pieces %d' % (th, ng, ap(K), np.array2string(al(K), precision=2), n), flush=True)
            Kn, _ = run(kind, gap, .25, 8, slope=False, corner=1e-4 * sharp); print('   without the slope term the least energies read %s %% higher' % np.array2string(al(Kn), precision=1), flush=True)
