"""What the closing-gap law does at corners, for three definitions of the gap between a face point and a wall made of straight pieces (2-D, s = p0 = 1).
D1: law of the nearest distance.  D2: sum over the wall's straight pieces of the law of the distance to each.  D3: a pair kernel, phi(r) = (1/pi) sum_k K0(k r), summed over the wall's length: on a flat wall it is the law itself (int K0(k sqrt(g^2+t^2)) dt = (pi/k) exp(-k g))"""
import numpy as np, json, sys
from scipy.special import k0e
import law as La
def phi(r, kmax=400):                                    # sum of K0; the tail beyond kmax by an integral
    k = np.arange(1, kmax + 1)[:, None]; r = np.atleast_1d(r); q = (k0e(k * r) * np.exp(-k * r)).sum(0); from scipy.integrate import quad
    tail = np.array([quad(lambda u: k0e(u) * np.exp(-u), (kmax + .5) * z, 60 + (kmax + .5) * z, limit=200)[0] / z if (kmax + .5) * z < 40 else 0. for z in r]); return (q + tail) / np.pi
_t, _w = np.polynomial.legendre.leggauss(24)
def seg(P, a, b):                                        # D3 of a segment a-b on a point, panels graded around the foot
    e = b - a; l = np.hypot(*e); e = e / l; u = (P - a) @ e; d = max(abs((P - a) @ [-e[1], e[0]]), 1e-12); q = np.r_[0, d * 2. ** np.arange(-2, 40)]; q = q[q < 60]; br = np.unique(np.clip(np.r_[u - q, u + q, 0, l], max(0, u - 60), min(l, u + 60)))
    if len(br) < 2: return 0.
    c, h = .5 * (br[1:] + br[:-1]), .5 * np.diff(br); t = (c[:, None] + h[:, None] * _t).ravel(); w = (h[:, None] * _w).ravel(); r = np.hypot(*(P - a - t[:, None] * e).T); return float(w @ phi(r))
def dist(P, a, b): e = b - a; t = np.clip((P - a) @ e / (e @ e), 0, 1); return np.hypot(*(P - a - t * e))
W = lambda z: float(La.stored(np.array([z]))[0])
D = dict(D1=lambda P, S: W(min(dist(P, *q) for q in S)), D2=lambda P, S: sum(W(dist(P, *q)) for q in S), D3=lambda P, S: sum(seg(P, *q) for q in S))
if __name__ == '__main__':
    A = lambda *z: np.array(z, float); out = {}
    out['D3 on a long flat wall against the law'] = {g: seg(A(0, g), A(-200, 0), A(200, 0)) / W(g) - 1 for g in (.05, .3, 1., 3., 8.)}
    walls = dict(flat_one=[(A(-200, 0), A(200, 0))], flat_two=[(A(-200, 0), A(0, 0)), (A(0, 0), A(200, 0))], concave=[(A(0, 200), A(0, 0)), (A(0, 0), A(200, 0))], convex=[(A(-200, 0), A(0, 0)), (A(0, 0), A(0, -200))])
    path = dict(flat_one=lambda t: A(t, 1.), flat_two=lambda t: A(t, 1.), concave=lambda t: A(1.5 + t, 1.5 - t), convex=lambda t: A(np.sin(np.pi / 4 + t), np.cos(np.pi / 4 + t)) if abs(t) < np.pi / 4 else (A(-abs(t) + np.pi / 4, 1.) if t < 0 else A(1., -t + np.pi / 4)))
    for name, S in walls.items():
        for d, f in D.items():
            r = []
            for h in (.02, .01, .005):
                t = np.arange(-60, 61) * h + (0 if name != 'convex' else -np.pi / 4); e = 1e-4; F = np.array([[(f(path[name](x) - e * v, S) - f(path[name](x) + e * v, S)) / (2 * e) for v in (A(1, 0), A(0, 1))] for x in t]); dF = np.diff(F, axis=0); r.append([float(np.hypot(*dF.T).max()), float(np.hypot(*np.diff(dF, axis=0).T).max())])
            out[f'{name} {d}'] = dict(force_mid=F[60].tolist(), largest_change=[q[0] for q in r], largest_second=[q[1] for q in r]); print(name, d, 'force at mid path', np.round(F[60], 5), 'largest change of force a step at .02 .01 .005:', ['%.2e' % q[0] for q in r], 'second difference', ['%.2e' % q[1] for q in r], flush=True)
    print(out['D3 on a long flat wall against the law'])
    # a body's corners on a flat wall, faces straight: total force of a square standing on its tip and on its side, against the closed forms
    p0, s, a = 1., 1e-3, 1.; R = lambda th: np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    for name, th in (('tip', np.pi / 4), ('side', 0.), ('nearly side', 1e-4), ('nearly side', 1e-2)):
        X = np.concatenate([np.stack([np.linspace(0, a, 4001)[:-1]] * 2, 1) * v + o for v, o in (([1, 0], [0, 0]), ([0, 1], [a, 0]), ([-1, 0], [a, a]), ([0, -1], [0, a]))]); Y = X @ R(th).T; Y[:, 1] += 1e-3 - Y[:, 1].min(); L = La.Law(X, np.stack([np.arange(len(X)), np.r_[1:len(X), 0]], 1), [(A(0, 0), A(0, 1))], p0, s); G, _ = L.deriv(Y); F = -G[len(X):].sum(); w = W(1.) * s
        ex = 2 * w / np.sin(np.pi / 4) if name == 'tip' else (a / np.expm1(1.) + 2 * w if th == 0 else (w - W((s + a * np.sin(th)) / s) * s) / np.sin(th) + w / np.cos(th) + W((s + a * np.sin(th)) / s) * s / np.cos(th)); print('square on its', name, th, 'force', F, 'closed form', ex, 'ratio-1 %.1e' % (F / ex - 1)); out[f'square {name} {th}'] = [float(F), float(ex)]
    json.dump(out, open(sys.argv[1], 'w'), default=float)
