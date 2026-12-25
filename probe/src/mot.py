"""A body moving at constant speed, backward Euler; largest jump of the force between two steps, for smaller and smaller steps."""
import sys, json, numpy as np
from geo import *; from one import *; from ev import comb


def body(kind, sd, N):
    r = np.random.default_rng(900 + sd); U = r.uniform; h = 1 / N; a = U(.3, .7); V = np.array([np.sin(a), np.cos(a), 0.]); c = np.array([U(.4, .5), U(.4, .5)])
    if kind == 'box': p = [box((0, 0), U(.24, .32), U(.13, .2), U(.2, 1.3))]
    if kind == 'disc': p = [disc((0, 0), U(.12, .16), 64)]
    if kind == 'plate': p = [box((0, 0), U(.28, .36), .02, U(.2, 1.3))]
    if kind == 'flat': p = [box((0, 0), U(.24, .32), U(.13, .2), 0)]
    if kind == 'comb': p = comb(r, .125, [1.6, 1.5], U(.1, .15), U(.15, .22), U(-.1, .1))[0]; c = c - [.03, -.05]
    return p, c, V


if __name__ == '__main__':
    out, N, kind, seeds, ns, fms, Re, span = sys.argv[1:9]; N = int(N); Re = float(Re); span = float(span); h = 1 / N; res = []
    for sd in range(*map(int, seeds.split(':'))):
        p, c0, V = body(kind, sd, N)
        for n in map(int, ns.split(',')):
            for fm in fms.split(','):
                M = Re * n / h ** 2; at = lambda s: [(1, q + c0 + V[:2] * s * h) for q in p]
                k0 = dict(FORMS[fm]); k0['sv'] = 1. if k0.get('sv') else 0.; f = Form(Geo(N, at(0)), M=0., cen=c0, nq=8, **k0); f.solve(V); F = []
                for k in range(1, int(span * n) + 1):
                    s = k / n; g = Form(Geo(N, at(s)), M=M, cen=c0 + V[:2] * s * h, nq=8, **k0); X, Y = g.qp[:2]; u = field(f, V, X, Y); g.solve(V, load(g, u, M)); F.append(g.F.copy()); f = g
                F = np.array(F)[:, :2]; F = F[int(.25 * n):]; mean = np.abs(F).mean(0).max(); d = np.abs(np.diff(F, axis=0)).max(1) / mean
                res.append(dict(kind=kind, seed=sd, N=N, n=n, form=fm, Re=Re, jump=float(d.max()), at=[float(.25 + (int(np.argmax(d)) + 1) / n), int(np.argmax(d))], top=[float(z) for z in np.sort(d)[::-1][:6]], med=float(np.median(d)), mean=float(mean))); print(kind, sd, N, 'steps a cell', n, fm, 'jump %.1e median %.1e mean force %.3e' % (d.max(), np.median(d), mean), flush=True)
                json.dump(res, open(out, 'w'))
