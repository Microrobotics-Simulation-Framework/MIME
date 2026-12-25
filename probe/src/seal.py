"""A thin tilted wall shuts the box in two; a disc moves in one room. Force passed to the other room must be nil and rows must hold."""
import sys, json, numpy as np
from geo import *; from one import *
out, Ns, fms = sys.argv[1:4]; res = []
for N in map(int, Ns.split(',')):
    for t in (1e-1, 1e-2, 1e-4, 0.):
        for a in (.03, .17, .4):
            c, s = np.cos(a), np.sin(a); d = np.array([c, s]); n = np.array([-s, c]); p0 = np.array([.503, .611]); w = max(t / N / 2, 1e-15)
            wall = np.array([p0 - .8 * d - w * n, p0 + .8 * d - w * n, p0 + .8 * d + w * n, p0 - .8 * d + w * n]); b = [(0, wall), (1, disc((.52, .3), .11))]
            for fm in fms.split(','):
                f = run(N, b, fm, nq=8); G = f.geo; T = G.T; X, Y, W = f.qp[:3]; k = G.region[G.bit] != G.region[G.bit[int(np.argmin(np.hypot(X.mean(1) - .52, Y.mean(1) - .12)))]]
                V = np.array([0., 1, 0]); far = set(f.dof[k].ravel().tolist()); near = set(f.dof[~k].ravel().tolist()); q = f.C @ f.p + (f.Dp.T @ (f.kp[:, None] * (f.Dp @ f.p)) if f.Dp is not None else 0); R = f.R[1, 1]
                rm = [r for r in set(G.region.tolist())]; vol = max(abs(sum(q[f.mean[b_], 1] for b_ in range(G.nbit) if G.region[b_] == r)) for r in rm)
                f.solve(V); u = field(f, V, X, Y); e = float(np.sqrt(((u ** 2).sum(-1) * W)[k].sum() / W[k].sum())); res.append(dict(N=N, t=t, a=a, form=fm, far=e, vol=vol, regions=len(rm), shared=len(far & near))); print(N, t, a, fm, 'rms speed in the far room %.1e of the body, tie flow summed over a room %.1e, rooms %d, shared unknowns %d' % (e, vol, len(rm), len(far & near)), flush=True)
    json.dump(res, open(out, 'w'))
