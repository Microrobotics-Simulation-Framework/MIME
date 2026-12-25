"""press.py CASE h hw lw OUT: the pressure's error piece by piece (against the exact flow), split by share of the cell and by row (mean, moments);
control: the same system with the rows left out in the pieces under a hundredth of a cell (diagnostic only; they then have no pressure), and the best pressure the rows can write (projection of the exact one)."""
import sys, json, numpy as np
from run2 import system
from cases import CASES
from levels import leaf_level
from loop import Sys, Direct
from exact import Exact
from post import local


def pieces(dc, rig, p, ex, Fr, Q):
    """per piece: weights, means and moment coefficients of exact and discrete pressure in an orthonormal basis of (1, x, y, z), and the rest."""
    out = []
    P4 = dc.pj(p) @ Q
    B, X, k = [], [], 0
    for i, lf in enumerate(dc.leaves):
        X.append(lf.q[0]); k += len(lf.q[1]); B.append(i)
        if k > 1500 or i == len(dc.leaves) - 1:
            pe = ex.field((np.concatenate(X) - rig.C0) @ Fr)[1]; a = 0
            for j in B:
                l = dc.leaves[j]; P, W = l.q; e = pe[a:a + len(W)]; a += len(W); s = np.sqrt(W)[:, None]
                q4 = np.concatenate([np.ones((len(P), 1)), (P - l.x0) / l.h - l.md], 1)
                qq, rr = np.linalg.qr(s * q4)
                ce = qq.T @ (s * e); cd = -rr @ (dc.M4[j].T @ P4[4 * j:4 * j + 4])
                sg = np.sign(rr[0, 0]); ce[0] *= sg; cd[0] *= sg
                out.append((l.vol, l.vol / l.h**3, l.k, ce, cd, ((s * e)**2).sum(0) - (ce**2).sum(0)))
            B, X, k = [], [], 0
    return out


def summary(o, only=slice(None)):
    np.seterr(divide='ignore', invalid='ignore')
    v = np.array([x[0] for x in o]); sh = np.array([x[1] for x in o]); ce = np.array([x[3] for x in o]); cd = np.array([x[4] for x in o]); rest = np.array([x[5] for x in o])
    r = np.sqrt(v)
    ce[:, 0] -= r[:, None] * (r @ ce[:, 0] / v.sum())
    big = sh > .1
    cd[:, 0] -= r[:, None] * ((r[big] @ (cd[big, 0] - ce[big, 0])) / v[big].sum())
    n2 = (ce**2).sum((0, 1)) + rest.sum(0); d2 = (cd - ce)**2
    bins = [0, 1e-6, 1e-4, 1e-3, 1e-2, .1, .5, 1.01]; res = {}
    f = lambda x: np.sqrt(x / n2)[:5].tolist()
    res['all'] = f(d2.sum((0, 1))); res['best'] = f(rest.sum(0)); res['mean_rows'] = f(d2[:, 0].sum(0)); res['moment_rows'] = f(d2[:, 1:].sum((0, 1)))
    res['share_over_0.01'] = f(d2[sh >= .01].sum((0, 1)))
    res['by_share'] = {'%g' % a: dict(pieces=int(((sh >= a) & (sh < b)).sum()), volume=float(v[(sh >= a) & (sh < b)].sum()), err=f(d2[(sh >= a) & (sh < b)].sum((0, 1)))) for a, b in zip(bins, bins[1:])}
    t = d2.sum(1)[:, :5].max(1); w = np.argsort(-t)[:6]; res['worst'] = [dict(piece=int(i), share=float(sh[i]), level=int(o[i][2]), err=f(d2[i].sum(0)), mean=f(d2[i, 0])) for i in w]
    return res


if __name__ == '__main__':
    c = CASES[sys.argv[1]]; h, hws, lw = float(sys.argv[2]), [float(x) for x in sys.argv[3].split(',') if x], float(sys.argv[4])
    rig, dc = system(c, h, hws, lw, keep=True)
    ex = Exact(c['ecc']); ex = ex if ex.N <= 240 else Exact(c['ecc'], N=240)
    Fr, Q = local(c['d']); rec = dict(case=sys.argv[1], h=h, hw=hws, lw=lw, n=dc.n)
    for tag in ('form', 'no_small_rows'):
        if tag != 'form':
            G = np.array(dc.G)
            for i, l in enumerate(dc.leaves):
                if l.vol / l.h**3 < .01:
                    dc.B[i] = 0 * dc.B[i]; G[4 * i:4 * i + 4] = 0
            dc.G = G
        l = leaf_level(dc); S = Sys(l, dc.pj); X = Direct(S, lambda *a: None); U, p, inf = X.solve(dc.F, dc.G); X.free()
        DU = l.Dx(U); E = dc.D0 - dc.F.T @ U - U.T @ dc.F + DU.T @ DU
        rec[tag] = dict(summary(pieces(dc, rig, p, ex, Fr, Q)), residual=inf['residual'], drag_err=((np.diag(Q.T @ E @ Q) - np.diag(ex.R)) / np.diag(ex.R)).tolist())
        r = rec[tag]; print(tag, 'residual %.1e' % inf['residual'], 'drag', np.round(r['drag_err'], 6)); [print('  ', k, ['%.2g' % x for x in r[k]]) for k in ('all', 'share_over_0.01', 'best', 'mean_rows', 'moment_rows')]
        [print('   share from', k, v['pieces'], '%.2g' % v['volume'], ['%.2g' % x for x in v['err']]) for k, v in r['by_share'].items()]; [print('   ', w['piece'], '%.1e' % w['share'], w['level'], ['%.2g' % x for x in w['err']], ['%.2g' % x for x in w['mean']]) for w in r['worst']]
        json.dump(rec, open(sys.argv[5], 'w'), indent=0)
