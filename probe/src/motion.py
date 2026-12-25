"""force while the scene is pushed across a lattice line: python motion.py out.json "scene gap h deg axis at mode / ..."
mode: ridge value (rho hat), or c<threshold> = small directions of a cell's own functions dropped (the switch, control)."""
import sys, json, numpy as np, scipy.linalg as sl
import flat, solve
from scenes import make
E = [1e-6, 1e-5, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2]


def force(s, mode, nl=1):
    F = s.F
    if mode[0] != 'c':
        L, Ps = solve.ladder(s, nl, 1e-24, float(mode)); A = L[0].factor(); return A.force, L, Ps
    ix = np.arange(s.n); nd = (s.free - F.nl) // F.nf; g = s.free < F.nl; cx = np.where(g, solve.LIFT, nd // F.ny); cy = np.where(g, solve.LIFT, nd % F.ny); cut = float(mode[1:])
    # drop: own scaled columns, singular directions under the threshold removed
    G = {}
    for l in s.loc:
        for p, a in zip(l[2], l[3].T): G.setdefault((cx[p], cy[p]) if not g[p] else (solve.LIFT, p), {}).setdefault(id(l), {})[p] = a
    V = {}; new = 0; mp = {}
    for c, d in G.items():
        p = np.unique(np.concatenate([list(e) for e in d.values()])); X = np.vstack([np.stack([e.get(q, np.zeros(len(next(iter(e.values()))))) for q in p], 1) for e in d.values()])
        _, sv, w = np.linalg.svd(X, full_matrices=False); k = sv > cut * sv[0]; mp[c] = (p, w[k].T / sv[k], np.arange(new, new + k.sum())); new += k.sum()
    nx = np.zeros(new, int); ny = np.zeros(new, int); loc = []
    for c, (p, W, q) in mp.items(): nx[q] = c[0]; ny[q] = c[1] if c[0] != solve.LIFT else c[1]
    for l in s.loc:
        pos = []; R = []
        for c in {(cx[p], cy[p]) if not g[p] else (solve.LIFT, p) for p in l[2]}:
            p, W, q = mp[c]; X = np.zeros((len(l[3]), len(p))); f = np.isin(p, l[2]); X[:, f] = l[3][:, np.searchsorted(l[2], p[f])] if (np.diff(l[2]) > 0).all() else l[3][:, [int(np.flatnonzero(l[2] == z)[0]) for z in p[f]]]; pos.append(q); R.append(X @ W)
        pos = np.concatenate(pos); R = np.hstack(R); o = np.argsort(pos); loc.append((l[0], l[1], pos[o], R[:, o], l[4]))
    A = solve.Lev(loc, nx, ny, s.nt, 1e-24).factor(); s.kept = new; return A.force, None, None


if __name__ == '__main__':
    fo = open(sys.argv[1], 'a')
    for c in ' '.join(sys.argv[2:]).split('/'):
        name, g, h, deg, ax, at, modes = c.split()[:7]; sc, _ = make(name, float(g)); ax = int(ax); out = {}
        for e in [-x for x in E[::-1]] + E:
            sh = [0., 0.]; sh[ax] = float(at) + e; s = flat.Flat(sc.placed(0., tuple(sh)), float(h), tuple(-1 if q == 'x' else int(q) for q in deg))
            for m in modes.split(','):
                f, _, _ = force(s, m); out.setdefault(m, []).append((e, f.tolist(), int(getattr(s, 'kept', s.n)) if m[0] == 'c' else s.n))
        for m, v in out.items():
            f = np.array([np.diag(q[1]) for q in v]); x = np.array([q[0] for q in v]); k = len(E); lim = []
            for S in (slice(k - 5, k), slice(k, k + 5)): p = np.polyfit(x[S], f[S], 2); lim.append(p[-1])
            r = dict(case=c, mode=m, jump=(np.abs(lim[1] - lim[0]) / lim[0]).tolist(), near=(np.abs(f[k] - f[k - 1]) / f[k]).tolist(), swing=((f.max(0) - f.min(0)) / f[k]).tolist(), n=[q[2] for q in v], f=f.tolist(), x=x.tolist()); fo.write(json.dumps(r) + '\n'); fo.flush(); print(c, m, 'jump', ['%.1e' % q for q in r['jump']], 'near', ['%.1e' % q for q in r['near']], 'swing', ['%.1e' % q for q in r['swing']], r['n'], flush=True)
