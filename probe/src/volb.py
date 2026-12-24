"""form.py's adaptive cut quadrature, started from a given list of boxes (leaf cells) instead of the lattice."""
from form import *
from form import points
def volume_boxes(g, l, bx, cell, nc, tol=1e-5, ng=6, factor=False, maxlev=14, log=None):
    """quadrature of the fluid, cell by cell. A box is halved until its indicators change by less than tol of its cell's. -> X, W, cell (ix, iy), Fields"""
    h = g.h
    def ev(bx, cl):
        X, W, i, bad = points(g, bx, cl, ng); F = Fields(g, X, l, factor); q = np.c_[(F.dw ** 2).sum(1) + (F.w / h) ** 2, F.n ** 2, (F.dsh ** 2).sum(2)]
        S = np.stack([np.bincount(i, W * q[:, k], len(bx)) for k in range(q.shape[1])], -1); return X, W, i, bad, F, S
    keep = []; X, W, i, bad, F, S = ev(bx, cell); fl = np.bincount(i, W, len(bx)) > 0; fl |= bad; bx, cell, S, bad = bx[fl], cell[fl], S[fl], bad[fl]; tot = np.zeros((nc, S.shape[1])); done = np.zeros_like(tot)
    for lev in range(maxlev):
        xm, ym = .5 * (bx[:, 0] + bx[:, 1]), .5 * (bx[:, 2] + bx[:, 3]); ch = np.concatenate([np.stack(c, -1) for c in ((bx[:, 0], xm, bx[:, 2], ym), (xm, bx[:, 1], bx[:, 2], ym), (bx[:, 0], xm, ym, bx[:, 3]), (xm, bx[:, 1], ym, bx[:, 3]))]); n = len(bx); par = np.tile(np.arange(n), 4); cc = cell[par]
        X, W, i, cb, F, T = ev(ch, cc); Tp = np.stack([np.bincount(par, T[:, k], n) for k in range(T.shape[1])], -1); act = np.stack([np.bincount(cell, Tp[:, k], nc) for k in range(T.shape[1])], -1); tot = done + act
        pb = bad | (np.bincount(par, cb, n) > 0); ok = ~pb & (abs(Tp - S) <= tol * tot[cell] + 1e-300).all(1); a = ok[par]; k = a[i]
        keep.append((X[k], W[k], cc[i[k]], F.take(k)))
        for q in range(T.shape[1]): done[:, q] += np.bincount(cell[ok], Tp[ok, q], nc)
        r = ~a & ((np.bincount(i, W, len(ch)) > 0) | cb); bx, cell, S, bad = ch[r], cc[r], T[r], cb[r]
        if log: log(f"  level {lev}: {n} boxes, {len(X)} points, {r.sum()} left")
        if not r.any(): break
    else:
        X, W, i, cb, F, T = ev(bx, cell); keep.append((X, W, cell[i], F))
    X, W, c = [np.concatenate([k[q] for k in keep]) for q in range(3)]; F = Fields.cat([k[3] for k in keep]); o = np.argsort(c, kind='stable'); return X[o], W[o], c[o], F.take(o)

