"""own.py: a second direct solve of the stored system and more cases. The system: least |K u|^2 / 2 - f.u with W (F u - psi) = 0 (one leaf left out in every connected set) and Bm u = gm.
Written as one symmetric sparse matrix in u, the leaf rows r = K u, the flows q = F u - psi, and three multipliers; K is never squared. One LU, then refinement with residuals and sums in 80-bit numbers. Shares no line with the other reference."""
import numpy as np, scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
LD = np.longdouble
def mul(A, x):
    """csr times 80-bit block"""
    out = np.zeros((A.shape[0], x.shape[1]), LD); ne = np.flatnonzero(np.diff(A.indptr))
    if len(ne): out[ne] = np.add.reduceat(A.data.astype(LD)[:, None] * x[A.indices], A.indptr[ne], axis=0)
    return out
def solve(sy, K, F, psi, gm, D0, rounds=25):
    from pypardiso import PyPardisoSolver
    K, n, m, nl = K.tocsr(), sy.n, sy.m, sy.nl; ne, lab = connected_components(sp.csr_matrix((np.ones(m), (sy.ends[:, 0], sy.ends[:, 1])), (nl, nl)), directed=False)
    big = [np.flatnonzero(lab == j)[np.argmax(sy.m00[lab == j])] for j in range(ne)]; keep = np.setdiff1d(np.arange(nl), big); W = sy.W.tocsr()[keep]; use = np.flatnonzero(np.diff(K.indptr)); K = K[use]; Bm = sy.Bm.tocsr(); live = np.flatnonzero(np.diff(Bm.indptr)); Bm = Bm[live]; k, b, w = K.shape[0], Bm.shape[0], len(keep)
    su = np.sqrt(sy.di); sf = 1 / np.sqrt(np.asarray(sy.F.multiply(sy.F) @ sy.di).ravel().clip(1e-300)); sb = 1 / np.sqrt(np.asarray(Bm.multiply(Bm) @ sy.di).ravel().clip(1e-300)); d = sp.diags
    # the order of the blocks: u, r, q, t (flows), l (volumes), p (rows 1 to 3)
    A = sp.bmat([[None, K.T, None, sy.F.T, None, Bm.T], [K, -sp.identity(k), None, None, None, None], [None, None, None, -sp.identity(m), W.T, None], [sy.F, None, -sp.identity(m), None, None, None], [None, None, W, None, None, None], [Bm, None, None, None, None, None]]).tocsr()
    q1 = 1 / sf; ww = 1 / np.sqrt(np.asarray(W.multiply(W) @ q1**2).ravel()); s = np.concatenate([su, np.ones(k), q1, sf, ww, sb]); s = 2.**np.round(np.log2(s)); As = (d(s) @ A @ d(s)).tocsr(); As.sort_indices(); As = (As + 0 * sp.identity(As.shape[0])).tocsr()
    ps = PyPardisoSolver(mtype=11); ps.factorize(As); c = F.shape[1]; o = np.cumsum([0, n, k, m, m, w, b]); rhs = np.vstack([F, np.zeros((k + m, c)), psi, np.zeros((w, c)), gm[live]]).astype(LD) * s[:, None]; x = np.zeros_like(rhs); h = []; best = None
    A8 = As; en = None
    for it in range(rounds):
        r = rhs - mul(A8, x); e = np.asarray(ps.solve(As, np.asfortranarray(r.astype(float)))).reshape(len(s), c); x = x + e; u = x[:n] * su_(s, n); V = mul(K, u); dV = mul(K, (e[:n] * s[:n, None]).astype(LD)); en = np.sqrt((V**2).sum(0)); h.append(float((np.sqrt((dV**2).sum(0)) / np.maximum(en, 1e-300)).max()))
        if not np.isfinite(h[-1]) or h[-1] < 1e-17 or it > 8 and h[-1] > .5 * min(h[-5:-1]): break
    ps.free_memory(everything=True); u = x[:n] * su_(s, n); V = mul(K, u); q = mul(sy.F.tocsr(), u) - psi; rw = mul(W, q); rb = mul(Bm, u) - gm[live]; cc = F.astype(LD).T @ u; E = D0 - cc - cc.T + V.T @ V
    ro = float(max((abs(ww[:, None] * rw).max(0) / en).max(), (abs(sb[:, None] * rb).max(0) / en).max() if b else 0)); g = F - mul(K.T.tocsr(), V) - mul(sy.F.T.tocsr(), x[o[3]:o[4]] * s[o[3]:o[4], None]) - mul(Bm.T.tocsr(), x[o[5]:] * s[o[5]:, None]); ru = float((np.sqrt(((su[:, None] * g)**2).sum(0)) / en).max())
    return V, u, ((E + E.T) / 2).astype(float), dict(last=h[-1], its=len(h), hist=h, rows=ro, ru=ru, sets=int(ne), pivots=int(ps.get_iparm(14)))
def su_(s, n): return s[:n, None].astype(LD)

# ---------------- more cases
def rng(i, k): import scenes; return np.random.default_rng((scenes.SEED, 77, k, i))
def slab(t0, t1, y, z, wy, wz, B):
    from scenes import LO, HI
    S = [((-t0, -9, -9), (t1, y, 9)), ((-t0, y + wy, -9), (t1, 9, 9)), ((-t0, y, -9), (t1, y + wy, z)), ((-t0, y, z + wz), (t1, y + wy, 9))]; return dict(org=np.full(3, -3.), h=1., boxes=B, C=np.zeros(3), R=np.concatenate([[1., 0.], LO, HI, np.array(S, float).ravel()]))
WQ = (.3, .1, .03, .01, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8, 1e-10)
def case(k):
    """Q: rectangular channels (sides to 10 to 1) at a random place through a slab that ends inside the first cells: the throat lies on a face. C: longer slabs, or finer cells, so that whole leaves lie inside the channel. P: two boxes (thickness down to .05) that move as one, a narrow gap between them and one below"""
    from scenes import room, nested
    f, i = k[0], int(k[1:]); g = rng(i, 'QCP'.index(f))
    if f in 'QC':
        w = WQ[i % 10] * 10.**(.4 * g.random() - .2); w = min(w, .45); asp = 1. if i % 2 else min(10.**g.random(), .9 / w); wy, wz = (w, w * asp) if g.random() < .5 else (w * asp, w); y, z = -1.6 + 2.2 * g.random(2)
        if f == 'Q': t0, t1 = .25 + .65 * g.random(2); B = [((0, 0, 0), (6, 6, 6))] + ([((6, 2, 2), (6, 8, 8))] if i // 10 % 2 else []); L = i // 10 % 2; kd = 'throat'
        else:
            j = i % 3; t0, t1 = (1.1 + .6 * g.random(2)) if j == 0 else (.55 + .4 * g.random(2)) if j == 1 else (.3 + .6 * g.random(2)); B = [((0, 0, 0), (6, 6, 6))] + [[], [((2, 2, 2), (8, 8, 8))], [((2, 2, 2), (8, 8, 8)), ((8, 8, 8), (8, 8, 8))]][j]; L = j; kd = 'inside'
        return dict(scene=slab(t0, t1, y, z, wy, wz, B), mass=0., kind=kd, gap=w, L=L, channel=True, width=w, name=k)
    gp, g2 = (.3, .1, .03, .01)[i % 4], (.1, .01, .03, .3)[i // 4 % 4]; hi = np.array([6.3, 6.1, 5.9]); org = -(.02 + .96 * g.random(3)); L = 3 + i % 2; w1, w2 = (np.array([.4, .4, .3]) + .5 * g.random(3) for _ in 'ab')
    if i % 3 == 0: w2[i // 3 % 3] = .05 * 10.**(.6 * g.random())
    c1 = np.array([2.6, 3.0, 0]) + .4 * g.random(3); c1[2] = gp + w1[2]; ax = i % 3; c2 = c1 + .5 * (g.random(3) - .5); c2[ax] = c1[ax] + w1[ax] + g2 + w2[ax]
    if ax < 2: c2[2] = max(c2[2], .2 + w2[2])
    R = np.concatenate([[1., 0., 0, 0, 0], hi, c1 - w1, c1 + w1, c2 - w2, c2 + w2]); mid = (c1 + c2) / 2; near = c1.copy(); near[ax] = c1[ax] + w1[ax] + g2 / 2; near[2] = near[2] if ax == 2 else gp / 2 + .3; n0 = np.ceil(hi - org - 1e-12).astype(int)
    return dict(scene=dict(org=org, h=1., boxes=nested(org, 1., n0, near, L), C=mid, R=R), mass=0., kind='two boxes', gap=gp, gap2=g2, L=L, name=k)
