"""own.py: a second direct solve of the stored system and more cases. The system: least |K u|^2 / 2 - f.u with W (F u - psi) = 0 (as one row a cut of a tree) and Bm u = gm.
The functions are first written in directions of unit energy, group by group (singular value decompositions); then one symmetric sparse matrix in these and the multipliers. One LU, then refinement with residuals and sums in 80-bit numbers. Shares no line with the other reference."""
import numpy as np, scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
LD = np.longdouble
def mul(A, x):
    """csr times 80-bit block"""
    out = np.zeros((A.shape[0], x.shape[1]), LD); ne = np.flatnonzero(np.diff(A.indptr))
    if len(ne): out[ne] = np.add.reduceat(A.data.astype(LD)[:, None] * x[A.indices], A.indptr[ne], axis=0)
    return out
def basis(D, leaf, nested=True):
    """functions grouped by the set of leaves they live in; each group written in directions of unit energy, by a singular value decomposition of its scaled columns. With nested: less, before that, what the groups on fewer of the same leaves can do (twice)"""
    D = D.tocsc(); n = D.shape[1]; by = {}
    for j in range(n): by.setdefault(tuple(np.unique(leaf[D.indices[D.indptr[j]:D.indptr[j + 1]]]).tolist()), []).append(j)
    at = np.searchsorted(leaf, np.arange(leaf[-1] + 2)); Dr = D.tocsr(); r, c, v = [], [], []; k = 0; done = {}
    for key in sorted(by, key=len):
        J = np.array(by[key]); I = np.concatenate([np.arange(at[q], at[q + 1]) for q in key]) if key else np.zeros(0, int); M = Dr[I][:, J].toarray() if len(I) else np.zeros((0, len(J))); sc = np.linalg.norm(M, axis=0); sc = np.where(sc > 0, sc, 1.); M = M / sc; low = [q for q in key if (q,) in done and len(key) > 1 and nested]; P = np.zeros((0, len(J))); K = np.zeros(0, int)
        if low:                                                                # the cells' own functions first
            p0 = np.cumsum([0] + [at[q + 1] - at[q] for q in key]); C = []; K = []
            for q in low:
                e = key.index(q); Qq, Kq = done[(q,)]; C.append(np.zeros((Qq.shape[1], len(J)))); K.append(Kq); w = slice(p0[e], p0[e + 1])
                for _ in (0, 1): t = Qq.T @ M[w]; M[w] -= Qq @ t; C[-1] += t
            P = np.vstack(C); K = np.concatenate(K)
        U, S, Vt = np.linalg.svd(M, full_matrices=False) if M.size else (M, np.ones(len(J)), np.eye(len(J))); S = np.where(S > 0, S, 1.); T = Vt.T / S; m = T.shape[1]; new = np.arange(k, k + m); k += m
        if len(key) == 1: done[key] = (U, new)
        r.append(np.repeat(J, m)); c.append(np.tile(new, len(J))); v.append((T / sc[:, None]).ravel())
        if len(K): R = -P @ T; r.append(np.repeat(-1 - K, m)); c.append(np.tile(new, len(K))); v.append(R.ravel())      # negative: a row in the cells' new functions
    r, c, v = map(np.concatenate, (r, c, v)); u = r >= 0; T = sp.csr_matrix((v[u], (r[u], c[u])), (n, k)); X = sp.csr_matrix((v[~u], (-1 - r[~u], c[~u])), (k, k)); return (T + T @ X).tocsr()
def cuts(ends, w, nl):
    """a spanning tree over the leaves that keeps the parts with the largest w; one row a tree part: the signed sum of the flows of all parts that cross where the tree is cut. A thin part's flow then stands beside equals, never beside flows of whole faces"""
    from scipy.sparse.csgraph import minimum_spanning_tree, breadth_first_order
    m = len(ends); o = np.argsort(-w, kind='stable'); rank = np.empty(m); rank[o] = np.arange(1, m + 1); a, b = ends.min(1), ends.max(1); first = {}
    for j in o: first.setdefault((a[j], b[j]), j)
    k = np.array(list(first.values())); g = minimum_spanning_tree(sp.csr_matrix((rank[k], (a[k], b[k])), (nl, nl))); g = (g + g.T).tocsr(); up, dep, seen = np.full(nl, -1), np.zeros(nl, int), np.zeros(nl, bool)
    for r in range(nl):
        if seen[r]: continue
        q, pr = breadth_first_order(g, r, directed=False); seen[q] = True
        for i in q[1:]: up[i] = pr[i]; dep[i] = dep[pr[i]] + 1
    r, c, v = [], [], []; row = np.cumsum(up >= 0) - 1
    for j, (x, y) in enumerate(ends):                                  # up from both ends to where they meet
        while x != y:
            if dep[x] >= dep[y]: r.append(row[x]); c.append(j); v.append(1.); x = up[x]
            else: r.append(row[y]); c.append(j); v.append(-1.); y = up[y]
    return sp.csr_matrix((v, (r, c)), (int((up >= 0).sum()), m))
def solve(sy, K, F, psi, gm, D0, rounds=45):
    from pypardiso import PyPardisoSolver
    K, n, m, nl = K.tocsr(), sy.n, sy.m, sy.nl; leaf = sy.leaf; ne, lab = connected_components(sp.csr_matrix((np.ones(m), (sy.ends[:, 0], sy.ends[:, 1])), (nl, nl)), directed=False)
    W = cuts(sy.ends, np.asarray(sy.F.multiply(sy.F) @ sy.di).ravel(), nl); K.eliminate_zeros(); use = np.flatnonzero(np.diff(K.indptr)); K = K[use]; T = basis(K, leaf[use]); Tt = T.T.tocsr(); nz = T.shape[1]; Bm = sy.Bm.tocsr(); live = np.flatnonzero(np.diff(Bm.indptr)); Bm, gm = Bm[live], gm[live]; b, w = Bm.shape[0], W.shape[0]; Fl = sy.F.tocsr(); Kz, Fz, Bz = (K @ T).tocsr(), (Fl @ T).tocsr(), (Bm @ T).tocsr(); d = sp.diags; c = F.shape[1]
    dg = np.asarray(Kz.multiply(Kz).sum(0)).ravel(); su = 1 / np.sqrt(np.where(dg > 0, dg, 1.)); size = lambda M: np.sqrt(np.asarray(M.multiply(M) @ su**2).ravel()).clip(1e-300); sb = 1 / size(Bz)
    Vz = (W @ Fz).tocsr(); ww = 1 / size(Vz); s = np.concatenate([su, ww, sb]); A = sp.bmat([[Kz.T @ Kz, Vz.T, Bz.T], [Vz, None, None], [Bz, None, None]]).tocsr()
    As = (d(s) @ A @ d(s) + 0 * sp.identity(len(s))).tocsr(); As.sort_indices(); ps = PyPardisoSolver(mtype=11); ps.factorize(As); Kt, Ft, Bt, Wt = K.T.tocsr(), Fl.T.tocsr(), Bm.T.tocsr(), W.T.tocsr(); u, l, p = np.zeros((n, c), LD), np.zeros((w, c), LD), np.zeros((b, c), LD); h = []; f8 = lambda x: x.astype(float); S = s[:, None]
    for it in range(rounds):
        t = mul(Wt, l)
        ru = f8(mul(Tt, F - mul(Kt, mul(K, u)) - mul(Ft, t) - mul(Bt, p))); rp = f8(gm - mul(Bm, u)); fu = mul(Fl, u) - psi
        e = np.vstack([ru, f8(-mul(W, fu)), rp]); x = S * np.asarray(ps.solve(As, np.asfortranarray(S * e))).reshape(e.shape); du = mul(T, x[:nz].astype(LD)); u = u + du
        l, p = l + x[nz:nz + w], p + x[nz + w:]
        dV = mul(K, du); en = np.sqrt((mul(K, u)**2).sum(0)); h.append(float((np.sqrt((dV**2).sum(0)) / np.maximum(en, 1e-300)).max()))
        if not np.isfinite(h[-1]) or h[-1] < 1e-15 or it > 8 and h[-1] > .9 * min(h[-5:-1]): break
    ps.free_memory(everything=True); t = mul(Wt, l); V = mul(K, u); cc = F.astype(LD).T @ u; E = D0 - cc - cc.T + V.T @ V; rw = ww[:, None] * mul(W, mul(Fl, u) - psi); rb = sb[:, None] * (mul(Bm, u) - gm); g = su[:, None] * mul(Tt, F - mul(Kt, V) - mul(Ft, t) - mul(Bt, p)); z = lambda y: np.sqrt((y**2).sum(0))
    return V, u, f8((E + E.T) / 2), dict(last=h[-1], its=len(h), hist=h, last_each=f8((z(dV) / en)).tolist(), rows_each=f8(np.hypot(z(rw), z(rb)) / en).tolist(), ru_each=f8(z(g) / en).tolist(), rows=float((np.hypot(z(rw), z(rb)) / en).max()), ru=float((z(g) / en).max()), sets=int(ne))


def check(Y, A, lev, f, d, U):
    """the second solve of the system of j2.py, and how far its reference is from it, load by load"""
    import time, types
    t = time.time(); inc = Y.Inc.tocsc(); inc.sort_indices(); e = inc.indices.reshape(-1, 2); g = inc.data.reshape(-1, 2); e = np.where(g[:, :1] > 0, e, e[:, ::-1]); sy = types.SimpleNamespace(n=Y.n, m=Y.F.shape[0], nl=Y.nl, F=Y.F.tocsr(), W=Y.Inc.tocsr(), ends=e, m00=np.array([l.vol for l in Y.leaves]), Bm=Y.Bm.tocsr(), di=1 / Y.kd, leaf=np.repeat(np.arange(Y.nl), np.diff(lev.off)))
    try:
        V, u, E, o = solve(sy, A.copy(), f, d[0], d[1], Y.D0 if f.shape[1] == 6 and hasattr(Y, 'D0') else np.zeros((f.shape[1],) * 2)); W = mul(A.tocsr(), U.astype(LD)); V = mul(A.tocsr(), u); o['field_each'] = (np.sqrt(((V - W)**2).sum(0)) / np.sqrt((V**2).sum(0))).astype(float).tolist(); o['E'] = E.tolist()
    except Exception as x: o = dict(fail=str(x)[:200])
    o['t'] = time.time() - t; print('second solve', {k: v for k, v in o.items() if k != 'E'}, flush=True); return o
SEED = 361014
def radius(name):
    """y: body radius drawn; v: births at the usual one"""
    a = name.split(':'); return float((1., 2., 3., 4.5, 5.5, 6.3)[int(a[1]) % 6]) if a[0] == 'y' else 3.0
def rig(name):
    """y:I ordinary: radius by I mod 6, gap from 0.3 to 0.003, 3 to 6 levels, any place. v:I births: a wall passes a lattice vertex, edge or plane by 1e-2 to 1e-11"""
    import cases
    from geom import Rig
    a = name.split(':'); i = int(a[1]); r = np.random.default_rng((SEED, 5 if a[0] == 'y' else 6, i)); d = r.standard_normal(3); d /= np.linalg.norm(d)
    if a[0] == 'y':
        gap = 10.**(-.52 - 2 * r.random()); off = .98 * (r.random(3) - .5); return Rig(off, d, 7 - radius(name) - gap, 1.0, 3 + i // 6 % 4, 3.0)
    for t in range(200):
        off = r.random(3) - .5; q = cases.born(off, d, ('vo', 'vi', 'ed', 'po')[i % 4], 10.**-(2 + 9 * r.random()), gap=(.3, .03, .01)[i % 3])
        if cases.inside(q) > 1e-3: return q
    raise ValueError(name)

def on_region(i):
    """u:I: a wall (even I: the vessel's, odd: the body's) passes, by 1e-3 to 1e-9, a lattice vertex that lies on the surface of a refined region"""
    from geom import Rig
    r = np.random.default_rng((SEED, 7, i)); dl = 10.**-(3 + 6 * (i % 7) / 6)
    for t in range(4000):
        off = .9 * (r.random(3) - .5); d = r.standard_normal(3); d /= np.linalg.norm(d); gap = (.3, .1, .03)[i % 3]; q = Rig(off, d, 4 - gap, 1.0, 3, 3.0); k = 1 + int(r.integers(3)); lo, n = q.o[k], q.n[k]; v = lo + r.integers(0, n + 1, 3); a = int(r.integers(3)); v[a] = lo[a] + n * int(r.integers(2)); x = q.org + q.hk(k) * v; C, R = (q.C1, 7.) if i % 2 == 0 else (q.C0, 3.); w = x - C; s = np.linalg.norm(w)
        if abs(s - R) > .3 * q.hk(k) or np.sort(abs(w / s))[0] < .3: continue
        off2 = off + w / s * (s - (R - dl if i % 2 == 0 else R + dl)); p = Rig(off2, d, 4 - gap, 1.0, 3, 3.0)
        if all((np.asarray(p.o[j]) == np.asarray(q.o[j])).all() and p.n[j] == q.n[j] for j in range(4)): return p
    raise ValueError(i)
WQ = (.3, .1, .03, .01, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8, 1e-10)
def box(name):
    """th:Q:I throats on a face, th:C:I channels with leaves inside: the same rooms as in the first code's own.py"""
    from boxrig import BoxRig, region
    f, i = name.split(':')[1], int(name.split(':')[2])
    if f in 'WP':
        g = np.random.default_rng((SEED, 78, 'WP'.index(f), i)); w1, w2 = (np.array([.35, .35, .35]) + .4 * g.random(3) for _ in 'ab')
        if f == 'W':                                                   # 1, 2 or 3 outer walls lie 0.1 to 1e-9 past a lattice plane, one box inside
            dl = 10.**-(1 + i % 9); hi = np.array([2.7, 2.6, 2.3]); hi[:1 + i % 3] = 2 + dl * np.array([1, 1.7, 2.3])[:1 + i % 3]; c = -.3 + .6 * g.random(3); L, R = region('ur'[i // 3 % 2]); return BoxRig([(c - w1, c + w1)], L, R, hi=hi)
        gp = (.1, .03, .01, .003)[i % 4]; ax = i % 3; L, R = region('rt'[i // 4 % 2]); m = -.25 + .5 * g.random(3); c1, c2 = m.copy(), m + .3 * (g.random(3) - .5); c1[ax] = m[ax] - gp / 2 - w1[ax]; c2[ax] = m[ax] + gp / 2 + w2[ax]
        if i % 2: w2[(ax + 1) % 3] = .05                               # one is a plate
        return BoxRig([(c1 - w1, c1 + w1), (c2 - w2, c2 + w2)], L, R)
    g = np.random.default_rng((SEED, 77, 'QC'.index(f), i)); w = WQ[i % 10] * 10.**(.4 * g.random() - .2); w = min(w, .45); asp = 1. if i % 2 else min(10.**g.random(), .9 / w); wy, wz = (w, w * asp) if g.random() < .5 else (w * asp, w); y, z = -1.6 + 2.2 * g.random(2)
    if f == 'Q': t0, t1 = .25 + .65 * g.random(2); L, R = region('uh'[i // 10 % 2])
    else: j = i % 3; t0, t1 = (1.1 + .6 * g.random(2)) if j == 0 else (.55 + .4 * g.random(2)) if j == 1 else (.3 + .6 * g.random(2)); L, R = region('urt'[j])
    return BoxRig([((-t0, -9, -9), (t1, y, 9)), ((-t0, y + wy, -9), (t1, 9, 9)), ((-t0, y, -9), (t1, y + wy, z)), ((-t0, y, z + wz), (t1, y + wy, 9))], L, R)


def wrap():
    """the names of cases.py and those drawn here, behind one pair of functions"""
    import cases
    r0, m0 = cases.radius, cases.make
    cases.radius = lambda n: radius(n) if n[0] in 'yv' else r0(n)
    cases.make = lambda n: on_region(int(n[2:])) if n[0] == 'u' else rig(n) if n[0] in 'yv' else m0(n)
