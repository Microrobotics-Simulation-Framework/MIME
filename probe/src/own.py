"""own.py out.jsonl SCENE..: a second code for the space on nested finer regions that may share faces. Definition: piecewise quadratics in each direction on every cell of the composite lattice (wet or not), equal wherever two closed cells touch; then only the wet cells are looked at.
Written from that definition: conditions between cells of two sizes solved in fractions; own weight, own energy, own rows. Compared with the first code: number of functions, is each of its functions in this space, and the answers of the whole flow problem.
Scenes sh:i share faces (1, 2, 3 directions), no:i the same body with regions that do not."""
import sys, json, time, itertools, traceback, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
from fractions import Fraction as Q
from boxrig import BoxRig
from rigs import CapRig
SEED = 77121
O3 = list(itertools.product(range(3), repeat=3))
nr = lambda x: np.linalg.norm(x, axis=0)


def scene(name):
    fam, i = name.split(':'); i = int(i); r = np.random.default_rng([SEED, i]); u = r.uniform; lo, hi = -u(3.25, 3.75, 3), u(3.25, 3.75, 3); c = u(-.6, .6, 3)
    if i % 2: a = u(.55, .95, 3); g = BoxRig([(c - a, c + a)], 0, None, 1., lo, hi); body = ('box', c - a, c + a); near = c + a * r.choice((-1, 1), 3)
    else: R = u(.6, 1.1); g = CapRig([(c, c, R)], (), lo, hi); d = r.standard_normal(3); body = ('ball', c, R); near = c + R * d / np.linalg.norm(d)
    k = 1 + i // 2 % 3; D = r.permutation(3)[:k]; S = r.integers(0, 2, 3); L = 2 if i < 6 else 3; m = 3 if i < 6 else 2
    o = np.clip(np.round(near + 8 - m / 2).astype(int), 5, 11 - m); g.L = L; g.o.append(2 * o); g.n.append(2 * m)
    for j in range(2, L + 1):
        a, n = g.o[-1], g.n[-1]; w = 2; q = np.clip(np.round((near + 8) * 2**(j - 1) - 1).astype(int), a + 1, a + n - w - 1)
        for d in D:
            if fam == 'sh': q[d] = a[d] if S[d] == 0 else a[d] + n - w
            else: q[d] = a[d] + 1 if S[d] == 0 else a[d] + n - w - 1
        g.o.append(2 * q); g.n.append(2 * w)
    return g, body, lo, hi, '%s, %d regions, %s in %d directions' % (body[0], L, 'shared faces' if fam == 'sh' else 'one cell apart', k)


def lag(t): return ((1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1))
def dlag(t): return (4 * t - 3, 4 - 8 * t, 4 * t - 1)


def cells(g):
    """all cells of the composite lattice near the tank: (level, index). Lengths in units of half the finest cell, from the lattice's corner"""
    L = g.L; out = []
    for k in range(L + 1):
        rng = [range(3, 13)] * 3 if k == 0 else [range(int(g.o[k][d]), int(g.o[k][d]) + int(g.n[k])) for d in range(3)]
        for I in itertools.product(*rng):
            if k < L and all(g.o[k + 1][d] <= 2 * I[d] < g.o[k + 1][d] + g.n[k + 1] for d in range(3)): continue
            out.append((k, I))
    return out


def space(g, loose=0, wet=()):
    """-> cells, for each cell its 27 node values as combinations of the free values. loose: controls. 1: all conditions of one node between a wet cell and a wet coarser cell left out; 2: only cells one size coarser are met, so a face shared by two regions is left open"""
    L = g.L; C = cells(g); size = lambda k: 2 * 2**(L - k); at = {}
    for c, (k, I) in enumerate(C): at[k, I] = c
    var = {}; node = []
    for k, I in C:
        s = size(k); node.append([var.setdefault((k, tuple(s * I[d] + s // 2 * a[d] for d in range(3))), len(var)) for a in O3])
    lev = {v: q[0] for q, v in var.items()}; rows = []; hot = {v for c, nd in enumerate(node) if C[c] in wet for v in nd}; skip = None
    for (k, x), v in list(var.items()):
        if k == 0: continue
        seen = set()
        for e in itertools.product((-1, 0), repeat=3):                    # coarser cells whose closure holds the point
            for j in range(k):
                s = size(j); I = tuple((x[d] + e[d]) // s for d in range(3)); c = at.get((j, I))
                if c is None or c in seen: continue
                seen.add(c); f = [lag(Q(x[d] - s * I[d], s)) for d in range(3)]; row = {v: Q(-1)}
                for a, w in zip(O3, node[c]):
                    z = f[0][a[0]] * f[1][a[1]] * f[2][a[2]]
                    if z: row[w] = row.get(w, 0) + z
                if loose == 1 and skip is None and k == L and v in hot and (j, I) in wet and len(row) > 2: skip = v
                if loose == 2 and j < k - 1: continue
                rows.append((k, row, v))
    rows.sort(key=lambda t: t[0])
    rows = [q[:2] for q in rows if q[2] != skip]
    tied = {}

    def plain(row):
        out = {}
        for v, z in row.items():
            if v in tied:
                for w, y in tied[v].items(): out[w] = out.get(w, 0) + z * y
            else: out[v] = out.get(v, 0) + z
        return {v: z for v, z in out.items() if z}
    users = {}
    for _, row in rows:
        row = plain(row)
        if not row: continue
        v = max(row, key=lambda q: (lev[q], q)); z = row.pop(v); new = {w: -y / z for w, y in row.items()}; tied[v] = new
        for t in users.pop(v, ()):                                           # those already tied to v
            y = tied[t].pop(v, 0)
            if y:
                for w, q in new.items(): tied[t][w] = tied[t].get(w, 0) + y * q; users.setdefault(w, set()).add(t)
        for w in new: users.setdefault(w, set()).add(v)
    free = {v: i for i, v in enumerate(sorted(v for v in lev if v not in tied))}; I_, J, V = [], [], []
    for c, nd in enumerate(node):
        for a, v in enumerate(nd):
            for w, y in (tied[v].items() if v in tied else ((v, 1),)):
                if y: I_.append(27 * c + a); J.append(free[w]); V.append(float(y))
    return C, sp.csr_matrix((V, (I_, J)), (27 * len(C), len(free)))


def weight(body, lo, hi, X, h=1.):
    s = 0.; g = np.zeros_like(X)
    for d in range(3): p, q = X[:, d] - lo[d], hi[d] - X[:, d]; s = s + 1 / p + 1 / q; g[:, d] += -1 / p**2 + 1 / q**2
    if body[0] == 'ball': v = X - body[1]; r = np.sqrt((v**2).sum(1)); n = r - body[2]; v = v / r[:, None]
    else: v = np.where(X > body[2], X - body[2], np.where(X < body[1], X - body[1], 0.)); n = np.sqrt((v**2).sum(1)); v = v / n[:, None]
    s = s + 1 / n; g = g - v / n[:, None]**2; w = 1 / (1 + h * s); return w, -h * w[:, None]**2 * g


def shape(x0, h, X):
    t = (X - x0) / h; f = [np.array(lag(t[:, d])).T for d in range(3)]; g = [np.array(dlag(t[:, d])).T / h for d in range(3)]
    f = [a if a.shape == (len(X), 3) else a.reshape(len(X), 3) for a in f]; m = lambda a: np.einsum('pi,pj,pk->pijk', *a).reshape(len(X), 27); return m(f), [m([g[e] if e == d else f[e] for e in range(3)]) for d in range(3)]


def push(X): return np.stack([np.stack([np.sin(1.1 * X[:, 1] + .3), np.cos(.9 * X[:, 2]), np.sin(.8 * X[:, 0] - .5 * X[:, 1])], 1), np.stack([X[:, 1] * 0 + 1, 0 * X[:, 0], 0 * X[:, 0]], 1) * np.exp(-((X - .3)**2).sum(1))[:, None], np.stack([-X[:, 1], X[:, 0], .3 * X[:, 2]**2], 1)], 2)      # three smooth forces


def compare(name, loose=0):
    from wdisc import WDisc
    import sco, tc
    t0 = time.time(); g, body, lo, hi, words = scene(name); Y = WDisc(g); Y.assemble(); Sp = Y.sp; C, Z = space(g, loose, {(l.k, tuple(int(v) for v in l.I)) for l in Y.leaves}); at = {c: i for i, c in enumerate(C)}; nl = Y.nl; idx = np.concatenate([27 * at[l.k, tuple(int(v) for v in l.I)] + np.arange(27) for l in Y.leaves]); R = Z[idx]; use = np.flatnonzero(np.diff(R.tocsc().indptr)); R = R[:, use].tocsr(); n = len(use); o = dict(case=name, words=words, loose=loose, leaves=nl, cells=len(C), mine=n, theirs=int(Sp.n), volmin=min(l.vol / l.h**3 for l in Y.leaves))
    # is every one of its functions in my space, and the other way round
    import space as theirs
    I, J, V = [], [], []
    for c, l in enumerate(Y.leaves):
        q, X = Sp.local(c); P = l.x0 + l.h / 2 * np.array(O3); t = (P - l.a) / l.l; T = theirs.tens([theirs.bern(t[:, d], 2) for d in range(3)]) @ X; a, b = np.nonzero(T); I.append(27 * c + a); J.append(q[b]); V.append(T[a, b])
    H = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (27 * nl, Sp.n)); H = H @ sp.diags(1 / np.sqrt(np.asarray(H.multiply(H).sum(0)).ravel()))

    def inside(B, A):
        d = 1 / np.sqrt(np.asarray(A.multiply(A).sum(0)).ravel()); A = (A @ sp.diags(d)).tocsc(); f = sl.splu((A.T @ A).tocsc(), options=dict(SymmetricMode=True), diag_pivot_thresh=0.); w = 0.; sm = np.abs(f.U.diagonal()).min()
        for j in range(0, B.shape[1], 400): X = B[:, j:j + 400].toarray(); E = X - A @ f.solve(A.T @ X); E = E - A @ f.solve(A.T @ E); w = max(w, float((nr(E) / nr(X)).max()))
        return w, float(sm)
    o['theirs_in_mine'], o['pivot_mine'] = inside(H, R)
    try: o['mine_in_theirs'], o['pivot_theirs'] = inside(R @ sp.identity(n, format='csc'), H)
    except Exception as E: o['mine_in_theirs'] = repr(E)[:100]
    # the flow problem in my code: energy 2 e:e, flux through every shared face, first moments of the divergence; the points of the volume and face rules are the shared geometry's
    AI, AJ, AV = [], [], []; pos = {}; b = np.zeros((27 * nl * 3, 3)); bt = np.zeros((Y.n, 3)); mom = []; ro = 0; keep = []; r2 = np.sqrt(2)
    for c, l in enumerate(Y.leaves):
        P, W = g.vol_quad(l.x0, l.h)[:2]; w, gw = weight(body, lo, hi, P); f, df = shape(l.x0, l.h, P); G = [(w[:, None] * df[d] + gw[:, d:d + 1] * f) * np.sqrt(W)[:, None] for d in range(3)]; m = len(P); M = np.zeros((6 * m, 81))
        for d in range(3): e = (d + 1) % 3; M[d * m:(d + 1) * m, d::3] = r2 * G[d]; M[(3 + d) * m:(4 + d) * m, e::3] = G[d]; M[(3 + d) * m:(4 + d) * m, d::3] = G[e]
        M = np.linalg.qr(M, mode='r'); a_, b_ = np.nonzero(M); AI.append(ro + a_); AJ.append(81 * c + b_); AV.append(M[a_, b_]); ro += len(M); p = push(P)
        for d in range(3): b[81 * c + d:81 * c + 81:3] = f.T @ ((w * W)[:, None] * p[:, d])
        q, X = Sp.local(c); t = (P - l.a) / l.l; T = theirs.tens([theirs.bern(t[:, d], 2) for d in range(3)]) @ X; keep.append((q, T, w, W, f))
        for d in range(3): np.add.at(bt, 3 * q + d, T.T @ ((w * W)[:, None] * p[:, d]))
        B = np.zeros((3, 81))
        for d in range(3): B[d, d::3] = -(w * W) @ f / l.h
        mom.append(B)
    FI, FJ, FV, inc = [], [], [], []; m = 0; cell = {(l.k, tuple(int(v) for v in l.I)): c for c, l in enumerate(Y.leaves)}
    for c, l in enumerate(Y.leaves):
        for d in range(3):
            for t in (0, 1):
                k, I = l.k, list(int(v) for v in l.I); I[d] += 2 * t - 1; j = None; I = tuple(I)
                if (k, I) in cell: j = cell[k, I]; own = t == 1
                else:
                    while k > 0 and j is None: k, I = k - 1, tuple(v >> 1 for v in I); j = cell.get((k, I))
                    own = j is not None
                if not own: continue
                y = l.x0.copy(); y[d] += t * l.h; P, W = g.face_quad(y, l.h, d)[0]
                if not len(W): continue
                w = weight(body, lo, hi, P)[0]; f = shape(l.x0, l.h, P)[0]; v = (w * W) @ f; FI.append(np.full(27, m)); FJ.append(81 * c + d + 3 * np.arange(27)); FV.append(v); s = 2 * t - 1; inc += [(c, m, s), (j, m, -s)]; m += 1
                for q, e, ll in ((c, s, l), (j, -s, Y.leaves[j])):
                    x = (P - ll.x0) / ll.h; f2 = shape(ll.x0, ll.h, P)[0]
                    for i in range(3): mom[q][i, d::3] += e * (w * W * x[:, i]) @ f2
    Z3 = sp.kron(R, sp.identity(3)).tocsr(); A = (sp.csr_matrix((np.concatenate(AV), (np.concatenate(AI), np.concatenate(AJ))), (ro, 81 * nl)) @ Z3).tocsr(); F = (sp.csr_matrix((np.concatenate(FV), (np.concatenate(FI), np.concatenate(FJ))), (m, 81 * nl)) @ Z3).tocsr(); Bm = (sp.csr_matrix(sp.block_diag([sp.csr_array(q) for q in mom], format='csr')) @ Z3).tocsr(); Inc = sp.csr_matrix(([e for *_, e in inc], ([c for c, *_ in inc], [q for _, q, _ in inc])), (nl, m), dtype=float)
    o['parts'] = [m, len(Y.pi)]; bl = [np.arange(3 * j, 3 * j + 3) for j in range(n)]; x, last, _ = sco.direct(A, F, Bm, Inc, bl, Z3.T @ b); x = x.astype(float); U = Z3 @ x
    import truth
    D = Y.sparse_root(); xt, h = truth.Truth(Y, D).solve(bt); xt = xt.astype(float); o['last'] = [last, max(h['last'])]; o['work'] = [((Z3.T @ b) * x).sum(0).tolist(), (bt * xt).sum(0).tolist()]
    forms = dict(direct=xt)
    try: s = tc.build(g); X, e, rw, why = s.solve(bt); forms['form'] = X; o['form'] = dict(N=s.N, bound=e.tolist(), why=why, n=s.n, planes=s.planes)
    except tc.Refusal as E: o['form'] = dict(why=[str(E)])
    for k, X in forms.items():                                          # velocities at the points of the volume rule, root of the mean square of the difference
        a = np.zeros(3); z = np.zeros(3)
        for c, (q, T, w, W, f) in enumerate(keep):
            for d in range(3): u = w[:, None] * (f @ U[81 * c + d:81 * c + 81:3]); v = w[:, None] * (T @ X[3 * q + d]); a += W @ (u - v)**2; z += W @ u**2
        o['apart_' + k] = np.sqrt(a / z).tolist()
    o['work_apart'] = (np.abs(np.array(o['work'][0]) / np.array(o['work'][1]) - 1)).tolist(); o['seconds'] = time.time() - t0; return o


if __name__ == '__main__':
    np.seterr(all='ignore')
    for a in sys.argv[2:]:
        c, *l = a.split('+')
        try: o = compare(c, int(l[0]) if l else 0)
        except Exception as E: traceback.print_exc(); o = dict(case=a, broke=repr(E)[:300])
        open(sys.argv[1], 'a').write(json.dumps(o, default=lambda v: v.item() if hasattr(v, 'item') else str(v)) + '\n'); print({k: v for k, v in o.items()}, flush=True)
