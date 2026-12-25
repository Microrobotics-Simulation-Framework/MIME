"""Solve in square-root form on overlapping cells: direct (strip by strip) and conjugate steps with patches and glued levels.
python solve.py out.json "scene gap h deg pose patch levels [rho] / ..." """
import sys, json, time, numpy as np, scipy.sparse as sp, scipy.linalg as sl
from math import comb
import flat
from sq import scene as zscene

LIFT = 10 ** 9


def rows_of(blocks, m):
    return np.vstack(blocks) if blocks else np.zeros((0, m))


def cell_ids(s, p): return {(x, y) if x != LIFT else (LIFT, int(q)) for x, y, q in zip(s.cx[p].tolist(), s.cy[p].tolist(), p.tolist())}


class Lev:
    """boxes (i, j, positions, triangle, driven columns); unknown p belongs to cell (cx, cy), cx = LIFT for the global ones."""
    def __init__(s, loc, cx, cy, nt, rho, rh=0.):
        s.cx, s.cy, s.nt, s.rho, s.rh, s.n = cx, cy, nt, rho, rh, len(cx); g = {}
        for l in loc: g.setdefault((l[0], l[1]), []).append(l)
        s.loc = []
        for (i, j), L in sorted(g.items()):
            pos = np.unique(np.concatenate([l[2] for l in L])); q = len(pos); A = np.zeros((sum(len(l[3]) for l in L), q + nt)); a = 0
            for l in L: b = a + len(l[3]); A[a:b, np.searchsorted(pos, l[2])] = l[3]; A[a:b, q:] = l[4]; a = b
            R = np.linalg.qr(A, mode='r') if A.shape[0] > A.shape[1] else A; s.loc.append((i, j, pos, R[:, :q], R[:, q:]))

    def hat(s):
        """each cell's own functions made orthonormal, ridge included as rows (its diagonal block of the matrix is then 1)."""
        cell = {}
        for p in range(s.n): cell.setdefault((s.cx[p], s.cy[p]) if s.cx[p] != LIFT else (LIFT, p), []).append(p)
        at = {}
        for k, l in enumerate(s.loc):
            for c in cell_ids(s, l[2]): at.setdefault(c, []).append(k)
        s.T = {}; ext = {}
        for c, p in cell.items():
            p = np.array(p); B = [np.sqrt(s.rho) * np.eye(len(p))]; w = []
            for k in at[c]: f = np.isin(p, s.loc[k][2]); q = np.searchsorted(s.loc[k][2], p[f]); X = np.zeros((len(s.loc[k][3]), len(p))); X[:, f] = s.loc[k][3][:, q]; B.append(X); w.append((k, q, f))
            T = np.linalg.qr(np.vstack(B), mode='r'); cut = getattr(s, 'cut', 0)
            if cut:                        # comparison only: small directions dropped by a threshold
                u, v, w3 = np.linalg.svd(T); v = np.where(v < cut * v[0], 1e30, v); T = np.linalg.qr((u * v).T.T @ w3, mode='r') if (v < 1e29).all() else (v[:, None] * w3)
            s.T[c] = (p, T)
            for (k, q, f), X in zip(w, B[1:]): Y = sl.solve_triangular(T, X.T, trans='T', check_finite=False).T; ext.setdefault(k, []).append((p, Y))
            ext[at[c][0]].append((p, None, np.sqrt(s.rho) * sl.solve_triangular(T, np.eye(len(p)), check_finite=False)))
            if s.rh > 0 and c[0] != LIFT: ext[at[c][0]].append((p, None, np.sqrt(s.rh) * np.eye(len(p))))
        L = []
        for k, l in enumerate(s.loc):
            pos = np.unique(np.concatenate([e[0] for e in ext[k]])); m = len(l[3]); add = sum(len(e[0]) for e in ext[k] if len(e) == 3); A = np.zeros((m + add, len(pos) + s.nt)); A[:m, len(pos):] = l[4]; a = m
            for e in ext[k]:
                q = np.searchsorted(pos, e[0])
                if len(e) == 2: A[:m, q] = e[1]
                else: A[a:a + len(e[0]), q] = e[2]; a += len(e[0])
            R = np.linalg.qr(A, mode='r') if A.shape[0] > A.shape[1] else A; L.append((l[0], l[1], pos, R[:, :len(pos)], R[:, len(pos):]))
        s.loc = L; s.rho0 = s.rho; s.rho = 0.; I, J, V, W = [], [], [], []
        for p, T in s.T.values(): q = len(p); I.append(np.repeat(p, q)); J.append(np.tile(p, q)); V.append(T.ravel()); W.append(sl.solve_triangular(T, np.eye(q), check_finite=False).ravel())
        I = np.concatenate(I); J = np.concatenate(J); s.Tm = sp.csr_matrix((np.concatenate(V), (I, J)), (s.n, s.n)); s.Ti = sp.csr_matrix((np.concatenate(W), (I, J)), (s.n, s.n)); return s

    def factor(s):
        """orthogonal elimination, one strip of cells after the other; global ones last."""
        st = np.unique(s.cx); s.bl = []; car = np.zeros((0, 0)); cc = np.zeros(0, int); nt = s.nt; by = {}
        for l in s.loc: by.setdefault(int(s.cx[l[2]].min()), []).append(l)
        ct = np.zeros((0, nt))
        for x in st:
            L = by.get(int(x), []); own = np.flatnonzero(s.cx == x); allc = np.unique(np.concatenate([own, cc] + [l[2] for l in L])); oth = np.setdiff1d(allc, own); col = np.concatenate([own, oth]); w = np.empty(s.n, int); w[col] = np.arange(len(col))
            m = len(car) + sum(len(l[3]) for l in L) + len(own); A = np.zeros((m, len(col) + nt)); a = len(car); A[:a, w[cc]] = car; A[:a, len(col):] = ct
            for l in L: b = a + len(l[3]); A[a:b, w[l[2]]] = l[3]; A[a:b, len(col):] = l[4]; a = b
            A[a:, :len(own)] = np.sqrt(s.rho) * np.eye(len(own)); R = np.linalg.qr(A, mode='r'); k = len(own); s.bl.append((own, oth, R[:k, :k], R[:k, k:len(col)], R[:k, len(col):])); cc = oth; car = R[k:, k:len(col)]; ct = R[k:, len(col):]
        s.force = ct.T @ ct; s.fill = sum(len(b[0]) * (len(b[0]) + 1) // 2 + b[3].size for b in s.bl); return s

    def least(s):
        """the minimiser for the driven columns."""
        X = np.zeros((s.n, s.nt))
        for own, oth, D, U, T in s.bl[::-1]: X[own] = sl.solve_triangular(D, -T - U @ X[oth], check_finite=False)
        return X

    def inv(s, r):
        """(A^T A + rho)^-1 r by the two triangles."""
        y = r.copy(); z = np.zeros_like(r)
        for own, oth, D, U, T in s.bl: z[own] = sl.solve_triangular(D, y[own], trans='T', check_finite=False); y[oth] -= U.T @ z[own]
        for own, oth, D, U, T in s.bl[::-1]: z[own] = sl.solve_triangular(D, z[own] - U @ z[oth], check_finite=False)
        return z

    def field(s, x): return [l[3] @ x[l[2]] for l in s.loc]
    def adj(s, f):
        y = np.zeros(s.n)
        for l, q in zip(s.loc, f): y[l[2]] += l[3].T @ q
        return y

    def mat(s):
        I, J, V = [], [], []
        for l in s.loc: q = len(l[2]); I.append(np.repeat(l[2], q)); J.append(np.tile(l[2], q)); V.append((l[3].T @ l[3]).ravel())
        return sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (s.n, s.n)) + s.rho * sp.eye(s.n)

    def patches(s, w):
        """triangles of all w x w groups of cells."""
        idx = {}
        for p in range(s.n):
            if s.cx[p] != LIFT: idx.setdefault((s.cx[p], s.cy[p]), []).append(p)
        bx = {}
        for l in s.loc:
            for c in set(zip(s.cx[l[2]].tolist(), s.cy[l[2]].tolist())):
                if c[0] != LIFT: bx.setdefault(c, []).append(l)
        xs = [c[0] for c in idx]; ys = [c[1] for c in idx]; s.pat = []; seen = set()
        for a in range(min(xs) - w + 1, max(xs) + 1):
            for b in range(min(ys) - w + 1, max(ys) + 1):
                cs = tuple(c for c in ((a + i, b + j) for i in range(w) for j in range(w)) if c in idx)
                if not cs or cs in seen: continue
                seen.add(cs)
        seen = [c for c in seen if not any(set(c) < set(d) for d in seen)]
        for cs in seen:
            e = np.sort(np.concatenate([idx[c] for c in cs])); L = {id(l): l for c in cs for l in bx.get(c, [])}.values(); m = -np.ones(s.n, int); m[e] = np.arange(len(e)); B = [np.sqrt(s.rho) * np.eye(len(e))]
            for l in L: q = m[l[2]]; k = q >= 0; A = np.zeros((len(l[3]), len(e))); A[:, q[k]] = l[3][:, k]; B.append(A)
            s.pat.append((e, np.linalg.qr(np.vstack(B), mode='r')))
        s.stored = sum(len(e) * (len(e) + 1) // 2 for e, _ in s.pat)

    def smooth(s, r):
        z = np.zeros_like(r)
        for e, T in s.pat: z[e] += sl.solve_triangular(T, sl.solve_triangular(T, r[e], trans='T', check_finite=False), check_finite=False)
        return z


def prep(s):
    """for the patch-after-patch sweep: each patch with the columns of the formed matrix it moves."""
    S = s.mat().tocsc(); s.S = S.tocsr(); s.seq = []
    for e, T in s.pat:
        C = S[:, e]; q = np.unique(C.indices); s.seq.append((e, T, q, C[q].toarray()))


def sweep(s, z, r, back):
    """one pass over the patches, forward or backward; r is kept equal to b - S z."""
    for e, T, q, C in (s.seq[::-1] if back else s.seq):
        d = sl.solve_triangular(T, sl.solve_triangular(T, r[e], trans='T', check_finite=False), check_finite=False); z[e] += d; r[q] -= C @ d


def glue(lo, nx, ny, term, nl):
    """prolongation of 2 x 2 glued cells, unscaled."""
    nd = np.arange(nx * ny); X = nd // ny; Y = nd % ny; x2 = (X + lo[0]) // 2; y2 = (Y + lo[1]) // 2; l2 = np.array([x2.min(), y2.min()]); x2 -= l2[0]; y2 -= l2[1]; my = y2.max() + 1; mx = x2.max() + 1; J = x2 * my + y2; nf = len(term)
    ts = {t: i for i, t in enumerate(term)}; I = []; Q = []; V = []
    for j in nd:
        cx, cy = [((c + o) % 2 - .5) / 2 for c, o in ((X[j], lo[0]), (Y[j], lo[1]))]
        for (f, (a, b)), it in ts.items():
            for p in range(a + 1):
                for q in range(b + 1): I.append(nl + j * nf + ts[f, (p, q)]); Q.append(nl + J[j] * nf + it); V.append(comb(a, p) * comb(b, q) * .5 ** (p + q) * cx ** (a - p) * cy ** (b - q))
    I = np.concatenate([np.arange(nl), I]).astype(int); Q = np.concatenate([np.arange(nl), Q]).astype(int); V = np.concatenate([np.ones(nl), V]); return sp.csr_matrix((V, (I, Q)), (nl + nx * ny * nf, nl + mx * my * nf)), l2, mx, my


def ladder(s, nlev, rho, rh=0.):
    """levels from a Flat space: each with its own scaled unknowns, and the maps between them."""
    F = s.F; cid = lambda idx, ny, nf: (np.where(idx < F.nl, LIFT, (idx - F.nl) // nf // ny), np.where(idx < F.nl, LIFT, (idx - F.nl) // nf % ny))
    cx, cy = cid(s.free, F.ny, F.nf); out = [Lev(s.loc, cx, cy, s.nt, rho, rh).hat()]; Ps = []; lo, nx, ny = s.lo, F.nx, F.ny; keep = s.free; D = s.D[keep]
    for _ in range(nlev - 1):
        P, lo2, mx, my = glue(lo, nx, ny, s.term, F.nl); P = P[keep]; P = out[-1].Tm @ (sp.diags(1 / D) @ P); L = []; d2 = np.zeros(P.shape[1]); P = P.tocsr()
        for l in out[-1].loc:
            q = P[l[2]]; c = np.unique(q.indices); R = l[3] @ q[:, c].toarray(); d2[c] += (R ** 2).sum(0); L.append((l[0] // 2, l[1] // 2, c, R, l[4]))
        k2 = np.flatnonzero(d2 > 0); k2 = k2[k2 >= s.nt]; D2 = 1 / np.sqrt(d2[k2]); m = -np.ones(P.shape[1], int); m[k2] = np.arange(len(k2)); LL = []
        for i, j, c, R, T in L: q = m[c]; k = q >= 0; LL.append((i, j, q[k], R[:, k] * D2[q[k]], T))
        cx, cy = cid(k2, my, F.nf); lc = Lev(LL, cx, cy, s.nt, rho, rh).hat(); Ps.append((P[:, k2] @ sp.diags(D2) @ lc.Ti).tocsr()); out.append(lc); lo, nx, ny, keep, D = lo2, mx, my, k2, D2
    return out, Ps


def ladder_z(s, rho, rh):
    """control: the smooth splines (spacing h and 2 h, nested), same treatment."""
    F = s.F; g = s.free < F.nl; q = (s.free - F.nl) // F.nf; A = Lev(s.loc, np.where(g, LIFT, q // F.ny), np.where(g, LIFT, q % F.ny), s.nt, rho, rh).hat(); P = (A.Tm @ s.prolong()).tocsr(); L = []; d2 = np.zeros(P.shape[1])
    for l in A.loc: q = P[l[2]]; c = np.unique(q.indices); R = l[3] @ q[:, c].toarray(); d2[c] += (R ** 2).sum(0); L.append((l[0] // 2, l[1] // 2, c, R, l[4]))
    D = 1 / np.sqrt(np.maximum(d2, 1e-300)); D[d2 == 0] = 0; L = [(i, j, c, R * D[c], T) for i, j, c, R, T in L]; k = s.kept2; g = k < F.nl; q = (k - F.nl) // F.nf
    C = Lev(L, np.where(g, LIFT, q // s.ny2), np.where(g, LIFT, q % s.ny2), s.nt, rho, rh).hat(); return [A, C], [(P @ sp.diags(D) @ C.Ti).tocsr()]


def pcg(L, Ps, X, fs, form='tri', cyc='add', mx=200):
    """steps to 1e-3, 1e-6, 1e-8 (force; field), from rest. form 'tri': through the triangles; 'mat': the formed matrix."""
    A = L[0]; S = A.mat() if form == 'mat' else None; op = (lambda x: S @ x) if form == 'mat' else (lambda x: A.adj(A.field(x)) + A.rho * x)
    ops = [op] + [(lambda x, l=l: l.adj(l.field(x)) + l.rho * x) for l in L[1:]]
    def M(r, i=0):
        if cyc == 'diag': return r
        if i == len(L) - 1: return L[i].inv(r)
        if cyc == 'gs':
            z = np.zeros_like(r); q = r.copy(); sweep(L[i], z, q, False); c = Ps[i] @ M(Ps[i].T @ q, i + 1); z += c; q -= L[i].S @ c; sweep(L[i], z, q, True); return z
        if cyc == 'add': return L[i].smooth(r) + Ps[i] @ M(Ps[i].T @ r, i + 1)
        z = Ps[i] @ M(Ps[i].T @ r, i + 1); w = L[i].smooth(r - ops[i](z)); return z + w - Ps[i] @ M(Ps[i].T @ ops[i](w), i + 1)
    G = np.stack([A.adj([l[4][:, m] for l in A.loc]) for m in range(A.nt)], 1); out = [[0] * 3, [0] * 3]; end = [0., 0.]; keep = np.zeros((A.n, A.nt)); keep[:] = X
    for m in range(min(3, A.nt)):
        x = np.zeros(A.n); fr = [-l[4][:, m] for l in A.loc]; r = -G[:, m]; N = [[None] * 3, [None] * 3]; best = [1e9, 1e9]
        for it in range(1, mx + 1):
            z = M(r); rn = r @ z; p = z if it == 1 else z + rn / rz * p; rz = rn
            if form == 'tri':
                q = A.field(p); al = rn / (sum(a @ a for a in q) + A.rho * p @ p); x += al * p; fr = [a - al * b for a, b in zip(fr, q)]; r = A.adj(fr) - A.rho * x
            else: y = S @ p; al = rn / (p @ y); x += al * p; r = r - al * y
            d = x - X[:, m]; q = A.field(d); e = np.sqrt(sum(a @ a for a in q) / fs[m]); f = max(abs(sum(a @ l[4][:, c] for a, l in zip(q, A.loc))) / np.sqrt(fs[m] * fs[c]) for c in range(A.nt)); best = [min(best[0], f), min(best[1], e)]
            for i, t in enumerate((1e-3, 1e-6, 1e-8)):
                if N[0][i] is None and f < t: N[0][i] = it
                if N[1][i] is None and e < t: N[1][i] = it
            if N[1][2] == it: keep[:, m] = x
            if N[1][2] and N[0][2]: break
        for c in (0, 1):
            end[c] = max(end[c], best[c])
            for i in range(3): out[c][i] = None if out[c][i] is None or N[c][i] is None else max(out[c][i], N[c][i])
    q = [l[4] + l[3] @ keep[l[2]] for l in A.loc]; E = sum(a.T @ a for a in q); d = np.sqrt(np.outer(fs, fs)); end.append(float(np.abs((E - A.force) / d).max()))      # force read as the energy itself, at the step the field reached 1e-8
    return out, end


def one(a):
    name, g, h, deg, pose, w, nl = a[:7]; g, h, w, nl = float(g), float(h), int(w), int(nl); rho = float(a[7]) if len(a) > 7 else 1e-24; rh = float(a[8]) if len(a) > 8 else 0.; t0 = time.time(); s = zscene(name, g, h, int(deg[1:]), pose, norm=True) if deg[0] == 'z' else flat.scene(name, g, h, deg, pose); r = dict(name=name, g=g, h=h, k='f' + deg, pose=pose, w=w, levels=nl, n=s.n, np=s.np, rho=rho, rh=rh); t1 = time.time()
    L, Ps = ladder_z(s, rho, rh) if deg[0] == 'z' else ladder(s, nl, rho, rh); A = L[0].factor(); X = A.least(); r['F'] = A.force.tolist(); fs = np.diag(A.force); r['ns'] = [l.n for l in L]; r['fill'] = A.fill / A.n
    r['tri_store'] = sum(l[3].shape[1] * (l[3].shape[1] + 1) / 2 for l in A.loc) / A.n; r['mat_store'] = A.mat().nnz / 2 / A.n ; print('direct', round(t1 - t0), round(time.time() - t1), r['ns'], round(r['fill']), flush=True)
    if nl > 1:
        for l in L[:-1]: l.patches(w)
        L[-1].factor(); r['pat_store'] = [l.stored / A.n for l in L[:-1]]; r['coarse_fill'] = L[-1].fill / A.n
        for l in L[:-1]: prep(l)
        for form, cyc in ((('tri', 'gs'), ('mat', 'gs')) if len(a) > 9 and a[9] == 'gs' else (('tri', 'add'), ('tri', 'hyb'), ('mat', 'add'))):
            st, end = pcg(L, Ps, X, fs, form, cyc); r[form + '_' + cyc] = dict(steps=st, end=end); print(form, cyc, st, ['%.1e' % e for e in end], flush=True)
    if len(a) > 9 and a[9] != 'gs':                                  # control: plain diagonal scaling of the raw unknowns, same ridge on the field
        F = s.F; g = s.free < F.nl; q = (s.free - F.nl) // F.nf; C = Lev(s.loc, np.where(g, LIFT, q // F.ny), np.where(g, LIFT, q % F.ny), s.nt, rho); Y = C.factor().least(); st, end = pcg([C], [], Y, fs, 'tri', 'diag', int(a[9])); r['diag'] = dict(steps=st, end=end); print('diag', st, end, flush=True)
    r['t'] = round(time.time() - t0); return r


if __name__ == '__main__':
    fo = open(sys.argv[1], 'a')
    for c in ' '.join(sys.argv[2:]).split('/'):
        print(c, flush=True)
        try: r = one(c.split())
        except Exception: import traceback; r = dict(case=c, error=traceback.format_exc()[-800:]); print(r['error'])
        fo.write(json.dumps(r, default=float) + '\n'); fo.flush()
