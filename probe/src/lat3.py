"""lat3.py: graded cubic lattice over the prisms of solid.py. One leaf for each connected bit of fluid in a cell (split) or one a cell; wet common faces of leaves; bounding boxes. At most one level between neighbours, corners too."""
import numpy as np, scipy.sparse as sp, scipy.sparse.csgraph as cg
import cut3

class Lattice3:
    def __init__(s, sol, org, h0, n, nz, L, want, split=True, periodic=False):
        """n cells a side in the plane, nz upwards (the lattice's period). A closed body of fluid leaves the topmost layer empty"""
        s.sol, s.h0, s.nz, s.split, s.periodic = sol, h0, nz, split, periodic; s.org = np.array(org, float); s.n = [n]; s.N = (n, n, nz); g = s.args = (sol.tv, sol.box, sol.nk, sol.lo, sol.up)
        cells = {(0, i, j, k) for i in range(n) for j in range(n) for k in range(nz)}; todo = sorted(cells)
        while todo:
            new = []
            for c in todo:
                if c in cells and c[0] < L:
                    h = h0 / 2**c[0]
                    if want(c[0], s.org + h * np.array(c[1:]), h): new += s.cut(cells, c)
            todo = new
        s.lv, s.X, s.P, s.vol, s.lo, s.hi, s.full = [], [], [], [], [], [], []; at = {}; s.bits = []; s.cellvol = 0.
        for c in sorted(cells):
            h = h0 / 2**c[0]; x = s.org + h * np.array(c[1:]); P, N, A, B, T, V = cut3.solids(*g, x, h)
            if not len(P): continue
            key = [tuple(t) for t in T.tolist()]; names = sorted(set(key)); num = {t: i for i, t in enumerate(names)}
            if split and len(names) > 1:
                J = [(num[a, b], num[p, q]) for a, b, p, q in cut3.joins(sol.E, sol.Et, sol.nk, sol.lo, sol.up, x, h) if (a, b) in num and (p, q) in num]; J = np.array(J, int).reshape(-1, 2); nb, lab = cg.connected_components(sp.csr_matrix((np.ones(len(J)), J.T), (len(names),) * 2), directed=False)
            else: nb, lab = 1, np.zeros(len(names), int)
            s.bits.append(nb); lb = np.array([lab[num[t]] for t in key]); D = at[c] = {}
            for b in range(nb):
                q = np.flatnonzero(lb == b); e = len(s.lv); s.lv.append(c[0]); s.X.append(c[1:]); s.P.append((P[q], N[q], A[q], B[q], T[q])); s.vol.append(V[q].sum()); s.full.append(nb == 1 and abs(V.sum() - h**3) < 1e-12 * h**3); lo = np.full(3, np.inf); hi = -lo
                for i in q:
                    p = P[i, :N[i]]; lo[:2] = np.minimum(lo[:2], p.min(0)); hi[:2] = np.maximum(hi[:2], p.max(0)); lo[2] = min(lo[2], (A[i, 0] + p @ A[i, 1:]).min()); hi[2] = max(hi[2], (B[i, 0] + p @ B[i, 1:]).max())
                if s.full[-1]: lo, hi = x.copy(), x + h
                s.lo.append(np.maximum(lo, x)); s.hi.append(np.minimum(hi, x + h))
                for t in names:
                    if lab[num[t]] == b: D[t] = e
        s.lv = np.array(s.lv); s.X = np.array(s.X, np.int64); s.vol = np.array(s.vol); s.lo = np.array(s.lo); s.hi = np.array(s.hi); s.full = np.array(s.full); s.bits = np.array(s.bits); s.L = int(s.lv.max()); s.nl = nl = len(s.lv); s.leaf = [(int(k), tuple(map(int, x))) for k, x in zip(s.lv, s.X)]; s.at = at; s.lost = 0.; s.face = []
        for c, D in at.items():                                                # every wet face once, from the finer side
            k = c[0]; h = h0 / 2**k
            for d in range(3):
                for sd in (1, 0):
                    q = list(c[1:]); q[d] += 2 * sd - 1; shift = 0.
                    if d == 2 and periodic:
                        m = nz * 2**k
                        if q[2] == m: q[2] = 0; shift = -nz * h0
                        elif q[2] < 0: q[2] = m - 1; shift = nz * h0
                    F = at.get((k, *q))
                    if F is not None:
                        if sd == 0: continue
                    else:
                        F = at.get((k - 1, *(int(v) >> 1 for v in q))) if k else None
                        if F is None:
                            if any((k + 1, *(2 * q[a] + b[a] for a in range(3))) in at for b in np.ndindex(2, 2, 2)): continue
                    x = s.org + h * np.array(c[1:]); w = s.org[d] + h * (c[1 + d] + sd)
                    if d == 2: P, N, T = cut3.level(*g, w, x[0], x[1], h)
                    else: P, N, T = cut3.side(*g, d, w, x[1 - d], x[2], h)
                    if not len(P): continue
                    if F is None: s.lost = max(s.lost, sum(cut3.area(P[i], N[i]) for i in range(len(P))) / h**2); continue
                    pr = {}
                    for i, t in enumerate(map(tuple, T.tolist())):
                        a, b = D.get(t), F.get(t)
                        if a is None or b is None: s.lost = max(s.lost, cut3.area(P[i], N[i]) / h**2); continue
                        pr.setdefault((a, b), []).append(i)
                    for (a, b), i in pr.items(): ar = sum(cut3.area(P[j], N[j]) for j in i); s.face.append((d, w, a, b, 2 * sd - 1, shift, P[i], N[i], T[i], ar, (x[1 - d] if d < 2 else x[0], x[2] if d < 2 else x[1], h) if abs(ar - h * h) < 1e-12 * h * h else None))
        E = {(min(f[2], f[3]), max(f[2], f[3])) for f in s.face if f[2] != f[3]}; s.edge = np.array(sorted(E)); s.set = cg.connected_components(sp.csr_matrix((np.ones(len(s.edge)), s.edge.T), (nl, nl)), directed=False)[1]
    def cut(s, cells, c):
        k, *I = c; out = []; m = [q * 2**k for q in s.N]
        if k:
            for a in np.ndindex(3, 3, 3):
                q = [I[d] + a[d] - 1 for d in range(3)]
                if s.periodic: q[2] %= m[2]
                if all(0 <= q[d] < m[d] for d in range(3)):
                    q = (k - 1, *(int(v) >> 1 for v in q))
                    if q in cells: out += s.cut(cells, q)
        cells.discard(c); new = [(k + 1, 2 * I[0] + a, 2 * I[1] + b, 2 * I[2] + d) for a in (0, 1) for b in (0, 1) for d in (0, 1)]; cells.update(new); return out + new
    def closure(s, g, w):
        """per leaf: sum of outward areas (3), and the volume by z n_z against the prisms' volume; largest over the leaves, in units of h^2 and h^3"""
        S = np.zeros((s.nl, 3)); V = np.zeros(s.nl)
        for d, c, a, b, sg, sh, P, N, T, ar, full in s.face:
            Q, Y = cut3.pts_flat(P, N, g, w); S[a, d] += sg * Y[:, 2].sum(); S[b, d] -= sg * Y[:, 2].sum()
            if d == 2: V[a] += sg * c * Y[:, 2].sum(); V[b] -= sg * (c + sh) * Y[:, 2].sum()
        for e, f, Q, Y, tag in s.wallpts(g, w): S[e] += Y.sum(0); V[e] += (Q[:, 2] * Y[:, 2]).sum()
        h = s.h0 / 2.**s.lv; return float((abs(S).max(1) / h**2).max()), float((abs(V - s.vol) / h**3).max())
    def wallpts(s, g, w):
        """leaf, None, points, area vectors (out of the fluid), tag"""
        o = s.sol
        for c, D in s.at.items():
            h = s.h0 / 2**c[0]; x = s.org + h * np.array(c[1:]); P, N, T = cut3.walls(*s.args, o.tl, o.tu, o.wall, x, h); by = {}
            for i, (t, k, tag) in enumerate(T.tolist()):
                e = D.get((t, k))
                if e is None: s.lost = max(s.lost, 1e-30); continue
                by.setdefault((e, tag), []).append(i)
            for (e, tag), i in by.items(): Q, Y = cut3.pts_flat(P[i], N[i], g, w); yield e, None, Q, Y, tag

def dist_box(d, h): return np.maximum(d - h * np.sqrt(3) / 2, 0)
def helix_want(sol, c):
    """a cell is cut while its side is over the least of: sr + beta (distance to the rim), sf + beta (to the fin's faces), sc + beta (to the rod)"""
    from scipy.spatial import cKDTree
    ax, ay, _ = sol.mid; rc, r0, r1 = sol.rod; a = np.arange(0, 2 * np.pi + .004, .008); z = sol.zmid(a); t = c['tz'] / 2; R = np.concatenate([np.column_stack([ax + c['rf'] * np.cos(a), ay + c['rf'] * np.sin(a), z + q]) for q in (-t, 0, t)]); r = np.linspace(rc, c['rf'], int((c['rf'] - rc) / .015) + 2); A, B = np.meshgrid(a[::2], r, indexing='ij'); A, B = A.ravel(), B.ravel(); F = np.concatenate([np.column_stack([ax + B * np.cos(A), ay + B * np.sin(A), sol.zmid(A) + q]) for q in (-t, t)]); kr, kf = cKDTree(R), cKDTree(F)
    def want(k, x, h):
        y = x + h / 2; q = np.hypot(y[0] - ax, y[1] - ay)
        if q - h * .7072 > 1 or y[2] - h / 2 > sol.zr[1] or y[2] + h / 2 < sol.zr[0]: return False
        dz = max(r0 - y[2], y[2] - r1); dr = q - rc; dd = max(dz, dr) if max(dz, dr) < 0 else np.hypot(max(dz, 0), max(dr, 0))
        lam = c['sc'] + c['beta'] * dist_box(abs(dd), h)
        if sol.fin: lam = min(lam, c['sr'] + c['beta'] * dist_box(kr.query(y)[0], h), c['sf'] + c['beta'] * dist_box(kf.query(y)[0], h))
        return h > lam * (1 + 1e-9)
    return want
