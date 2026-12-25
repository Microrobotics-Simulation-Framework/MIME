"""Limit count on a plane with a change of level.  Faces: coarse (4 x 4 units) for x in [0, X0), fine (2 x 2) for x in
[X0, LX); periodic in both.  Continuous Q2 trace; fine nodes on the two interface lines that are no coarse nodes hang
(weights 3/8, 3/4, -1/8).  Each face asks: mean, x-moment, y-moment zero.  N0 = traces meeting all.
Which subspaces hold N0: stars (maximal supports), chains of edge-middle functions along lattice lines of one level."""
import numpy as np, sys, itertools
def null(A, tol=1e-9):
    if A.shape[0] == 0: return np.eye(A.shape[1])
    u, s, vt = np.linalg.svd(A); r = (s > tol * s.max()).sum() if s.size and s.max() > 0 else 0; return vt[r:].T
def rank(A, tol=1e-9):
    if A.size == 0: return 0
    s = np.linalg.svd(A, compute_uv=False); return int((s > tol * s.max()).sum()) if s.max() > 0 else 0
X0, LX, LY = 8, 16, int(sys.argv[1]) if len(sys.argv) > 1 else 8
w = np.array([1, 4, 1]) / 6.0; xm = np.array([-1, 0, 1]) / 12.0
free = {}                                     # (x, y) -> index
def add(x, y):
    k = (x % LX, y % LY)
    if k not in free: free[k] = len(free)
for x in range(0, X0 + 1, 2):
    for y in range(0, LY, 2): add(x, y)
for y in range(0, LY, 2): add(LX, y)          # = x 0, already there
for x in range(X0 + 1, LX):
    for y in range(LY): add(x, y)
N = len(free)
def val(x, y):
    """value at lattice point (x, y) as a combination of free unknowns"""
    v = np.zeros(N); x %= LX; y %= LY
    if (x, y) in free: v[free[(x, y)]] = 1; return v
    assert x in (X0, 0) and y % 2 == 1                      # hanging on an interface line
    m = y // 4 * 4; wts = (3 / 8, 3 / 4, -1 / 8) if y - m == 1 else (-1 / 8, 3 / 4, 3 / 8)
    for q, c in zip((m, m + 2, m + 4), wts): v[free[(x, q % LY)]] += c
    return v
faces = [('c', x, y, 4) for x in range(0, X0, 4) for y in range(0, LY, 4)] + [('f', x, y, 2) for x in range(X0, LX, 2) for y in range(0, LY, 2)]
rows = []; frow = []
for (lv, x, y, h) in faces:
    V = np.array([[val(x + a * h // 2, y + b * h // 2) for b in range(3)] for a in range(3)])      # 3 x 3 x N
    k0 = len(rows)
    for cx, cy in ((w, w), (xm, w), (w, xm)): rows.append(np.einsum('a,b,abn->n', cx, cy, V))
    frow.append(list(range(k0, k0 + 3)))
C = np.array(rows); N0 = null(C); print('unknowns', N, 'faces', len(faces), 'rows', len(C), 'rank', rank(C), 'dim N0', N0.shape[1])
supp = [frozenset(f for f in range(len(faces)) if np.abs(C[frow[f]][:, k]).sum() > 0 or any(abs(val(faces[f][1] + a * faces[f][3] // 2, faces[f][2] + b * faces[f][3] // 2)[k]) > 0 for a in range(3) for b in range(3))) for k in range(N)]
mx = [s for s in set(supp) if not any(s < t for t in set(supp))]
def inside(V_list):
    return np.hstack(V_list) if V_list else np.zeros((N, 0))
def held(spaces):
    """dimension of the sum of the parts of N0 inside each subspace (given as column bases)"""
    out = []
    for S in spaces:
        Z = null(C @ S); out.append(S @ Z)
    return inside(out)
stars = []
for s in mx:
    fr = [k for k in range(N) if supp[k] <= s]; E = np.zeros((N, len(fr))); E[fr, range(len(fr))] = 1; stars.append(E)
Hs = held(stars); print('stars (maximal supports: %d) hold' % len(mx), rank(Hs), 'missing', N0.shape[1] - rank(Hs))
# chain functions: an edge-middle node of its level + the centres of the same-level faces beside it, scaled to zero mean
def centre(fi): lv, x, y, h = faces[fi]; return free[((x + h // 2) % LX, (y + h // 2) % LY)]
def chains(strict):
    """strict: only edges with a same-level face on BOTH sides; else also interface edges (with the faces they have)"""
    out = []
    for lv, h, xs in (('c', 4, range(0, X0 + 1, 4)), ('f', 2, range(X0, LX + 1, 2))):
        ys = range(0, LY, h)
        # edges along y at x = const, chained along x (fixed row y); and edges along x at y = const, chained along y (fixed column)
        for y in ys:
            fns = []
            for x in xs:
                k = ((x) % LX, (y + h // 2) % LY)
                if k not in free: continue
                v = np.zeros(N); v[free[k]] = 1; sides = [fi for fi, f in enumerate(faces) if f[0] == lv and f[2] == y and f[1] % LX in ((x - h) % LX, x % LX) and ((f[1] == x - h and x - h >= (0 if lv == 'c' else X0)) or (f[1] == x and x < (X0 if lv == 'c' else LX)))]
                if strict and len(sides) < 2: continue
                for fi in sides: v[centre(fi)] = -(C[frow[fi][0]] @ v) / C[frow[fi][0], centre(fi)]
                fns.append(v)
            if fns: out.append(np.array(fns).T)
        for x in (range(0, X0, 4) if lv == 'c' else range(X0, LX, 2)):
            fns = []
            for y in ys:
                k = ((x + h // 2) % LX, y % LY); v = np.zeros(N); v[free[k]] = 1
                for fi, f in enumerate(faces):
                    if f[0] == lv and f[1] == x and f[2] in ((y - h) % LY, y % LY): v[centre(fi)] = -(C[frow[fi][0]] @ v) / C[frow[fi][0], centre(fi)]
                fns.append(v)
            out.append(np.array(fns).T)
    return out
for strict in (True, False):
    ch = chains(strict); H = np.hstack([Hs, held(ch)]); r = rank(H)
    print('stars + leaf-level chains (%s): %d chains, hold %d, missing %d' % ('edges with same-level faces on both sides' if strict else 'interface edges too', len(ch), r, N0.shape[1] - r))
    if not strict:
        # the missing patterns: part of N0 orthogonal to what is held
        Q, _ = np.linalg.qr(H[:, :]) if H.shape[1] else (np.zeros((N, 0)), None)
        u, sv, vt = np.linalg.svd(H, full_matrices=False); Hb = u[:, sv > 1e-9 * sv[0]]
        Mi = N0 - Hb @ (Hb.T @ N0); u2, s2, _ = np.linalg.svd(Mi, full_matrices=False); miss = u2[:, s2 > 1e-7]
        inv = {v: k for k, v in free.items()}
        for q in range(miss.shape[1]):
            m = miss[:, q]; big = np.argsort(-abs(m))[:14]
            xs_ = sorted({inv[k][0] for k in range(N) if abs(m[k]) > 0.05 * abs(m).max()}); ys_ = sorted({inv[k][1] for k in range(N) if abs(m[k]) > 0.05 * abs(m).max()})
            print('  missing pattern %d: x from %d to %d (%d values), y values %s' % (q, xs_[0], xs_[-1], len(xs_), ys_))
# candidate rules that could add them
def with_extra(extra, label):
    H = np.hstack([Hs, held(chains(False)), held(extra)]); r = rank(H); print('  + %s: hold %d, missing %d' % (label, r, N0.shape[1] - r))
# (A) one chain a lattice line of the COARSE level across the whole plane, its functions being every unknown on that line and in the cells beside it
rowsA = []
for y in range(0, LY, 4):
    fr = [k for (x, yy), k in free.items() if y < yy < y + 4]; E = np.zeros((N, len(fr))); E[fr, range(len(fr))] = 1; rowsA.append(E)
with_extra(rowsA, 'rows of the coarse level, one coarse cell wide, across both levels (all inside unknowns)')
rowsB = []
for y in range(0, LY, 2):
    fr = [k for (x, yy), k in free.items() if y < yy < y + 2 and x > X0]; E = np.zeros((N, len(fr))); E[fr, range(len(fr))] = 1; rowsB.append(E)
with_extra(rowsB, 'rows of the fine level inside the fine region only')
