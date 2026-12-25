"""2-D model of a wall just off a lattice line: Stokes, Q2 lattice functions times a wall weight,
three volume rows a cell (1, x, y) written by parts, in-rows solver with merges, patches and a symmetric cycle.
Own code. numpy only, dense."""
import numpy as np
from numpy.polynomial.legendre import leggauss

def gl(n, a, b):
    x, w = leggauss(n); return 0.5 * (a + b) + 0.5 * (b - a) * x, 0.5 * (b - a) * w

class Geo:
    """box: x in [xl, xr], y from the lower wall yb(x) = -e + sig (x - xl) to yt. Lattice lines at the integers."""
    def __init__(s, nx=8, ny=3, e=1e-3, sig=0.0, xl=0.37, xr=None, yt=None, half=None):
        s.nx, s.ny, s.e, s.sig, s.xl = nx, ny, float(e), float(sig), xl
        s.xr = nx - 1 + 0.21 if xr is None else xr; s.yt = ny - 1 + 0.63 if yt is None else yt
        s.half = half   # if set: the wall is at -e only for x < half, and at -0.37 - e beyond (a layer of part length)
    def yb(s, x):
        y = -s.e + s.sig * (np.asarray(x, float) - s.xl)
        if s.half is not None: y = np.where(np.asarray(x) < s.half, y, y - 0.37)
        return y
    def w(s, x, y):
        """weight and its gradient"""
        c = np.sqrt(1 + s.sig ** 2); sb = (y - s.yb(x)) / c; st = s.yt - y; sl = x - s.xl; sr = s.xr - x
        Phi = 1 / sb + 1 / st + 1 / sl + 1 / sr
        Px = -(-s.sig / c) / sb ** 2 - 1 / sl ** 2 + 1 / sr ** 2
        Py = -(1 / c) / sb ** 2 + 1 / st ** 2
        w = 1 / (1 + Phi); return w, -w * w * Px, -w * w * Py

def N1(t):  return np.stack([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)])
def dN1(t): return np.stack([4 * t - 3, 4 - 8 * t, 4 * t - 1])

class Model:
    def __init__(s, g, ng=6, nq=8, scaled=False):
        s.g, s.ng, s.nq, s.scaled = g, ng, nq, scaled
        s.cells = []; s.pts = {}
        j0 = int(np.floor(min(g.yb(g.xl), g.yb(g.xr)) - (0.38 if g.half is not None else 0)))
        for j in range(j0, g.ny):
            for i in range(g.nx):
                p = s.vol(i, j)
                if p is not None: s.cells.append((i, j)); s.pts[(i, j)] = p
        s.cid = {c: k for k, c in enumerate(s.cells)}
        s.assemble()
    def xbreaks(s, a, b, lines):
        g = s.g; br = [a, b]
        if g.half is not None and a < g.half < b: br.append(g.half)
        if g.sig != 0:
            for yl in lines:
                for sh in ((0.0,) if g.half is None else (0.0, 0.37)):
                    xc = g.xl + (yl + g.e + sh) / g.sig
                    if a < xc < b: br.append(xc)
        return sorted(br)
    def vol(s, i, j):
        g = s.g; a, b = max(i, g.xl), min(i + 1, g.xr)
        if b <= a: return None
        X, Y, W = [], [], []
        br = s.xbreaks(a, b, (j, j + 1))
        for u, v in zip(br[:-1], br[1:]):
            xs, ws = gl(s.ng, u, v)
            for x, wx in zip(xs, ws):
                lo, hi = max(j, float(g.yb(x))), min(j + 1, g.yt)
                if hi <= lo: continue
                ys, wy = gl(s.ng, lo, hi); X += [x] * s.ng; Y += list(ys); W += list(wx * wy)
        if not X: return None
        return np.array(X), np.array(Y), np.array(W)
    def face(s, kind, i, j):
        """wet part of a face: kind 'v' the line x = i, y in [j, j+1]; 'h' the line y = j, x in [i, i+1]. Points and weights, one rule for both sides."""
        g = s.g
        if kind == 'v':
            if not (g.xl < i < g.xr): return None
            lo = max(j, float(g.yb(i - 1e-300 if g.half is None else i))); hi = min(j + 1, g.yt)
            if g.half is not None and i == g.half: lo = max(j, float(-g.e + g.sig * (i - g.xl)))
            if hi <= lo: return None
            ys, wy = gl(s.nq, lo, hi); return np.full(s.nq, float(i)), ys, wy
        if not (j < g.yt): return None
        a, b = max(i, g.xl), min(i + 1, g.xr)
        if b <= a: return None
        br = s.xbreaks(a, b, (j,)); X, W = [], []
        for u, v in zip(br[:-1], br[1:]):
            if float(g.yb(0.5 * (u + v))) < j:
                xs, ws = gl(s.nq, u, v); X += list(xs); W += list(ws)
        if not X: return None
        return np.array(X), np.full(len(X), float(j)), np.array(W)
    def shapes(s, i, j, x, y):
        """the 9 scalar functions w * phi of cell (i, j) at points, with gradients. Order: node (a, b), a along x, index 3 b + a"""
        g = s.g; tx, ty = x - i, y - j; Nx, dNx = N1(tx), dN1(tx); Ny, dNy = N1(ty), dN1(ty)
        if s.scaled and j == -1:
            e = g.e; tau = (1 - ty) / e      # layer functions tau / e and (tau / e)^2 in place of the two lower lattice functions: the same span
            Ny = np.stack([tau * tau, tau, Ny[2]]); dNy = np.stack([-2 * tau / e, -np.ones_like(tau) / e, dNy[2]])
        w, wx, wy = g.w(x, y)
        ph = np.stack([Nx[a] * Ny[b] for b in range(3) for a in range(3)]); px = np.stack([dNx[a] * Ny[b] for b in range(3) for a in range(3)]); py = np.stack([Nx[a] * dNy[b] for b in range(3) for a in range(3)])
        return w * ph, wx * ph + w * px, wy * ph + w * py
    def assemble(s):
        g = s.g; nodes = {}
        def nid(I, J, c): return nodes.setdefault((I, J, c), len(nodes))
        Drows = []; s.blk = []; r0 = 0; Brows = []
        for (i, j) in s.cells:
            x, y, W = s.pts[(i, j)]; f, fx, fy = s.shapes(i, j, x, y); sq = np.sqrt(W)
            ix = [nid(2 * i + a, 2 * j + b, 0) for b in range(3) for a in range(3)]; iy = [nid(2 * i + a, 2 * j + b, 1) for b in range(3) for a in range(3)]
            n = len(x); blkD = []
            for k in range(9):
                blkD.append((ix[k], np.concatenate([np.sqrt(2) * sq * fx[k], np.zeros(n), sq * fy[k]])))
                blkD.append((iy[k], np.concatenate([np.zeros(n), np.sqrt(2) * sq * fy[k], sq * fx[k]])))
            Drows.append((r0, 3 * n, blkD)); s.blk.append(np.arange(r0, r0 + 3 * n)); r0 += 3 * n
            # rows 1, x, y by parts
            ax, bx, ay, by = x.min(), x.max(), y.min(), y.max(); lx, ly = max(bx - ax, 1e-300), max(by - ay, 1e-300)
            vol = W.sum(); mx, my = (W * (x - ax)).sum() / vol / lx, (W * (y - ay)).sum() / vol / ly
            q = [lambda X, Y: np.ones_like(X), lambda X, Y: (X - ax) / lx - mx, lambda X, Y: (Y - ay) / ly - my]
            rows = [dict() for _ in range(3)]
            for kind, fi, fj, sg, comp in (('v', i, j, -1, 0), ('v', i + 1, j, 1, 0), ('h', i, j, -1, 1), ('h', i, j + 1, 1, 1)):
                F = s.face(kind, fi, fj)
                if F is None: continue
                X, Y, Wf = F; ff = s.shapes(i, j, X, Y)[0]; idx = ix if comp == 0 else iy
                for k in range(9):
                    for m in range(3):
                        v = sg * (Wf * q[m](X, Y) * ff[k]).sum()
                        if v != 0.0: rows[m][idx[k]] = rows[m].get(idx[k], 0.0) + v
            for k in range(9):
                rows[1][ix[k]] = rows[1].get(ix[k], 0.0) - (W * f[k]).sum() / lx
                rows[2][iy[k]] = rows[2].get(iy[k], 0.0) - (W * f[k]).sum() / ly
            Brows.append(rows)
        nn = len(nodes); D = np.zeros((r0, nn))
        for (a, m, blk) in Drows:
            for (col, v) in blk: D[a:a + m, col] += v
        B = np.zeros((3 * len(s.cells), nn))
        for c, rows in enumerate(Brows):
            for m in range(3):
                for col, v in rows[m].items(): B[3 * c + m, col] = v
        keep = np.where((D * D).sum(0) > 0)[0]
        s.nodes = [None] * nn
        for k, v in nodes.items(): s.nodes[v] = k
        s.nodes = [s.nodes[k] for k in keep]; s.D = D[:, keep]; B = B[:, keep]
        s.dropB = abs(np.delete(np.zeros(nn) + abs(np.concatenate([B, np.zeros((1, len(keep)))])).max() * 0, [])).sum()
        diag = (s.D * s.D).sum(0); sc = 1 / np.sqrt((B * B / diag).sum(1)); s.B = B * sc[:, None]; s.rsc = sc
        # joined cells: a wet face between them
        s.adj = {c: set() for c in range(len(s.cells))}
        for c, (i, j) in enumerate(s.cells):
            for kind, fi, fj, o in (('v', i + 1, j, (i + 1, j)), ('h', i, j + 1, (i, j + 1))):
                if o in s.cid and s.face(kind, fi, fj) is not None: s.adj[c].add(s.cid[o]); s.adj[s.cid[o]].add(c)

# ---------------------------------------------------------------- solver
def local(A, G, Q, kcut=1e-10, rcut=1e-10):
    """A: root rows on the functions C (dense); G: rows on C; Q: orthonormal rows. Returns kernel Y, restoring map T, counts."""
    n = A.shape[1]
    if A.shape[0] < n: A = np.vstack([A, np.zeros((n - A.shape[0], n))])
    c = 1 / np.sqrt((A * A).sum(0)); Ra = np.linalg.qr(A * c, mode='r'); Ua, sa, Va = np.linalg.svd(Ra)
    k = int((sa > kcut * sa[0]).sum()); Fk = c[:, None] * (Va[:k].T / sa[:k])
    if G.shape[0] == 0 or Q.shape[0] == 0: return Fk, np.zeros((n, G.shape[0])), dict(cut=n - k, rk=0, smin=sa[k - 1] / sa[0], rmin=1.0)
    Mr = Q @ G @ Fk; U, sv, Vt = np.linalg.svd(Mr); rk = int((sv > rcut * sv[0]).sum())
    Y = Fk @ Vt[rk:].T; T = Fk @ (Vt[:rk].T / sv[:rk]) @ U[:, :rk].T @ Q
    return Y, T, dict(cut=n - k, rk=rk, smin=sa[k - 1] / sa[0], rmin=sv[rk - 1] / sv[0] if rk else 1.0, short=Q.shape[0] - rk)

def closing(rows, mean, wt, radj):
    """closing sums of a list of rows: one unit vector a joined set of mean rows (graph edges inside the list only)"""
    pos = {r: k for k, r in enumerate(rows)}; mr = [r for r in rows if mean[r]]; seen = set(); out = []
    for r in mr:
        if r in seen: continue
        comp = [r]; seen.add(r); st = [r]
        while st:
            a = st.pop()
            for b in radj[a]:
                if b in pos and b not in seen: seen.add(b); comp.append(b); st.append(b)
        t = np.zeros(len(rows))
        for a in comp: t[pos[a]] = np.sqrt(wt[a])
        out.append((t / np.linalg.norm(t), comp))
    return out
def complement(ts, m):
    if not ts: return np.eye(m)
    t = np.array(ts); return np.linalg.svd(t)[2][len(ts):]

class Level:
    """D root (rows x functions), blk[c] root rows of cell c, G rows, crow[c] rows of cell c, mean/wt per row, radj graph on mean rows,
    cells (i, j) at spacing sp, fn (I, J, comp) in half-cells of this spacing"""
    pass

def leaf_level(m):
    L = Level(); L.D, L.G, L.blk, L.cells, L.sp, L.fn = m.D, m.B, m.blk, list(m.cells), 1, list(m.nodes)
    L.crow = [[3 * c, 3 * c + 1, 3 * c + 2] for c in range(len(m.cells))]
    L.mean = np.zeros(m.B.shape[0], bool); L.mean[0::3] = True; L.wt = 1 / m.rsc ** 2
    L.radj = {3 * c: {3 * d for d in m.adj[c]} for c in range(len(m.cells))}
    return L

def supports(L):
    """cells where each function's root has entries"""
    S = [set() for _ in L.fn]
    for c, b in enumerate(L.blk):
        for f in np.where((L.D[b] != 0).any(0))[0]: S[f].add(c)
    return [frozenset(x) for x in S]

def patches(L, kcut, rcut, groups=None, stat=None):
    S = supports(L); L.S = S
    if groups is None:
        ds = sorted(set(S), key=lambda x: (-len(x), sorted(x))); groups = []
        for x in ds:
            if not any(x <= y for y in groups): groups.append(x)
        groups = sorted(groups, key=lambda x: sorted(x))
    out = []
    for gcells in groups:
        C = np.array([f for f in range(len(S)) if S[f] and S[f] <= gcells], int)
        if len(C) == 0: continue
        rows = [r for c in sorted(gcells) for r in L.crow[c]]; rr = np.concatenate([L.blk[c] for c in sorted(gcells)])
        ts = [t for t, _ in closing(rows, L.mean, L.wt, L.radj)]; Q = complement(ts, len(rows))
        Y, T, info = local(L.D[np.ix_(rr, C)], L.G[np.ix_(rows, C)], Q, kcut, rcut)
        if stat is not None: stat.append(info)
        if Y.shape[1]: out.append((C, Y))
    return out

def merge(L, jal=0, ial=0, kcut=1e-10, rcut=1e-10, stat=None, home=None):
    """the next coarser level: cells 2 x 2, aligned so that cell index (i - ial) // 2, (j - jal) // 2"""
    S = supports(L); par = {}
    for c, (i, j) in enumerate(L.cells):
        if home is not None: i, j = home[c]      # the cell is counted with this cell's block
        par.setdefault(((i - ial) // 2, (j - jal) // 2), []).append(c)
    pc = sorted(par); nf = len(L.fn)
    # plain transfer: coarse lattice functions in this level's functions (Q2 interpolation, per component)
    fid = {f: k for k, f in enumerate(L.fn)}; cf = {}; cols = []
    def w1(o):   # weights of a fine half-step position o (in fine half-cells, relative to the coarse cell's start, 0..4) on the 3 coarse nodes
        return N1(np.array(o / 4.0))
    ent = {}
    for (ci, cj) in pc:
        for (I, J, comp), k in fid.items(): pass
        break
    for (I, J, comp), k in fid.items():
        # fine node position in fine half-cells; the coarse cell(s) holding it: use the one with floor
        px, py = I - 2 * ial, J - 2 * jal          # relative to the coarse origin, in fine half-cells; a coarse cell spans 4
        cx, cy = px // 4, py // 4; ox, oy = px - 4 * cx, py - 4 * cy
        wx, wy = w1(ox), w1(oy)
        for a in range(3):
            for b in range(3):
                v = wx[a] * wy[b]
                if v != 0.0:
                    key = (2 * cx + a, 2 * cy + b, comp); ent.setdefault(key, {})[k] = v
    ckeys = sorted(ent); E = np.zeros((nf, len(ckeys)))
    for q, key in enumerate(ckeys):
        for k, v in ent[key].items(): E[k, q] = v
    nr = L.G.shape[0]; Tt = np.zeros((nf, nr)); Rrows = []; cmean = []; cwt = []; ccrow = []; cblk = []; ccells = []; rowof = {}
    for key in pc:
        ch = par[key]; rows = [r for c in ch for r in L.crow[c]]; cl = closing(rows, L.mean, L.wt, L.radj)
        ccells.append(key); cblk.append(np.concatenate([L.blk[c] for c in ch])); mine = []
        if len(ch) == 1 and len(rows) == len(L.crow[ch[0]]) and True and len(ch) == 1 and not True: pass
        ts = [t for t, _ in cl]; Q = complement(ts, len(rows))
        if len(rows) > len(ts):
            C = np.array([f for f in range(nf) if S[f] and S[f] <= set(ch)], int)
            if len(C):
                rr = np.concatenate([L.blk[c] for c in ch]); Y, T, info = local(L.D[np.ix_(rr, C)], L.G[np.ix_(rows, C)], Q, kcut, rcut)
                if stat is not None: stat.append(info)
                Tt[np.ix_(C, rows)] = T
            elif stat is not None: stat.append(dict(short=len(rows) - len(ts), cut=0, rk=0, smin=1, rmin=1))
        for t, comp in cl:
            v = np.zeros(nr); v[rows] = t; rowof[len(Rrows)] = comp; mine.append(len(Rrows)); Rrows.append(v); cmean.append(True); cwt.append(sum(L.wt[a] for a in comp))
        ccrow.append(mine)
    R = np.array(Rrows); P = E - Tt @ (L.G @ E)
    Dc = L.D @ P; keep = np.where((abs(Dc) > 0).any(0))[0]
    # drop functions whose root is zero to rounding relative to the plain function's
    nrm = np.sqrt((Dc * Dc).sum(0)); keep = np.where(nrm > 0)[0]
    N = Level(); N.D = Dc[:, keep]; N.P = P[:, keep]; N.G = R @ L.G @ N.P; N.R = R; N.Tt = Tt; N.blk = cblk; N.cells = ccells; N.sp = 2 * L.sp
    N.fn = [ckeys[k] for k in keep]; N.crow = ccrow; N.mean = np.array(cmean, bool); N.wt = np.array(cwt)
    fr = {}
    for q, comp in rowof.items():
        for a in comp: fr[a] = q
    N.radj = {q: set() for q in rowof}
    for a, q in fr.items():
        for b in L.radj[a]:
            if fr[b] != q: N.radj[q].add(fr[b])
    return N

class Solver:
    def __init__(s, m, nlev=None, jal=0, kcut=1e-10, rcut=1e-10, groups=None, lastcut=1e-10):
        s.m = m; s.lv = [leaf_level(m)]; s.stat = dict(merge=[], patch=[])
        n = max(m.g.nx, m.g.ny + 1); k = 0
        while (nlev is None and n > 2) or (nlev is not None and k < nlev - 1):
            s.lv.append(merge(s.lv[-1], jal=(jal if k == 0 else 0), kcut=kcut, rcut=rcut, stat=s.stat['merge'])); n = (n + 1) // 2; k += 1
        s.pat = []
        for q, L in enumerate(s.lv[:-1]):
            s.pat.append(patches(L, kcut, rcut, groups=(groups if q == 0 else None), stat=s.stat['patch']))
        L = s.lv[-1]; rows = list(range(L.G.shape[0])); ts = [t for t, _ in closing(rows, L.mean, L.wt, L.radj)]; Q = complement(ts, len(rows))
        Y, T, info = local(L.D, L.G, Q, lastcut, rcut); s.Ylast = Y; s.T0 = T; s.stat['last'] = info
        s.K = [L.D.T @ L.D for L in s.lv]
    def cycle(s, b, q=0):
        if q == len(s.lv) - 1: return s.Ylast @ (s.Ylast.T @ b)
        K = s.K[q]; x = np.zeros_like(b); r = b.copy()
        for C, Y in s.pat[q]:
            d = Y @ (Y.T @ r[C]); x[C] += d; r -= K[:, C] @ d
        P = s.lv[q + 1].P; d = P @ s.cycle(P.T @ r, q + 1); x += d; r -= K @ d
        for C, Y in reversed(s.pat[q]):
            d = Y @ (Y.T @ r[C]); x[C] += d; r -= K[:, C] @ d
        return x

def kernel(m):
    """K-orthonormal basis of the functions with every row zero (exact, dense)"""
    D, B = m.D, m.B; c = 1 / np.sqrt((D * D).sum(0)); R = np.linalg.qr(D * c, mode='r'); Ri = c[:, None] * np.linalg.inv(R)   # K-orthonormal: D Ri has orthonormal columns
    U, sv, Vt = np.linalg.svd(B @ Ri); rk = int((sv > 1e-11 * sv[0]).sum()); return Ri @ Vt[rk:].T, sv, rk

def spectrum(m, sv):
    Z, svB, rk = kernel(m); K = m.D.T @ m.D; X = sv.cycle(K @ Z); M = Z.T @ K @ X; asym = abs(M - M.T).max(); lam, V = np.linalg.eigh(0.5 * (M + M.T))
    return lam, Z @ V, dict(asym=asym, nker=Z.shape[1], rowrank=rk, rowsX=abs(m.B @ X).max(), svBmin=svB[rk - 1] / svB[0])

def cgsteps(lam, tol=1e-8):
    k = lam[-1] / lam[0]; return int(np.ceil(0.5 * np.sqrt(k) * np.log(2 / tol)))

# ---------------------------------------------------------------- variants of the solver (cures tried)
class Hier:
    """one tree of merges over the leaf level, with its own patches on the coarser levels"""
    def __init__(s, L0, n, jal=0, ial=0, kcut=1e-10, rcut=1e-10, nlev=None, extra=None, home=None):
        s.lv = [L0]; s.stat = dict(merge=[], patch=[]); k = 0
        while (nlev is None and n > 2) or (nlev is not None and k < nlev - 1):
            N = merge(s.lv[-1], jal=(jal if k == 0 else 0), ial=(ial if k == 0 else 0), kcut=kcut, rcut=rcut, stat=s.stat['merge'], home=(home if k == 0 else None))
            if k == 0 and extra is not None:      # extra coarse functions (columns in leaf functions), no row correction: they must lie in the rows already, or be put there by the caller
                N.P = np.hstack([N.P, extra]); N.D = np.hstack([N.D, L0.D @ extra]); N.G = N.R @ L0.G @ N.P; N.fn = N.fn + [('x', q, 0) for q in range(extra.shape[1])]
            s.lv.append(N); n = (n + 1) // 2; k += 1
        s.pat = [None] + [patches(L, kcut, rcut, stat=s.stat['patch']) for L in s.lv[1:-1]]
        L = s.lv[-1]; rows = list(range(L.G.shape[0])); ts = [t for t, _ in closing(rows, L.mean, L.wt, L.radj)]; Q = complement(ts, len(rows))
        s.Ylast, s.T0, s.last = local(L.D, L.G, Q, kcut, rcut); s.K = [None] + [L.D.T @ L.D for L in s.lv[1:]]
    def cyc(s, b, q=1):
        if q == len(s.lv) - 1: return s.Ylast @ (s.Ylast.T @ b)
        K = s.K[q]; x = np.zeros_like(b); r = b.copy()
        for C, Y in s.pat[q]:
            d = Y @ (Y.T @ r[C]); x[C] += d; r -= K[:, C] @ d
        P = s.lv[q + 1].P; d = P @ s.cyc(P.T @ r, q + 1); x += d; r -= K @ d
        for C, Y in reversed(s.pat[q]):
            d = Y @ (Y.T @ r[C]); x[C] += d; r -= K[:, C] @ d
        return x

class Solver2:
    """leaf patches, then one or more trees in turn (symmetric order)"""
    def __init__(s, m, aligns=((0, 0),), kcut=1e-10, rcut=1e-10, groups=None, nlev=None, extra=None, home=None):
        s.m = m; L0 = leaf_level(m); s.L0 = L0; s.stat = dict(patch=[]); s.pat = patches(L0, kcut, rcut, groups=groups, stat=s.stat['patch'])
        n = max(m.g.nx, m.g.ny + 1); s.h = [Hier(L0, n, jal=ja, ial=ia, kcut=kcut, rcut=rcut, nlev=nlev, extra=extra, home=home) for (ia, ja) in aligns]; s.K = L0.D.T @ L0.D
    def cycle(s, b):
        K = s.K; x = np.zeros_like(b); r = b.copy()
        def sm(order):
            nonlocal x, r
            for C, Y in order:
                d = Y @ (Y.T @ r[C]); x[C] += d; r -= K[:, C] @ d
        sm(s.pat)
        for h in s.h + s.h[-2::-1]:
            P = h.lv[1].P; d = P @ h.cyc(P.T @ r); x += d; r -= K @ d
        sm(reversed(s.pat)); return x

def homes(m):
    """one rule for every cell the wall cuts: it is counted with the cell across its largest wet face (a comparison; a whole cell stays)"""
    out = []
    for (i, j) in m.cells:
        x, y, W = m.pts[(i, j)]; best = (i, j)
        full = (i >= m.g.xl and i + 1 <= m.g.xr and j + 1 <= m.g.yt and float(np.min(m.g.yb(np.array([i, i + 1.0])))) >= -1e300 and float(np.max(m.g.yb(np.array([i + 1e-12, i + 1 - 1e-12])))) <= j)
        if not full:
            cand = []
            for kind, fi, fj, o in (('v', i, j, (i - 1, j)), ('v', i + 1, j, (i + 1, j)), ('h', i, j, (i, j - 1)), ('h', i, j + 1, (i, j + 1))):
                F = m.face(kind, fi, fj)
                if F is not None and o in m.cid: cand.append((F[2].sum(), o))
            if cand: best = max(cand)[1]
        out.append(best)
    return out
