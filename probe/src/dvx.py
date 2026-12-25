# 2-D multilevel model (see dv.py) with an optional extra function on every wet face.
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, sys, json, time
from collections import defaultdict
from numpy.polynomial.legendre import leggauss

NX = NY = 4
XEVEN = False   # control: the extra function is even along the face
XF = False      # one extra function a wet face: normal component, cubic and odd along the face
NOROW = False   # diagnostic: cut leaves keep only their mean row
H0 = 1.0


def g01(n):
    x, w = leggauss(n)
    return (x + 1) / 2, w / 2


def shp(t):
    t = np.asarray(t, float)
    N = np.stack([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)], -1)
    dN = np.stack([-3 + 4 * t, 4 - 8 * t, 4 * t - 1], -1)
    return N, dN


class Geo:
    # wall: dry below yw. bodies: rectangles (x0, x1, y0, y1). yw is the film's lower face, g its gap.
    def __init__(s, wall=True, body=True, yw=0.618, g=0.1, t=0.1, xb=(1.3141, 2.6841), wlen=H0, twoplates=False):
        s.wall, s.body, s.yw, s.g, s.t, s.xb = wall, body, yw, g, t, xb
        s.yb = (yw + g, yw + g + t)
        s.wlen = wlen
        s.bodies = [(xb[0], xb[1], yw + g, yw + g + t)] if body else []
        if twoplates:
            s.wall = False
            s.bodies.append((xb[0], xb[1], yw - t, yw))
        s.xbr = sorted({v for b in s.bodies for v in b[:2]})
        s.ybr = sorted(({yw} if s.wall else set()) | {v for b in s.bodies for v in b[2:]})

    def wet(s, x, y):
        ok = np.ones(np.shape(x), bool)
        if s.wall:
            ok &= y > s.yw
        for (a0, a1, b0, b1) in s.bodies:
            ok &= ~((x > a0) & (x < a1) & (y > b0) & (y < b1))
        return ok

    def w(s, x, y):
        x = np.asarray(x, float); y = np.asarray(y, float)
        Phi = np.zeros(x.shape); Px = np.zeros(x.shape); Py = np.zeros(x.shape)
        if s.wall:
            sw = np.maximum(y - s.yw, 1e-15)
            Phi += 1 / sw; Py += -1 / sw ** 2
        for (a0, a1, b0, b1) in s.bodies:
            dxl = a0 - x; dxr = x - a1; dyl = b0 - y; dyr = y - b1
            dx = np.maximum(np.maximum(dxl, dxr), 0); dy = np.maximum(np.maximum(dyl, dyr), 0)
            sb = np.maximum(np.hypot(dx, dy), 1e-15)
            sx = np.where(dxl > 0, -1.0, 1.0) * dx / sb; sy = np.where(dyl > 0, -1.0, 1.0) * dy / sb
            Phi += 1 / sb; Px += -sx / sb ** 2; Py += -sy / sb ** 2
        if not (s.wall or s.bodies):
            return np.ones(x.shape), np.zeros(x.shape), np.zeros(x.shape)
        w = 1 / (1 + s.wlen * Phi)
        return w, -w * w * s.wlen * Px, -w * w * s.wlen * Py


def segs(a, b, brs):
    p = [a] + sorted(c for c in brs if a < c < b) + [b]
    return list(zip(p[:-1], p[1:]))


def cellgeom(c):
    lev, i, j = c
    h = H0 * 2.0 ** (-lev)
    return i * h, j * h, h


def volquad(c, geo, ng=4):
    x0, y0, h = cellgeom(c)
    gx, gw = g01(ng)
    X = []; Y = []; W = []
    for (a, b) in segs(x0, x0 + h, geo.xbr):
        for (cc, d) in segs(y0, y0 + h, geo.ybr):
            if geo.wet(np.array((a + b) / 2), np.array((cc + d) / 2)):
                xx = a + (b - a) * gx; yy = cc + (d - cc) * gx
                X.append(np.repeat(xx, ng)); Y.append(np.tile(yy, ng))
                W.append(np.outer(gw * (b - a), gw * (d - cc)).ravel())
    if not X:
        return None
    return np.concatenate(X), np.concatenate(Y), np.concatenate(W)


def anc(c, K):
    lev, i, j = c
    if lev > K:
        sft = lev - K
        return (K, i >> sft, j >> sft)
    return c


class Mesh:
    def __init__(s, cells, Lmax, K):
        s.cells = sorted(cells); s.K = K; s.Lmax = Lmax
        s.idx = {c: k for k, c in enumerate(s.cells)}
        cs = set(s.cells)
        U = lambda lev: 1 << (Lmax - lev + 1)
        s.U = U
        hang = {}
        nodes = {}
        for ci, c in enumerate(s.cells):
            lev, i, j = c; S = U(lev)
            for b in range(3):
                for a in range(3):
                    nodes.setdefault((i * S + a * S // 2, j * S + b * S // 2), ci)
            for (di, dj) in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                if (lev, i + di, j + dj) in cs:
                    continue
                pc = (lev - 1, (i + di) >> 1, (j + dj) >> 1)
                if pc not in cs:
                    for up in range(2, 12):
                        assert (lev - up, (i + di) >> up, (j + dj) >> up) not in cs, "mesh not balanced"
                    continue
                Sc = 2 * S
                for k in range(3):
                    if di != 0:
                        X = (i + (1 if di == 1 else 0)) * S; Y = j * S + k * S // 2
                        c0 = pc[2] * Sc; q = Y - c0
                    else:
                        Y = (j + (1 if dj == 1 else 0)) * S; X = i * S + k * S // 2
                        c0 = pc[1] * Sc; q = X - c0
                    if q in (Sc // 4, 3 * Sc // 4):
                        wts = (0.375, 0.75, -0.125) if q == Sc // 4 else (-0.125, 0.75, 0.375)
                        if di != 0:
                            par = [(X, c0 + m * Sc // 2) for m in range(3)]
                        else:
                            par = [(c0 + m * Sc // 2, Y) for m in range(3)]
                        hang[(X, Y)] = list(zip(par, wts))
        XM = NX * U(0); YM = NY * U(0)
        bnd = lambda k: k[0] == 0 or k[0] == XM or k[1] == 0 or k[1] == YM
        s.ptkey = [k for k in sorted(nodes) if k not in hang and not bnd(k)]
        s.ptid = {k: n for n, k in enumerate(s.ptkey)}
        s.ptcell = np.array([nodes[k] for k in s.ptkey])
        s.npt = len(s.ptkey)

        def res(k, depth=0):
            if k in s.ptid:
                return {s.ptid[k]: 1.0}
            if bnd(k) and k not in hang:
                return {}
            assert depth < 4
            out = defaultdict(float)
            for (pk, wt) in hang[k]:
                for (n, v) in res(pk, depth + 1).items():
                    out[n] += wt * v
            return out
        r = []; cidx = []; v = []
        for ci, c in enumerate(s.cells):
            lev, i, j = c; S = U(lev)
            for b in range(3):
                for a in range(3):
                    for (n, val) in res((i * S + a * S // 2, j * S + b * S // 2)).items():
                        r.append(9 * ci + a + 3 * b); cidx.append(n); v.append(val)
        s.Cl = sp.csr_matrix((v, (r, cidx)), shape=(9 * len(s.cells), s.npt))
        s.ptxy = np.array(s.ptkey, float) * (H0 / U(0)) if s.npt else np.zeros((0, 2))

    def cellmap(s, ci):
        sub = s.Cl[9 * ci:9 * ci + 9]
        cols = np.unique(sub.indices)
        return cols, sub[:, cols].toarray()


def psi(c, geo, X, Y):
    x0, y0, h = cellgeom(c)
    Nx, dNx = shp((X - x0) / h); Ny, dNy = shp((Y - y0) / h)
    w, wx, wy = geo.w(X, Y)
    ph = (Ny[:, :, None] * Nx[:, None, :]).reshape(len(X), 9)
    phx = (Ny[:, :, None] * dNx[:, None, :]).reshape(len(X), 9) / h
    phy = (dNy[:, :, None] * Nx[:, None, :]).reshape(len(X), 9) / h
    return w[:, None] * ph, w[:, None] * phx + wx[:, None] * ph, w[:, None] * phy + wy[:, None] * ph


def xfaces(mesh, geo):
    """faces shared by two equal cells: list of (cell low, cell high, axis)"""
    out = []
    for ci, (lev, i, j) in enumerate(mesh.cells):
        for ax, nb in ((0, (lev, i + 1, j)), (1, (lev, i, j + 1))):
            if nb in mesh.idx:
                x0, y0, h = cellgeom((lev, i, j))
                a0, brs = (y0, geo.ybr) if ax == 0 else (x0, geo.xbr); fix = (x0 if ax == 0 else y0) + h; wet = False
                for (u0, u1) in segs(a0, a0 + h, brs):
                    um = (u0 + u1) / 2; ok = True
                    for e in (-1e-9 * h, 1e-9 * h):
                        ok &= bool(geo.wet(np.array(fix + e), np.array(um)) if ax == 0 else geo.wet(np.array(um), np.array(fix + e)))
                    wet |= ok
                if wet:
                    out.append((ci, mesh.idx[nb], ax))
    return out


def psix(c, geo, X, Y, ax, side):
    """extra scalar function of the face normal to ax at side (0 low, 1 high), and its gradient"""
    x0, y0, h = cellgeom(c); qx = (X - x0) / h; qy = (Y - y0) / h
    n, t = (qx, qy) if ax == 0 else (qy, qx)
    if side == 0:
        A, dA = (1 - n) * (1 - 2 * n), -3 + 4 * n
    else:
        A, dA = n * (2 * n - 1), 4 * n - 1
    B, dB = 10 * t * (1 - t) * (1 - 2 * t), 10 * (1 - 6 * t + 6 * t * t)
    if XEVEN:
        B, dB = 16 * t * t * (1 - t) ** 2, 32 * t * (1 - t) * (1 - 2 * t)
    f = A * B; fn = dA * B / h; ft = A * dB / h
    fx, fy = (fn, ft) if ax == 0 else (ft, fn)
    w, wx, wy = geo.w(X, Y)
    return w * f, w * fx + wx * f, w * fy + wy * f


def assemble(mesh, geo, nq=6):
    cs = mesh.idx
    n = 2 * mesh.npt; nc = len(mesh.cells)
    xf = xfaces(mesh, geo) if XF else []
    xof = defaultdict(list)
    for k, (c0, c1, ax) in enumerate(xf):
        xof[c0].append((n + k, ax, 1)); xof[c1].append((n + k, ax, 0))
    n += len(xf)
    Dr = []; Dc = []; Dv = []; Gr = []; Gc = []; Gv = []
    joined = set()
    gq, gwq = g01(nq)
    nd = 0
    for ci, c in enumerate(mesh.cells):
        lev, i, j = c
        x0, y0, h = cellgeom(c)
        cols, Cd = mesh.cellmap(ci)
        dofs = np.stack([2 * cols, 2 * cols + 1], 1).ravel()
        C2 = np.kron(Cd, np.eye(2))
        X, Y, W = volquad(c, geo)
        ps, px, py = psi(c, geo, X, Y)
        sq = np.sqrt(W)[:, None]
        S = np.zeros((3 * len(X), 18))
        S[0::3, 0::2] = np.sqrt(2) * px * sq
        S[1::3, 1::2] = np.sqrt(2) * py * sq
        S[2::3, 0::2] = py * sq; S[2::3, 1::2] = px * sq
        if S.shape[0] > 18:
            S = np.linalg.qr(S, mode='r')
        if xof[ci]:
            S = np.zeros((3 * len(X), 18 + len(xof[ci])))
            S[0::3, 0:18:2] = np.sqrt(2) * px * sq; S[1::3, 1:18:2] = np.sqrt(2) * py * sq
            S[2::3, 0:18:2] = py * sq; S[2::3, 1:18:2] = px * sq
            for q, (_, ax, side) in enumerate(xof[ci]):
                _f, fx, fy = psix(c, geo, X, Y, ax, side)
                if ax == 0:
                    S[0::3, 18 + q] = np.sqrt(2) * fx * sq[:, 0]; S[2::3, 18 + q] = fy * sq[:, 0]
                else:
                    S[1::3, 18 + q] = np.sqrt(2) * fy * sq[:, 0]; S[2::3, 18 + q] = fx * sq[:, 0]
            if S.shape[0] > S.shape[1]:
                S = np.linalg.qr(S, mode='r')
            m0 = C2.shape[1]; C2 = np.block([[C2, np.zeros((18, len(xof[ci])))], [np.zeros((len(xof[ci]), m0)), np.eye(len(xof[ci]))]])
            dofs = np.concatenate([dofs, [q[0] for q in xof[ci]]]).astype(int)
        Dl = S @ C2
        rr, cc = np.nonzero(Dl)
        Dr.append(nd + rr); Dc.append(dofs[cc]); Dv.append(Dl[rr, cc]); nd += Dl.shape[0]
        nx_ = len(xof[ci]); rows = np.zeros((3, 18 + nx_))
        # mean row by parts
        for (di, dj) in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb = (lev, i + di, j + dj)
            finer = False; other = []
            if nb in cs:
                other = [nb]
            elif (lev - 1, (i + di) >> 1, (j + dj) >> 1) in cs:
                other = [(lev - 1, (i + di) >> 1, (j + dj) >> 1)]
            else:
                if di != 0:
                    ch = [(lev + 1, 2 * (i + di) + (0 if di == 1 else 1), 2 * j + k) for k in range(2)]
                else:
                    ch = [(lev + 1, 2 * i + k, 2 * (j + dj) + (0 if dj == 1 else 1)) for k in range(2)]
                if any(q in cs for q in ch):
                    finer = True; other = ch
            if di != 0:
                a0, a1 = y0, y0 + h; fix = x0 + (h if di == 1 else 0); brs = geo.ybr
            else:
                a0, a1 = x0, x0 + h; fix = y0 + (h if dj == 1 else 0); brs = geo.xbr
            pieces = [(a0, (a0 + a1) / 2), ((a0 + a1) / 2, a1)] if finer else [(a0, a1)]
            eps = h * 1e-9 * (1 if (di + dj) > 0 else -1)
            for pi, (p0, p1) in enumerate(pieces):
                tot = 0.0
                for (u0, u1) in segs(p0, p1, brs):
                    um = (u0 + u1) / 2
                    xm, ym = (fix, um) if di != 0 else (um, fix)
                    # wet on the face: test just inside both sides (a face lying in a wall is dry)
                    if di != 0:
                        okw = geo.wet(np.array(xm + eps), np.array(ym)) and geo.wet(np.array(xm - eps), np.array(ym))
                    else:
                        okw = geo.wet(np.array(xm), np.array(ym + eps)) and geo.wet(np.array(xm), np.array(ym - eps))
                    if not okw:
                        continue
                    t = u0 + (u1 - u0) * gq; wt = gwq * (u1 - u0)
                    Xf, Yf = (np.full(nq, fix), t) if di != 0 else (t, np.full(nq, fix))
                    pf, _, _ = psi(c, geo, Xf, Yf)
                    comp = 0 if di != 0 else 1
                    rows[0, comp:18:2] += (di + dj) * (wt @ pf)
                    for q, (_, ax, side) in enumerate(xof[ci]):
                        if ax == comp:
                            rows[0, 18 + q] += (di + dj) * (wt @ psix(c, geo, Xf, Yf, ax, side)[0])
                    tot += wt.sum()
                if tot > 0 and other:
                    o = other[pi] if finer else other[0]
                    if o in cs:
                        joined.add((min(ci, cs[o]), max(ci, cs[o])))
        qx = (X - x0) / h; qy = (Y - y0) / h
        qx = qx - (W @ qx) / W.sum(); qy = qy - (W @ qy) / W.sum()
        for d, q in ((1, qx), (2, qy)):
            rows[d, 0:18:2] = (W * q) @ px; rows[d, 1:18:2] = (W * q) @ py
            for k_, (_, ax, side) in enumerate(xof[ci]):
                rows[d, 18 + k_] = (W * q) @ psix(c, geo, X, Y, ax, side)[1 + ax]
        Gl = rows @ C2
        rr, cc = np.nonzero(Gl)
        Gr.append(3 * ci + rr); Gc.append(dofs[cc]); Gv.append(Gl[rr, cc])
    D = sp.csr_matrix((np.concatenate(Dv), (np.concatenate(Dr), np.concatenate(Dc))), shape=(nd, n)).tocsc()
    G = sp.csr_matrix((np.concatenate(Gv), (np.concatenate(Gr), np.concatenate(Gc))), shape=(3 * nc, n))
    rowcell = np.repeat(np.arange(nc), 3)
    rowmean = np.zeros(3 * nc, bool); rowmean[0::3] = True
    jj = np.array(sorted(joined)).reshape(-1, 2)
    J = sp.csr_matrix((np.ones(len(jj)), (3 * jj[:, 0], 3 * jj[:, 1])), shape=(3 * nc, 3 * nc))
    J = J + J.T
    A = abs(mesh.Cl)
    Sc = sp.csr_matrix((np.ones(A.nnz), (A.nonzero()[0] // 9, A.nonzero()[1])), shape=(nc, mesh.npt))
    Sc.data[:] = 1.0
    S = sp.kron(Sc, np.ones((1, 2))).tocsc(); S.data[:] = 1.0
    if xf:
        Sx = sp.csc_matrix((np.ones(2 * len(xf)), (np.array([q[:2] for q in xf]).ravel(), np.repeat(np.arange(len(xf)), 2))), shape=(nc, len(xf)))
        S = sp.hstack([S, Sx]).tocsc()
    if NOROW:
        cutc = np.array([(lambda v: v is None or abs(v.sum() - cellgeom(c)[2] ** 2) > 1e-9 * cellgeom(c)[2] ** 2)(volquad(c, geo)[2]) for c in mesh.cells])
        kr = np.where(rowmean | ~cutc[rowcell])[0]; G = G[kr]; rowcell = rowcell[kr]; rowmean = rowmean[kr]; J = J[kr][:, kr]
    return dict(xf=xf, mesh=mesh, Klev=mesh.K, D=D, K=(D.T @ D).tocsr(), G=G, rowcell=rowcell, rowmean=rowmean, J=J, S=S, lab=None)


def comps_of(J, mean):
    if len(mean) == 0:
        return []
    sub = J[mean][:, mean]
    ncomp, lab = sp.csgraph.connected_components(sub, directed=False)
    return [np.where(lab == k)[0] for k in range(ncomp)]


def local_solve(lv, C, rows, tm, want_T=True):
    A = lv['D'][:, C].toarray()
    A = A[np.abs(A).sum(1) > 0]
    cn = np.linalg.norm(A, axis=0); cn[cn == 0] = 1.0
    c = 1 / cn
    if A.shape[0] < A.shape[1]:
        A = np.vstack([A, np.zeros((A.shape[1] - A.shape[0], A.shape[1]))])
    U, s, Vt = np.linalg.svd(A * c, full_matrices=False)
    keep = s > 1e-10 * s[0]
    Fk = (Vt[keep].T / s[keep]) * c[:, None]
    g = lv['G'][rows][:, C].toarray()
    nt = tm.shape[0]
    if nt:
        Q = np.linalg.svd(tm, full_matrices=True)[2][nt:]
    else:
        Q = np.eye(len(rows))
    Mr = Q @ g @ Fk
    if Mr.shape[0] == 0:
        return dict(Y=Fk, T=np.zeros((len(C), len(rows))), cond=1.0, short=False, cut=int((~keep).sum()))
    U2, sv, Vt2 = np.linalg.svd(Mr, full_matrices=True)
    rk = int((sv > 1e-10 * sv[0]).sum()) if sv[0] > 0 else 0
    Y = Fk @ Vt2[rk:].T
    T = (Fk @ (Vt2[:rk].T / sv[:rk]) @ U2[:, :rk].T @ Q) if rk else np.zeros((len(C), len(rows)))
    return dict(Y=Y, T=T, cond=(sv[0] / sv[rk - 1]) if rk else 1.0, short=rk < Mr.shape[0], cut=int((~keep).sum()),
                svmin=sv[rk - 1] if rk else 0.0)


def merge(lv, meshc, geo):
    mf = lv['mesh']; nf = lv['K'].shape[0]
    par = np.array([meshc.idx[anc(c, meshc.K)] for c in mf.cells])
    ncc = len(meshc.cells); ncf = len(mf.cells)
    # plain transfer
    U = mf.U
    r = []; cidx = []; v = []
    for p, (X, Y) in enumerate(mf.ptkey):
        cc = par[mf.ptcell[p]]
        lev, i, j = meshc.cells[cc]; S = U(lev)
        Nx = shp((X - i * S) / S)[0]; Ny = shp((Y - j * S) / S)[0]
        N = np.outer(Ny, Nx).ravel()
        for a in range(9):
            if abs(N[a]) > 1e-14:
                r.append(p); cidx.append(9 * cc + a); v.append(N[a])
    Ept = sp.csr_matrix((v, (r, cidx)), shape=(mf.npt, 9 * ncc)) @ meshc.Cl
    Ept.data[np.abs(Ept.data) < 1e-13] = 0; Ept.eliminate_zeros()
    E = sp.kron(Ept, sp.eye(2)).tocsc()
    xf = lv.get('xf', []); xfc = []
    if xf:
        nchx = np.bincount(par, minlength=ncc); r_ = []
        for k, (c0, c1, ax) in enumerate(xf):
            if nchx[par[c0]] == 1 and nchx[par[c1]] == 1:
                r_.append(k); xfc.append((int(par[c0]), int(par[c1]), ax))
        Ex = sp.csc_matrix((np.ones(len(r_)), (r_, np.arange(len(r_)))), shape=(len(xf), len(r_)))
        E = sp.bmat([[E, None], [None, Ex]]).tocsc() if r_ else sp.vstack([E, sp.csc_matrix((len(xf), E.shape[1]))]).tocsc()
    labc = None; latc = None
    if lv['lab'] is not None:
        # copies: fine function (lattice index lat, side lab); a coarse copy takes only the fine copies of its own side
        Eb = E.tocsr()[lv['lat']].tocsc()
        parts = []; labs = []; lats = []
        for sdl in np.unique(lv['lab']):
            m = sp.diags((lv['lab'] == sdl).astype(float))
            Es = (m @ Eb).tocsc()
            nzc = np.diff(Es.indptr) > 0
            parts.append(Es[:, nzc]); labs.append(np.full(int(nzc.sum()), sdl)); lats.append(np.where(nzc)[0])
        E = sp.hstack(parts).tocsc(); labc = np.concatenate(labs); latc = np.concatenate(lats)
    lv['_E'] = E  # added for strip.py: the plain transfer, kept (no other change)
    Sf = lv['S'].tocsc()
    fpar = np.full(nf, -1)
    for jn in range(nf):
        ps = par[Sf.indices[Sf.indptr[jn]:Sf.indptr[jn + 1]]]
        if len(ps) and (ps == ps[0]).all():
            fpar[jn] = ps[0]
    children = defaultdict(list)
    for cf, e in enumerate(par):
        children[e].append(cf)
    rows_of = defaultdict(list)
    for rw, cf in enumerate(lv['rowcell']):
        rows_of[cf].append(rw)
    funcs_of = defaultdict(list)
    for jn, e in enumerate(fpar):
        if e >= 0:
            funcs_of[e].append(jn)
    nrf = lv['G'].shape[0]
    Tr = []; Tc = []; Tv = []; Rr = []; Rc = []; Rv = []
    rowcell = []; rowmean = []
    conds = []; nshort = 0; nmerged = 0; ncut = 0; nparts2 = 0
    for e in range(ncc):
        ch = children[e]
        rws = np.array([rw for cf in ch for rw in rows_of[cf]], int)
        if len(ch) == 1:
            for rw in rws:
                Rr.append(len(rowcell)); Rc.append(rw); Rv.append(1.0)
                rowcell.append(e); rowmean.append(lv['rowmean'][rw])
            continue
        nmerged += 1
        mean = np.where(lv['rowmean'][rws])[0]
        cps = comps_of(lv['J'], rws[mean])
        nt = len(cps)
        nparts2 += nt > 1
        tm = np.zeros((nt, len(rws)))
        for k, cp in enumerate(cps):
            tm[k, mean[cp]] = 1.0
            for q in mean[cp]:
                Rr.append(len(rowcell)); Rc.append(rws[q]); Rv.append(1.0)
            rowcell.append(e); rowmean.append(True)
        if len(rws) > nt:
            C = np.array(funcs_of[e], int)
            if len(C) == 0:
                nshort += 1
                continue
            ls = local_solve(lv, C, rws, tm / np.linalg.norm(tm, axis=1)[:, None] if nt else tm)
            conds.append(ls['cond']); nshort += ls['short']; ncut += ls['cut']
            T = ls['T']
            ii, jj = np.nonzero(T)
            Tr.append(C[ii]); Tc.append(rws[jj]); Tv.append(T[ii, jj])
    Tt = sp.csr_matrix((np.concatenate(Tv), (np.concatenate(Tr), np.concatenate(Tc))), shape=(nf, nrf)) if Tv else sp.csr_matrix((nf, nrf))
    R = sp.csr_matrix((Rv, (Rr, Rc)), shape=(len(rowcell), nrf))
    P = (E - Tt @ (lv['G'] @ E)).tocsc()
    Dc = (lv['D'] @ P).tocsc()
    Gc = (R @ lv['G'] @ P).tocsr()
    Jc = (R @ lv['J'] @ R.T).tolil(); Jc.setdiag(0); Jc = Jc.tocsr(); Jc.eliminate_zeros()
    Par = sp.csr_matrix((np.ones(ncf), (par, np.arange(ncf))), shape=(ncc, ncf))
    Pa = abs(P); Pa.data[:] = 1.0
    Sc = (Par @ lv['S'] @ Pa).tocsc(); Sc.data[:] = 1.0
    lv['P'] = P; lv['Tt'] = Tt; lv['R'] = R
    lv['mcond'] = max(conds) if conds else 1.0; lv['nshort'] = int(nshort); lv['nmerged'] = nmerged
    lv['ncut'] = ncut; lv['nparts2'] = int(nparts2)
    return dict(xf=xfc, mesh=meshc, Klev=meshc.K, D=Dc, K=(Dc.T @ Dc).tocsr(), G=Gc, rowcell=np.array(rowcell), rowmean=np.array(rowmean, bool),
                J=Jc, S=Sc, lab=labc, lat=latc)


def make_patches(lv):
    S = lv['S'].tocsc(); Sr = lv['S'].tocsr(); nfun = S.shape[1]
    mesh = lv['mesh']; Kl = lv['Klev']
    supp = [frozenset(S.indices[S.indptr[j]:S.indptr[j + 1]].tolist()) for j in range(nfun)]
    distinct = set(s for s in supp if len(s))
    if Kl > 0:
        distinct = {s for s in distinct if any(mesh.cells[c][0] == Kl for c in s)}
    bycell = defaultdict(list)
    for s in distinct:
        for c in s:
            bycell[c].append(s)
    keep = [s for s in distinct if not any(s < o for o in bycell[min(s)])]
    keep.sort(key=lambda s: sorted(s))
    rows_of = defaultdict(list)
    for rw, cf in enumerate(lv['rowcell']):
        rows_of[cf].append(rw)
    Kc = lv['K'].tocsc()
    out = []; conds = []; nshort = 0
    for s in keep:
        cand = np.unique(np.concatenate([Sr.indices[Sr.indptr[c]:Sr.indptr[c + 1]] for c in s]))
        C = np.array([j for j in cand if supp[j] <= s], int)
        rws = np.array([rw for c in sorted(s) for rw in rows_of[c]], int)
        mean = np.where(lv['rowmean'][rws])[0]
        cps = comps_of(lv['J'], rws[mean])
        tm = np.zeros((len(cps), len(rws)))
        for k, cp in enumerate(cps):
            tm[k, mean[cp]] = 1.0 / np.sqrt(len(cp))
        ls = local_solve(lv, C, rws, tm)
        Y = ls['Y']
        if Y.shape[1] == 0:
            continue
        conds.append(ls['cond']); nshort += ls['short']
        KC = Kc[:, C]
        ra = np.unique(KC.indices)
        W = KC[ra].toarray() @ Y
        out.append((C, Y, ra, W, rws, ls['T']))
    lv['patches'] = out; lv['pcond'] = max(conds) if conds else 1.0; lv['pshort'] = int(nshort)


class Solver:
    def __init__(s, levels):
        s.lv = levels; s.nl = len(levels)
        last = levels[-1]
        n = last['K'].shape[0]; nr = last['G'].shape[0]
        mean = np.where(last['rowmean'])[0]
        cps = comps_of(last['J'], mean)
        tm = np.zeros((len(cps), nr))
        for k, cp in enumerate(cps):
            tm[k, mean[cp]] = 1.0 / np.sqrt(len(cp))
        ls = local_solve(last, np.arange(n), np.arange(nr), tm)
        s.Y0 = ls['Y']; s.T0 = ls['T']; s.lastcond = ls['cond']; s.lastshort = ls['short']; s.ncomp_last = len(cps)

    def cycle(s, b, l=0):
        if l == s.nl - 1:
            return s.Y0 @ (s.Y0.T @ b)
        lv = s.lv[l]
        x = np.zeros(len(b), b.dtype); r = b.copy()
        for (C, Y, ra, W, _r, _T) in lv['patches']:
            a = Y.T @ r[C]; x[C] += Y @ a; r[ra] -= W @ a
        dx = lv['P'] @ s.cycle(lv['P'].T @ r, l + 1)
        x += dx; r -= lv['K'] @ dx
        for (C, Y, ra, W, _r, _T) in reversed(lv['patches']):
            a = Y.T @ r[C]; x[C] += Y @ a; r[ra] -= W @ a
        return x

    def csum(s, b, l=0):
        if l == s.nl - 1:
            return s.Y0 @ (s.Y0.T @ b)
        lv = s.lv[l]
        x = np.zeros(len(b), b.dtype)
        for (C, Y, ra, W, _r, _T) in lv['patches']:
            x[C] += Y @ (Y.T @ b[C])
        return x + lv['P'] @ s.csum(lv['P'].T @ b, l + 1)

    def tree(s, g):
        r = g; xs = []
        for l in range(s.nl - 1):
            lv = s.lv[l]
            xl = lv['Tt'] @ r; xs.append(xl); r = lv['R'] @ (r - lv['G'] @ xl)
        x = s.T0 @ r
        for l in range(s.nl - 2, -1, -1):
            x = s.lv[l]['P'] @ x + xs[l]
        return x


def pcg(K, F, M, wex, G, maxit=120, stop=1e-12):
    u = np.zeros_like(F); r = F.copy(); z = M(r); p = z.copy(); rz = r @ z
    e0 = np.sqrt(wex @ (K @ wex))
    al = []; be = []; errs = [1.0]; rowm = []
    for k in range(maxit):
        Kp = K @ p; a = rz / (p @ Kp)
        u = u + a * p; r = r - a * Kp
        d = u - wex; errs.append(float(np.sqrt(abs(d @ (K @ d))) / e0))
        rowm.append(float(np.linalg.norm(G @ u)))
        z = M(r); rz2 = r @ z; b = rz2 / rz
        al.append(float(a)); be.append(float(b))
        if errs[-1] < stop or not np.isfinite(errs[-1]) or (len(errs) > 3 and errs[-1] > 10 * min(errs)):
            break
        p = z + b * p; rz = rz2
    m = len(al)
    Tm = np.zeros((m, m))
    for j in range(m):
        Tm[j, j] = 1 / al[j] + (be[j - 1] / al[j - 1] if j else 0)
        if j + 1 < m:
            Tm[j, j + 1] = Tm[j + 1, j] = np.sqrt(abs(be[j])) / al[j]
    ev = np.linalg.eigvalsh(Tm)
    cnt = next((k for k, e in enumerate(errs) if e <= 1e-8), None)
    ev8 = np.linalg.eigvalsh(Tm[:cnt, :cnt]) if cnt else ev
    return dict(least8=float(ev8[0]), top8=float(ev8[-1]), low8=int((ev8 < 0.7).sum()), steps=cnt, least=float(ev[0]), top=float(ev[-1]), low07=int((ev < 0.7).sum()), nit=m, errs=errs, rowm=rowm, u=u)


def build_cells(L, geo, m=4, xr=None):
    xb = geo.xb if xr is None else xr
    reg = {}
    cells = {(0, i, j) for i in range(NX) for j in range(NY)}
    for k in range(1, L + 1):
        hk = H0 / 2 ** k; hp = 2 * hk
        x0 = max(int(np.floor((xb[0] - m * hk) / hp)), 0); x1 = min(int(np.ceil((xb[1] + m * hk) / hp)), NX * 2 ** (k - 1))
        y0 = max(int(np.floor((geo.yw - m * hk) / hp)), 0); y1 = min(int(np.ceil((geo.yw + geo.g + m * hk) / hp)), NY * 2 ** (k - 1))
        for i in range(x0, x1):
            for j in range(y0, y1):
                if (k - 1, i, j) in cells:
                    cells.discard((k - 1, i, j))
                    cells |= {(k, 2 * i + a, 2 * j + b) for a in range(2) for b in range(2)}
    return cells


def setup(L, geo, mgeo=None, split=None, verbose=False):
    mgeo = mgeo or geo
    cells = build_cells(L, mgeo)
    wetc = [c for c in cells if volquad(c, geo) is not None]
    t0 = time.time()
    lv = assemble(Mesh(wetc, L, L), geo)
    if split is not None:
        xy = lv['mesh'].ptxy
        inx = (xy[:, 0] > geo.xb[0]) & (xy[:, 0] < geo.xb[1])
        if split == 'wall':
            lab = (inx & (xy[:, 1] < 0.5 * (geo.yb[0] + geo.yb[1]))).astype(int)
            if len(geo.bodies) > 1:
                lab = lab + (inx & (xy[:, 1] < geo.yw - 0.5 * geo.t)).astype(int)
        elif split == 'mid':
            lab = inx & (xy[:, 1] < geo.yw + 0.5 * geo.g)
        elif split == 'wrong':
            lab = inx & (xy[:, 1] < geo.yb[1] + 0.15)
        elif split == 'wrongx':
            lab = xy[:, 0] < 0.5 * (geo.xb[0] + geo.xb[1])
        xx = []
        for (c0, c1, ax) in lv['xf']:
            x0, y0, h = cellgeom(lv['mesh'].cells[c1]); px_, py_ = (x0, y0 + h / 2) if ax == 0 else (x0 + h / 2, y0); xx.append((px_, py_))
        xx = np.array(xx).reshape(-1, 2); ix = (xx[:, 0] > geo.xb[0]) & (xx[:, 0] < geo.xb[1])
        lx = (ix & (xx[:, 1] < 0.5 * (geo.yb[0] + geo.yb[1]))).astype(int)
        if len(geo.bodies) > 1:
            lx = lx + (ix & (xx[:, 1] < geo.yw - 0.5 * geo.t)).astype(int)
        lv['lab'] = np.concatenate([np.repeat(lab.astype(int), 2), lx]); lv['lat'] = np.arange(len(lv['lab']))
    levels = [lv]
    K = L - 1
    while True:
        meshc = Mesh({anc(c, K) for c in wetc}, L, K)
        levels.append(merge(levels[-1], meshc, geo))
        if K <= 0 and 2.0 ** K * NX <= 2:
            break
        K -= 1
    for l in levels[:-1]:
        make_patches(l)
    sv = Solver(levels)
    if verbose:
        print('setup %.1fs' % (time.time() - t0), [(l['Klev'], l['K'].shape[0], l['G'].shape[0]) for l in levels], file=sys.stderr)
    return sv


def run(L, geo, mgeo=None, split=None, cyc='prod', seed=1, maxit=120, verbose=False, load='white'):
    sv = setup(L, geo, mgeo, split, verbose)
    lv = sv.lv[0]; K = lv['K']; G = lv['G']; n = K.shape[0]
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n) / np.sqrt(np.maximum(K.diagonal(), 1e-300))
    w = z - sv.tree(G @ z)
    w = w - sv.tree(G @ w)
    M = sv.cycle if cyc == 'prod' else sv.csum
    if load == 'cyc':
        w = M(rng.standard_normal(n))
    out = pcg(K, K @ w, M, w, G, maxit=maxit)
    gz = float(np.linalg.norm(G @ z))
    x = M(rng.standard_normal(n)); y = rng.standard_normal(n)
    res = dict(least8=out['least8'], top8=out['top8'], low8=out['low8'], nxf=[len(l['xf']) for l in sv.lv], L=L, n=n, leaves=len(lv['mesh'].cells), steps=out['steps'], least=out['least'], top=out['top'], low07=out['low07'], nit=out['nit'],
               mcond=[float('%.3g' % l['mcond']) for l in sv.lv[:-1]], nshort=[l['nshort'] for l in sv.lv[:-1]],
               nparts2=[l['nparts2'] for l in sv.lv[:-1]], pcond=[float('%.3g' % l['pcond']) for l in sv.lv[:-1]],
               pshort=[l['pshort'] for l in sv.lv[:-1]], lastcond=float(sv.lastcond), lastshort=bool(sv.lastshort),
               row_w=float(np.linalg.norm(G @ w)) / gz, row_last=out['rowm'][-1] / gz,
               row_at=out['rowm'][(out['steps'] or len(out['rowm'])) - 1] / gz,
               kerM=float(np.linalg.norm(G @ x) / gz * np.linalg.norm(z) / np.linalg.norm(x)),
               nfun=[l['K'].shape[0] for l in sv.lv], errend=out['errs'][-1])
    return res, sv, out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', default='thin')      # nowall | thin | thick | wallonly
    ap.add_argument('--L', type=int, nargs='+', default=[2])
    ap.add_argument('--gcells', type=float, default=2.0)   # gap in finest cells
    ap.add_argument('--gap', type=float, default=None)     # or a fixed gap
    ap.add_argument('--t', type=float, default=None)
    ap.add_argument('--tcells', type=float, default=None)
    ap.add_argument('--split', default=None)
    ap.add_argument('--yw', type=float, default=0.618)
    ap.add_argument('--dcells', type=float, default=None)
    ap.add_argument('--ttop', type=float, default=None)
    ap.add_argument('--dabs', type=float, default=None)
    ap.add_argument('--xb', type=float, nargs=2, default=[1.3141, 2.6841])
    ap.add_argument('--cyc', default='prod')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--load', default='white')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    for L in a.L:
        g = a.gap if a.gap is not None else a.gcells * H0 / 2 ** L
        t = a.t if a.t is not None else (1.5 if a.arm == 'thick' else 0.1)
        if a.tcells is not None:
            t = a.tcells * H0 / 2 ** L
        yw = a.yw if a.dcells is None else 1.0 - a.dcells * H0 / 2 ** L
        if a.dabs is not None:
            yw = 1.0 - a.dabs
        if a.ttop is not None:
            t = a.ttop - yw - g
        mgeo = Geo(g=g, t=t, yw=yw, xb=tuple(a.xb), twoplates=(a.arm == 'plates2'))
        if a.arm == 'nowall':
            geo = Geo(wall=False, body=False, g=g, t=t, yw=yw, xb=tuple(a.xb))
        elif a.arm == 'wallonly':
            geo = Geo(body=False, g=g, t=t, yw=yw, xb=tuple(a.xb))
        else:
            geo = mgeo
        t0 = time.time()
        res, sv, out = run(L, geo, mgeo, a.split, a.cyc, a.seed, verbose=True, load=a.load)
        res.update(arm=a.arm, load=a.load, yw=yw, xb=a.xb, gap=g, t=t, split=a.split, cyc=a.cyc, seed=a.seed, secs=round(time.time() - t0, 1))
        print(json.dumps(res), flush=True)
        if a.out:
            open(a.out, 'a').write(json.dumps(res) + '\n')
