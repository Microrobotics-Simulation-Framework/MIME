"""2-D steady Stokes round N discs over a floor: arms with different lattice parts, row functions and a div-div term.
Uses fmq.py (fm.py with a repaired quadrature) for jets, lifts and quadrature.
Rows a cell: 'p' 1, x, y; 'g' (1, x, y) / G^2; 'm' 1, x / G^2, y / G^2; 'h' 1, xt, yt with
  xt the cell's own solution of  int G^2 grad(xt).grad(v) = K int grad(x).grad(v)  (natural sides), P1 on the cell's points.
  'k' the same a connected bit of the cell (three rows a bit), 'b' 1, x, y a connected bit.
Div-div term: int C kap (div u)^2 over the whole velocity, kap = (h / G)^m, or for m = 0  1 / ((G / h)^2 + |grad G|^2)^2.
Unknown sets: 'P' share lift; 'L' film lift + a flux number a disc; 'D' share lift + free (film - share) lifts + flux numbers.
Lattice part: weight x Q2 with rows, or curl(weight^2 x C1 quadratic splines) with no rows ('S').
"""
import math
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import scipy.sparse.csgraph as csg
from scipy.spatial import Delaunay
import fmq as fm
from fmq import J


def local_xy(x, y, G, wt, discs, h):
    """xt, yt at the cell's quadrature points; number of connected bits"""
    n = len(x)
    if n < 4:
        return np.zeros((n, 2)), 1, np.zeros(n, int)
    P = np.stack([x, y], 1) / h
    P = P - P.mean(0)
    try:
        T = Delaunay(P).simplices
    except Exception:
        return P, 1, np.zeros(n, int)
    bad = np.zeros(len(T), bool)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        for t in (0.25, 0.5, 0.75):
            mx = t * x[T[:, a]] + (1 - t) * x[T[:, b]]; my = t * y[T[:, a]] + (1 - t) * y[T[:, b]]
            for cx, cy, R in discs:
                bad |= np.hypot(mx - cx, my - cy) < R * (1 - 1e-13)
    T = T[~bad]
    p = P[T]; e = np.stack([p[:, 2] - p[:, 1], p[:, 0] - p[:, 2], p[:, 1] - p[:, 0]], 1)
    ar = 0.5 * (e[:, 0, 0] * e[:, 1, 1] - e[:, 0, 1] * e[:, 1, 0])
    ok = np.abs(ar) > 1e-26; T = T[ok]; e = e[ok]; ar = ar[ok]
    g = np.stack([-e[:, :, 1], e[:, :, 0]], -1) / (2 * ar)[:, None, None]
    ar = np.abs(ar)
    k = (G[T] ** 2).mean(1) / h ** 2
    kb = float((wt * G ** 2).sum() / wt.sum()) / h ** 2
    Ke = (ar * k)[:, None, None] * np.einsum('tia,tja->tij', g, g)
    K = sp.csr_matrix((Ke.ravel(), (np.repeat(T, 3, 1).ravel(), np.tile(T, (1, 3)).ravel())), shape=(n, n))
    F = np.zeros((n, 2))
    np.add.at(F, T.ravel(), (kb * ar[:, None, None] * g).reshape(-1, 2))
    nc, lab = csg.connected_components(K, directed=False)
    free = np.ones(n, bool)
    first = np.unique(lab, return_index=True)[1]; free[first] = False
    q = np.zeros((n, 2)); idx = np.nonzero(free)[0]
    if len(idx):
        Kf = K[idx][:, idx]; d = 1 / np.sqrt(Kf.diagonal()); S = sp.diags(d)
        lu = spl.splu((S @ Kf @ S).tocsc()); r = d[:, None] * F[idx]
        z = lu.solve(r); z += lu.solve(r - S @ (Kf @ (S @ z)))
        q[idx] = d[:, None] * z
    big = sum(np.bincount(lab) > 0.02 * n)
    for c in range(nc):
        m = lab == c
        q[m] -= (wt[m] @ q[m]) / wt[m].sum()
    cnt = np.bincount(lab)                      # single points the triangulation dropped join the nearest bit
    for c in np.nonzero(cnt < 6)[0]:
        for i in np.nonzero(lab == c)[0]:
            o = cnt[lab] >= 6
            if o.any():
                lab[i] = lab[o][np.argmin(((P[o] - P[i]) ** 2).sum(1))]
    lab = np.unique(lab, return_inverse=True)[1]
    return q, int(big), lab


def b2(xi, h):
    """three quadratic splines on a cell: values, first, second derivatives"""
    v = np.stack([0.5 * (1 - xi) ** 2, 0.5 + xi - xi ** 2, 0.5 * xi ** 2], -1)
    d = np.stack([xi - 1, 1 - 2 * xi, xi], -1) / h
    s = np.stack([0 * xi + 1, 0 * xi - 2, 0 * xi + 1], -1) / h ** 2
    return v, d, s


def ortho(Q, wt):
    sw = np.sqrt(wt)
    A = Q * sw[:, None]; A = A / np.maximum(np.abs(A).max(0), 1e-300)
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    U = U[:, s > 1e-9 * s[0]]
    return U / sw[:, None]


def assemble(discs, box, h, sx, sy, kinds='pgmh', ms=(2, 4), spl_=True, ratio=1.6):
    Lx0, Lx1, Ly = box
    X, Y, W, CI, CJ = fm.quadrature(discs, Lx0, Lx1, Ly, h, sx, sy, ratio)
    EL, DL, F = fm.lift_E(X, Y, discs)
    nL = EL.shape[1]; w = F['w']; G = F['G']
    iG = None
    for q in F['s']:
        t = q * (1 - q); iG = t if iG is None else iG + t
    Gj = (iG * w.inv() * 0.5).inv(); sl2 = Gj.x ** 2 + Gj.y ** 2
    def kap(m, i):
        """0: 1 / ((G / h)^2 + |grad G|^2)^2 ; m > 0: (h / G)^m"""
        return ((G[i] / h) ** 2 + sl2[i]) ** -2.0 if m == 0 else (h / G[i]) ** m
    xi = (X - sx) / h - CI; et = (Y - sy) / h - CJ
    Nx, dNx = fm.q2(xi); Ny, dNy = fm.q2(et)
    N = (Nx[:, :, None] * Ny[:, None, :]).reshape(-1, 9)
    Nxd = (dNx[:, :, None] * Ny[:, None, :]).reshape(-1, 9) / h
    Nyd = (Nx[:, :, None] * dNy[:, None, :]).reshape(-1, 9) / h
    px = w.x[:, None] * N + w.v[:, None] * Nxd; py = w.y[:, None] * N + w.v[:, None] * Nyd
    r2 = math.sqrt(2.0); z9 = np.zeros_like(px)
    E = np.concatenate([np.stack([r2 * px, z9, py], -1), np.stack([z9, r2 * py, px], -1)], 1)
    Dv = np.concatenate([px, py], 1)
    i0 = CI.min(); j0 = CJ.min(); ni = CI.max() - i0 + 1; nj = CJ.max() - j0 + 1
    nny = 2 * nj + 1; nn = (2 * ni + 1) * nny
    cid = (CI - i0) * nj + (CJ - j0)
    order = np.argsort(cid, kind='stable'); cs = cid[order]
    bounds = np.concatenate([[0], np.nonzero(np.diff(cs))[0] + 1, [len(cs)]])
    if spl_:
        W2 = w * w; vx, d1x, s2x = b2(xi, h); vy, d1y, s2y = b2(et, h)
        o = lambda a, b: (a[:, :, None] * b[:, None, :]).reshape(-1, 9)
        f = o(vx, vy); fx = o(d1x, vy); fy = o(vx, d1y); fxx = o(s2x, vy); fxy = o(d1x, d1y); fyy = o(vx, s2y)
        c = lambda a: a[:, None]
        hxx = c(W2.xx) * f + 2 * c(W2.x) * fx + c(W2.v) * fxx
        hyy = c(W2.yy) * f + 2 * c(W2.y) * fy + c(W2.v) * fyy
        hxy = c(W2.xy) * f + c(W2.x) * fy + c(W2.y) * fx + c(W2.v) * fxy
        ES = np.stack([r2 * hxy, -r2 * hxy, hyy - hxx], -1)
        ns = (ni + 2) * (nj + 2); sr = []; sc = []; sv = []; bs = np.zeros((ns, nL))
    rows = []; cols = []; vals = []; vk = {m: [] for m in ms}
    bl = np.zeros((2 * nn, nL)); blk = {m: np.zeros((2 * nn, nL)) for m in ms}; aLk = {m: np.zeros((nL, nL)) for m in ms}
    Br = {k: ([], [], []) for k in kinds}; rh = {k: [] for k in kinds}; nr = {k: 0 for k in kinds}
    Bp = ([], [], []); dLc = []; ncell = 0; bits = 1; Gs = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        idx = order[a:b]; cc = cs[a]; ci = cc // nj; cj = cc % nj
        nodes = ((2 * ci + np.arange(3))[:, None] * nny + (2 * cj + np.arange(3))[None, :]).ravel()
        dof = np.concatenate([nodes, nodes + nn])
        wt = W[idx]; Ec = E[idx]; Dc = Dv[idx]; Gc = G[idx]; Dl = DL[idx]
        rows.append(np.repeat(dof, 18)); cols.append(np.tile(dof, 18))
        e = (Ec * np.sqrt(wt)[:, None, None]).transpose(0, 2, 1).reshape(-1, 18)
        l = (EL[idx] * np.sqrt(wt)[:, None, None]).transpose(0, 2, 1).reshape(-1, nL)
        vals.append((e.T @ e).ravel()); bl[dof] += e.T @ l
        for m in ms:
            k = np.sqrt(wt * kap(m, idx))
            dk = Dc * k[:, None]; dl = Dl * k[:, None]
            vk[m].append((dk.T @ dk).ravel()); blk[m][dof] += dk.T @ dl; aLk[m] += dl.T @ dl
        if spl_:
            es = (ES[idx] * np.sqrt(wt)[:, None, None]).transpose(0, 2, 1).reshape(-1, 9)
            ds = ((ci + np.arange(3))[:, None] * (nj + 2) + (cj + np.arange(3))[None, :]).ravel()
            sr.append(np.repeat(ds, 9)); sc.append(np.tile(ds, 9)); sv.append((es.T @ es).ravel()); bs[ds] += es.T @ l
        xc = (wt @ X[idx]) / wt.sum(); yc = (wt @ Y[idx]) / wt.sum()
        one = np.ones(len(idx)); om = (Gc.min() / Gc) ** 2
        loc = None
        for k in kinds:
            if k in 'pg':
                Q = np.stack([one, (X[idx] - xc) / h, (Y[idx] - yc) / h], 1)
                if k == 'g':
                    Q = Q * om[:, None]
            elif k == 'm':
                w4 = wt * om * om; xw = (w4 @ X[idx]) / w4.sum(); yw = (w4 @ Y[idx]) / w4.sum()
                Q = np.stack([one, om * (X[idx] - xw) / h, om * (Y[idx] - yw) / h], 1)
            else:
                if loc is None:
                    loc = local_xy(X[idx], Y[idx], Gc, wt, discs, h); bits = max(bits, loc[2].max() + 1)
                q = loc[0]; lab = loc[2]
                if k in 'kb':        # three rows a connected bit: k with the bit's own solution, b with x, y
                    Q = []
                    for c in range(lab.max() + 1):
                        on = (lab == c) * 1.0; wc = wt * on
                        for v in ((q[:, 0], q[:, 1]) if k == 'k' else (X[idx] - xc, Y[idx] - yc)):
                            Q.append(on * (v - (wc @ v) / wc.sum()))
                        Q.append(on)
                    Q = np.stack(Q, 1)
                    T = [ortho(Q[:, 3 * c:3 * c + 3], wt) for c in range(lab.max() + 1)]
                else:
                    Q = np.concatenate([one[:, None], q], 1)
            T = np.concatenate(T, 1) if k in 'kb' else ortho(Q, wt)
            Bc = (T * wt[:, None]).T @ Dc; rc = -(T * wt[:, None]).T @ Dl; m = Bc.shape[0]
            Br[k][0].append(np.repeat(nr[k] + np.arange(m), 18)); Br[k][1].append(np.tile(dof, m)); Br[k][2].append(Bc.ravel())
            rh[k].append(rc); nr[k] += m
        Bp[0].append(np.full(18, ncell)); Bp[1].append(dof); Bp[2].append(wt @ Dc); dLc.append(wt @ Dl); ncell += 1
    rows = np.concatenate(rows); cols = np.concatenate(cols)
    mk = lambda v: sp.csr_matrix((np.concatenate(v), (rows, cols)), shape=(2 * nn, 2 * nn))
    lw = (EL * np.sqrt(W)[:, None, None]).transpose(0, 2, 1).reshape(-1, nL)
    out = dict(N=len(discs), A=mk(vals), Ak={m: mk(vk[m]) for m in ms}, bl=bl, blk=blk, aLL=lw.T @ lw, aLk=aLk, npts=len(X),
               bits=int(bits), dLc=np.array(dLc),
               Bnet=sp.csr_matrix((np.concatenate(Bp[2]), (np.concatenate(Bp[0]), np.concatenate(Bp[1]))), shape=(ncell, 2 * nn)))
    for k in kinds:
        out['B' + k] = sp.csr_matrix((np.concatenate(Br[k][2]), (np.concatenate(Br[k][0]), np.concatenate(Br[k][1]))), shape=(nr[k], 2 * nn))
        out['r' + k] = np.concatenate(rh[k], 0)
    if spl_:
        out['AS'] = sp.csr_matrix((np.concatenate(sv), (np.concatenate(sr), np.concatenate(sc))), shape=(ns, ns)); out['bS'] = bs
    return out


def solve(asm, arm, fixed=()):
    """arm = 'S', or unknown set + rows + optional m and factor: 'Pp', 'Lg', 'Dh', 'Dh4', 'Dp2', 'Dh4*10', 'Dh0'"""
    N = asm['N']; aLL = asm['aLL'].copy(); nL = 7 * N
    mv = [b for b in range(N) if b not in fixed]
    m3 = np.array([3 * b + i for b in mv for i in range(3)]); fl = m3; ch = 3 * N + np.array(mv); sh = 4 * N + m3
    if arm == 'S':
        A = asm['AS']; bl = asm['bS']; B = None; st = 'L'
    else:
        st = arm[0]; k = arm[1]; A = asm['A']; bl = asm['bl']; B = asm['B' + k]; r = asm['r' + k]
        if len(arm) > 2:
            q = arm[2:].split('*'); m = int(q[0]); C = float(q[1]) if len(q) > 1 else 1.0
            A = A + C * asm['Ak'][m]; bl = bl + C * asm['blk'][m]; aLL = aLL + C * asm['aLk'][m]
    I = np.eye(nL)
    Tl = I[:, sh] if st in 'PD' else I[:, fl]
    Tf = {'P': np.zeros((nL, 0)), 'L': I[:, ch], 'D': np.concatenate([I[:, fl] - I[:, sh], I[:, ch]], 1)}[st]
    d = A.diagonal(); act = np.nonzero(d > 0)[0]; sc = 1 / np.sqrt(d[act]); S = sp.diags(sc)
    As = (S @ A[act][:, act] @ S).tocsr(); ba = bl[act] * sc[:, None]
    nf = Tf.shape[1]; n = len(act) + nf
    aff = Tf.T @ aLL @ Tf; sf = 1 / np.sqrt(np.diag(aff)) if nf else np.zeros(0); Tf = Tf * sf
    bb = np.vstack([ba @ Tl, Tf.T @ aLL @ Tl])
    if nf:
        col = sp.csr_matrix(ba @ Tf); As = sp.bmat([[As, col], [col.T, sp.csr_matrix(Tf.T @ aLL @ Tf)]]).tocsr()
    if B is not None:
        Bs = (B[:, act] @ S).tocsr()
        Bs = sp.hstack([Bs, sp.csr_matrix(-(r @ Tf))]).tocsr() if nf else Bs
        K = sp.bmat([[As, Bs.T], [Bs, None]]).tocsc(); rhs = np.vstack([-bb, r @ Tl])
    else:
        K = As.tocsc(); rhs = -bb
    lu = spl.splu(K); sol = lu.solve(rhs)
    for _ in range(3):
        sol = sol + lu.solve(rhs - K @ sol)
    Z = sol[:n]
    a0 = Tl.T @ aLL @ Tl
    R = a0 + bb.T @ Z + Z.T @ bb + Z.T @ (As @ Z)
    out = dict(R=R.tolist(), resid=float(np.abs(K @ sol - rhs).max()), n=int(n), m=int(K.shape[0] - n))
    if B is not None:
        tot = (asm['Bnet'][:, act] @ S) @ Z[:len(act)] + asm['dLc'] @ (Tl + Tf @ Z[len(act):])
        out['net'] = float(np.abs(tot).max()); out['lam'] = float(np.abs(sol[n:]).max())
    return out
