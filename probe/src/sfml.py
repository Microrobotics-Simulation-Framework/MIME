"""additive multilevel preconditioner (sum over nested lattices of P D^-1 P^T) for the model of sf.py.
Coarse functions are W^2 times coarser B-splines: the same weight at every level, so the spaces are nested exactly."""
import argparse, json, math
import numpy as np
import scipy.sparse as sp
import sf


CUT = 1e-12      # rig only: the line blocks are near-singular and their plain inverse is useless
NCUT = [0]
NCUTC = [0]


def prolong_1d(i0f, nf, i0c, nc):
    """coarse cubic B-spline (index M of nc+3) as a sum of fine ones (index m of nf+3)"""
    c = np.array([1, 4, 6, 4, 1]) / 8.0
    r, cc, v = [], [], []
    for M in range(nc + 3):
        for k in range(5):
            m = 2 * (i0c + M - 3) - i0f + 3 + k
            if 0 <= m < nf + 3:
                r.append(m); cc.append(M); v.append(c[k])
    return sp.coo_matrix((v, (r, cc)), shape=(nf + 3, nc + 3)).tocsr()


def lattice(P, h):
    R, ox, oy = P["R"], P["ox"], P["oy"]
    i0 = math.floor((-R - ox) / h) - 1
    i1 = math.ceil((R - ox) / h) + 1
    j0 = math.floor((-2 * R - oy) / h) - 1
    j1 = math.ceil((0.0 - oy) / h) + 1
    return i0, i1 - i0, j0, j1 - j0


def pcg(A, b, prec, tol, maxit, e0):
    x = np.zeros_like(b); r = b.copy(); z = prec(r); p = z.copy(); rz = r @ z; rz0 = rz; q = 0.0; hist = []
    for it in range(1, maxit + 1):
        Ap = A @ p; al = rz / (p @ Ap); x += al * p; r -= al * Ap; q += al * rz; hist.append(e0 - q)
        z = prec(r); rzn = r @ z
        if rzn <= tol * tol * rz0:
            break
        p = z + (rzn / rz) * p; rz = rzn
    return x, np.array(hist), it


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--R", type=float, default=2.6)
    ap.add_argument("--gap", type=float, default=-1.0)
    ap.add_argument("--ninv", type=int, default=8)
    ap.add_argument("--ncoarse", type=int, default=1, help="cells per radius of the coarsest level")
    ap.add_argument("--fx", type=float, default=0.37)
    ap.add_argument("--delta", type=float, default=0.412)
    ap.add_argument("--theta", type=float, default=0.0)
    ap.add_argument("--cells", action="store_true")
    ap.add_argument("--out", default="")
    g = ap.parse_args(argv)
    a, R = 1.0, g.R
    h = a / g.ninv
    cy = -R if g.gap < 0 else -g.gap - a
    cx = 0.0
    if g.theta != 0.0:
        th = math.radians(g.theta)
        cx, cy = (R - a - g.gap) * math.sin(th), -R + (R - a - g.gap) * math.cos(th)
    # the coarsest lattice fixes the origin, so that every level's lines contain the coarser level's
    P = dict(a=a, R=R, cx=cx, cy=cy, xstar=R * math.sin(math.radians(g.theta)), h=h, ox=g.fx * h, oy=-g.delta * h, blend="herm", plant=0.0,
             nxq=12, nyq=12, kd=0)
    if g.gap > 0:
        rho = a * R / (R - a)
        P["kd"] = max(0, math.ceil(math.log2(h / (0.25 * math.sqrt(2 * rho * g.gap))))) + (2 if g.theta != 0.0 else 0)
    K, Kue, Kee, info = sf.assemble(P)
    act = np.where(K.diagonal() > 0)[0]
    n = len(act) + 1
    A = sp.bmat([[K[act][:, act], sp.csr_matrix(Kue[act, :1])],
                 [sp.csr_matrix(Kue[act, :1].T), sp.csr_matrix(Kee[:1, :1])]]).tocsr()
    Bm = np.vstack([Kue[act, 1:], Kee[:1, 1:]])
    Kdd = Kee[1:, 1:]
    # levels
    def lines(M, gidx, nyp):
        """inverse blocks of M for all functions sharing an x index, and for all sharing a y index"""
        M = M.tocsr()
        blocks = []
        for key in (gidx // nyp, gidx % nyp):
            for v in np.unique(key):
                ii = np.where(key == v)[0]
                Bk = M[ii][:, ii].toarray()
                sc = 1 / np.sqrt(np.diag(Bk))
                lam, V = np.linalg.eigh(Bk * sc[:, None] * sc[None, :])
                keep = lam > CUT * lam[-1]
                NCUT[0] += int((~keep).sum())
                Vs = V[:, keep] * sc[:, None]
                blocks.append((ii, (Vs / lam[keep]) @ Vs.T))
        return blocks

    def cells(M, gidx, nxp, nyp):
        """inverse blocks of M for the 16 functions of every lattice cell (the live ones)"""
        M = M.tocsr()
        pos = -np.ones(nxp * nyp, dtype=int)
        pos[gidx] = np.arange(len(gidx))
        blocks = []
        for i in range(nxp - 3):
            for j in range(nyp - 3):
                idx = ((i + np.arange(4))[:, None] * nyp + (j + np.arange(4))[None, :]).ravel()
                ii = pos[idx]
                ii = ii[ii >= 0]
                if len(ii) == 0:
                    continue
                Bk = M[ii][:, ii].toarray()
                sc = 1 / np.sqrt(np.diag(Bk))
                lam, V = np.linalg.eigh(Bk * sc[:, None] * sc[None, :])
                keep = lam > CUT * lam[-1]
                NCUTC[0] += int((~keep).sum())
                Vs = V[:, keep] * sc[:, None]
                blocks.append((ii, (Vs / lam[keep]) @ Vs.T))
        return blocks

    cb = []
    if g.cells:
        l0 = lattice(P, h)
        cb.append(cells(K[act][:, act], act, l0[1] + 3, l0[3] + 3))
    lb = [lines(K[act][:, act], act, ny_ := lattice(P, h)[3] + 3)]
    levels = []          # (P_l restricted to active fine rows and live coarse columns, D_l^-1)
    hf = h
    i0, nx, j0, ny = lattice(P, hf)
    T = sp.identity((nx + 3) * (ny + 3), format="csr")
    Kf = K
    nlev = int(round(math.log2(g.ninv / g.ncoarse)))
    sizes = [len(act)]
    for l in range(nlev):
        hc = 2 * hf
        i0c = math.floor(i0 / 2) - 2; nxc = (i0 + nx) // 2 + 3 - i0c
        j0c = math.floor(j0 / 2) - 2; nyc = (j0 + ny) // 2 + 3 - j0c
        Px = prolong_1d(i0, nx, i0c, nxc)
        Py = prolong_1d(j0, ny, j0c, nyc)
        T = (T @ sp.kron(Px, Py, format="csr")).tocsr()
        Kc = (T.T @ K @ T).tocsr()
        dc = Kc.diagonal()
        live = np.where(dc > 0)[0]
        levels.append((T[act][:, live].tocsr(), 1.0 / dc[live]))
        lb.append(lines(Kc[live][:, live], live, nyc + 3))
        if g.cells:
            cb.append(cells(Kc[live][:, live], live, nxc + 3, nyc + 3))
        sizes.append(len(live))
        hf, i0, nx, j0, ny = hc, i0c, nxc, j0c, nyc
    dg = A.diagonal()

    def prec_ml(r):
        z = r / dg
        rs = r[:-1]
        for Pl, di in levels:
            z[:-1] += Pl @ (di * (Pl.T @ rs))
        return z

    def lsolve(blocks, r):
        z = np.zeros_like(r)
        for ii, Bi in blocks:
            z[ii] += Bi @ r[ii]
        return z

    def prec_ln(r):
        z = r / dg
        rs = r[:-1]
        z[:-1] = lsolve(lb[0], rs)
        for (Pl, di), bl in zip(levels, lb[1:]):
            z[:-1] += Pl @ lsolve(bl, Pl.T @ rs)
        return z

    def prec_cl(r):
        z = r / dg
        rs = r[:-1]
        z[:-1] = lsolve(cb[0], rs)
        for (Pl, di), bl in zip(levels, cb[1:]):
            z[:-1] += Pl @ lsolve(bl, Pl.T @ rs)
        return z

    def prec_j(r):
        return r / dg

    out = dict(n=n, sizes=sizes, args=vars(g), kd=P["kd"], ncut=NCUT[0])
    runs = [("ml", prec_ml), ("ln", prec_ln), ("jac", prec_j)]
    if g.cells:
        runs.append(("cl", prec_cl))
    out["ncutc"] = NCUTC[0]
    for nm, pr in runs:
        its, its10, S = [], [], []
        for k in range(3):
            x, hist, it = pcg(A, -Bm[:, k], pr, 1e-12, 20000, Kdd[k, k])
            its.append(it)
            its10.append(int(np.argmax(np.abs(hist - hist[-1]) <= 1e-10 * abs(hist[-1])) + 1))
            S.append(float(hist[-1]))
        out[nm] = dict(its=its, its10=its10, S=S)
    print(json.dumps(out))
    if g.out:
        open(g.out, "w").write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
