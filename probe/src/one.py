"""One soft body, a flat wall, viscous fluid; ONE face.
Solid: its own triangle mesh, every node place an unknown of its own (so the uniform shift, and every other move, is there).
Fluid: weighted lattice functions, zero on the wall AND on the body's face, plus one share a face node: on the face the fluid moves exactly as the mesh's straight edges do.
Volume rows: written as fluxes through the pieces' outlines; the face part is the exact area the edges sweep in the step (edges at mid-step).
A step minimises  dt/2 (2 mu D:D) + elastic + closing-gap law - push.  No inertia (steps are thousands of viscous times)."""
import numpy as np, scipy.sparse as sp, time, json
from geo import jit
import geo as G, space as Sp, model as M, law as La, carry as Ca, ref as Re
from solvek import Fac
from scipy.sparse.linalg import splu
GL = {n: tuple(z * .5 + (.5 if i == 0 else 0) for i, z in enumerate(np.polynomial.legendre.leggauss(n))) for n in (3, 4, 6, 8, 10, 12, 16)}
@jit
def node_shares(Y, X, Ph, dPh):
    """shares of the nodes Y (closed polygon, counter-clockwise, straight edges, linear between nodes) at X: (1/2) int phi_i n.r/r^3 ds / Phi, and gradients.  Phi: of all no-slip faces"""
    N, n = len(X), len(Y); S = np.zeros((N, n)); Sx = np.zeros((N, n)); Sy = np.zeros((N, n))
    for i in range(N):
        x, y = X[i]
        for j in range(n):
            k = (j + 1) % n; ex, ey = Y[k, 0] - Y[j, 0], Y[k, 1] - Y[j, 1]; L = np.hypot(ex, ey); tx, ty = ex / L, ey / L; nx, ny = -ty, tx; wx, wy = Y[j, 0] - x, Y[j, 1] - y; d = nx * wx + ny * wy; d = 1e-15 if abs(d) < 1e-15 else d; t1 = tx * wx + ty * wy; t2 = t1 + L; r1, r2 = np.hypot(d, t1), np.hypot(d, t2)
            I3 = (t2 * t2 - t1 * t1) / (r1 * r2 * (t2 * r1 + t1 * r2)) if t1 * t2 > 0 else (t2 / r2 - t1 / r1) / (d * d); q1, q2 = r1 ** -3, r2 ** -3; Tt = t2 * q2 - t1 * q1
            f = d * I3; fd = -(I3 + Tt); ft = d * (q2 - q1)                    # to d, to the shift along the edge
            J = (t2 * t2 - t1 * t1) / (r1 * r2 * (r1 + r2)) - t1 * I3; g = d * J / L; gd = (J - d * d * (q1 - q2) + t1 * (2 * I3 + Tt)) / L; gt = d / L * (L * q2 - I3)
            fx, fy, gx, gy = -.5 * (nx * fd + tx * ft), -.5 * (ny * fd + ty * ft), -.5 * (nx * gd + tx * gt), -.5 * (ny * gd + ty * gt); f *= .5; g *= .5
            S[i, j] += f - g; Sx[i, j] += fx - gx; Sy[i, j] += fy - gy; S[i, k] += g; Sx[i, k] += gx; Sy[i, k] += gy
        p = Ph[i]
        for j in range(n): S[i, j] /= p; Sx[i, j] = (Sx[i, j] - S[i, j] * dPh[i, 0]) / p; Sy[i, j] = (Sy[i, j] - S[i, j] * dPh[i, 1]) / p
    return S, Sx, Sy
def clip(P, D, lo, hi):
    """parameter interval of the segments P + t D, 0 < t < 1, inside the boxes lo, hi (broadcast)"""
    a, b = np.zeros(np.broadcast(P[..., 0], lo[..., 0]).shape), np.ones(np.broadcast(P[..., 0], lo[..., 0]).shape)
    for k in (0, 1):
        with np.errstate(all='ignore'): u, v = (lo[..., k] - P[..., k]) / D[..., k], (hi[..., k] - P[..., k]) / D[..., k]
        z = np.abs(D[..., k]) < 1e-14; out = (P[..., k] < lo[..., k]) | (P[..., k] > hi[..., k]); a = np.where(z, np.where(out, 2., a), np.maximum(a, np.minimum(u, v))); b = np.where(z, b, np.minimum(b, np.maximum(u, v)))
    return a, b
def cells(Y, wall, h, lo, hi, kap, beta, Kmax, rho, R):
    """a cell is halved while its size is over (length along the film over which the gap doubles or halves) / kap + beta x (distance to that place), for some place of the film; and over the body's own radius / rho + beta x distance to its face"""
    p, m = wall; tau = np.array([m[1], -m[0]]); u, g = (Y - p) @ tau, (Y - p) @ m; k = np.roll(np.arange(len(Y)), -1); low = (((Y[k] - Y) @ tau) > 0); e = np.flatnonzero(low); U, V = [], []
    for i in e: n = 9; t = np.arange(n) / n; U.append(u[i] + t * (u[k[i]] - u[i])); V.append(g[i] + t * (g[k[i]] - g[i]))
    U, V = np.concatenate(U), np.concatenate(V); o = np.argsort(U); U, V = U[o], V[o]; lg = np.log2(V); D = np.empty(len(U))
    for i in range(len(U)): f = np.abs(lg - lg[i]) >= 1; D[i] = np.abs(U[f] - U[i]).min() if f.any() else 1e9
    S = np.concatenate([p + U[:, None] * tau, p + U[:, None] * tau + V[:, None] * m, Y]); W = np.r_[D / kap, D / kap, np.full(len(Y), R / rho)]; I = np.stack(np.meshgrid(*[np.arange(int(np.floor(a / h - 1e-9)), int(np.ceil(b / h + 1e-9))) for a, b in zip(lo, hi)], indexing='ij'), -1).reshape(-1, 2); C = [I]; cap = False
    for l in range(Kmax + 1):
        H = h / 2 ** l; c = C[-1]; q = W < H; keep = np.zeros(len(c), bool)
        if not q.any(): break
        Sq, Wq = S[q], W[q]; m_ = (c + .5) * H
        for i in range(0, len(c), 512): r = np.maximum(np.abs(m_[i:i + 512, None] - Sq[None]) - H / 2, 0).max(2); keep[i:i + 512] = (Wq + beta * r < H * (1 - 1e-9)).any(1)
        if not keep.any(): break
        if l == Kmax: cap = True; break
        c = c[keep]; C.append((2 * c[:, None] + np.array([(0, 0), (0, 1), (1, 0), (1, 1)])[None]).reshape(-1, 2))
    return C, cap
class Step:
    """the fluid's space and forms about one set of face places Y (lattice frame)"""
    def __init__(s, sc, Y, o, tr=None):
        s.Y = Y; nf = s.nf = len(Y); k = np.roll(np.arange(nf), -1); poly = np.array([[0, 0, *p, *q, 0, 0] for p, q in zip(Y, Y[k])]); sc.body = [dict(kind='rigid', curves=[poly], c=Y.mean(0))]; g = s.g = sc.geom(); wall = (sc.f.X(np.zeros(2)), sc.f.v(np.array([0., 1.]))); s.f = sc.f
        C, s.cap = (None, False) if tr else cells(Y, wall, o['h'], sc.lo, sc.hi, o['kap'], o['beta'], int(o['Kmax']), o['rho'], sc.R); tr = s.tr = tr or Sp.Tree(C, o['h']); X, W, leaf, mat, F = Sp.quadrature(tr, g, o['qtol'], int(o['ng'])); s.X, s.W, s.leaf = X, W, leaf; Op = s.op = Sp.Ops(tr, X, W, leaf, mat, (F[0], F[1]), np.zeros((len(X), 2, 0)), np.zeros((len(X), 2, 2, 0))); n = s.n = tr.n; mu = o['mu']; gp, dp, bp = Op.gp, Op.dp, Op.bp; np_ = s.np = len(Op.gl); s.piece = np.full(len(tr.leaf), -1); s.piece[Op.gl] = np.arange(np_); s.Hp = tr.h / 2. ** tr.lev[Op.gl]
        b = np.repeat(np.arange(np_), np.diff(gp)); s.b = b; A = np.bincount(b, W); s.A = A; c = np.stack([np.bincount(b, W * X[:, i]) / A for i in (0, 1)], 1); z = X - c[b]; Q = np.array([[np.bincount(b, W * z[:, i] * z[:, j]) for j in (0, 1)] for i in (0, 1)]).transpose(2, 0, 1); ev, V = np.linalg.eigh(Q); s.c = c; s.R = V / np.sqrt(np.maximum(ev, 1e-300) / A[:, None])[:, None, :]          # rows 1, and two along the piece's own axes, of unit mean square
        I, J, Z = Sp._stiff(gp, dp, bp, Op.D, Op.V, Op.Gx, Op.Gy, np.zeros(len(W)), M.dev(np.full(len(W), mu)) * W[:, None, None], n); All = sp.csr_matrix((Z, (I, J)), (2 * n, 2 * n)); All = All + sp.tril(All, -1).T
        Aln = np.zeros((2 * n, 2 * nf)); Ann = np.zeros((2 * nf, 2 * nf)); Bv = np.zeros((3 * np_, 2 * nf)); BI, BJ, BZ = [], [], []; s.dv = np.zeros((np_, 2 * nf)); dvl = []
        for a in range(0, np_, 48):
            e = min(a + 48, np_); r = slice(gp[a], gp[e]); S, Sx, Sy = node_shares(Y, X[r], F[0][r], F[1][r]); w = W[r]; wx, wy = w[:, None] * Sx, w[:, None] * Sy; xx, yy, xy = Sx.T @ wx, Sy.T @ wy, Sy.T @ wx; Ann[:nf, :nf] += mu * (2 * xx + yy); Ann[nf:, nf:] += mu * (2 * yy + xx); Ann[:nf, nf:] += mu * xy; Ann[nf:, :nf] += mu * xy.T      # (u_x: 2 dx dx + dy dy; cross: dy u_x dx u_y)
            for q in range(a, e):
                N = gp[q + 1] - gp[q]; m = dp[q + 1] - dp[q]; d = Op.D[dp[q]:dp[q + 1]]; sl = slice(bp[q], bp[q + 1]); v, gx, gy = Op.V[sl].reshape(N, m), Op.Gx[sl].reshape(N, m), Op.Gy[sl].reshape(N, m); l = slice(gp[q] - gp[a], gp[q + 1] - gp[a]); X1, Y1 = wx[l], wy[l]; ww = w[l]
                gXx, gYy = gx.T @ X1, gy.T @ Y1; Aln[d, :nf] += mu * (2 * gXx + gYy); Aln[d + n, nf:] += mu * (2 * gYy + gXx); Aln[d, nf:] += mu * (gy.T @ X1); Aln[d + n, :nf] += mu * (gx.T @ Y1); vv = ww @ v; sv = ww @ S[l]
                for i in (0, 1): BI.append(np.full(2 * m, 3 * q + 1 + i)); BJ.append(np.r_[d, d + n]); BZ.append(-np.r_[s.R[q, 0, i] * vv, s.R[q, 1, i] * vv]); Bv[3 * q + 1 + i, :nf] = -s.R[q, 0, i] * sv; Bv[3 * q + 1 + i, nf:] = -s.R[q, 1, i] * sv
                s.dv[q, :nf] = X1.sum(0); s.dv[q, nf:] = Y1.sum(0); dvl.append((np.full(2 * m, q), np.r_[d, d + n], np.r_[ww @ gx, ww @ gy]))
        s.dvl = sp.csr_matrix((np.concatenate([q[2] for q in dvl]), (np.concatenate([q[0] for q in dvl]), np.concatenate([q[1] for q in dvl]))), (np_, 2 * n)); s.All, s.Aln, s.Ann = All, Aln, Ann; s.outline(sc, BI, BJ, BZ, Bv, o)
    def rows_at(s, q, X): z = X - s.c[q]; return np.stack([np.ones(len(X)), *np.einsum('qi,qij->qj', z, s.R[q]).T])
    def outline(s, sc, BI, BJ, BZ, Bv, o):
        """fluxes through the straight parts of the pieces' outlines: every part between two cells once, for both with opposite signs; the open ends"""
        tr = s.tr; lf = np.flatnonzero(tr.leaf); H = tr.h / 2. ** tr.lev[lf]; a = tr.ij[lf] * H[:, None]; P, D, c1, c2, Nn = [], [], [], [], []
        for ax in (0, 1):
            for sg in (0, 1):
                p = a.copy(); p[:, ax] += sg * H; d = np.zeros_like(a); d[:, 1 - ax] = H; mid = p + .5 * d; mid[:, ax] += (1e-6 if sg else -1e-6) * H; nb = tr.locate(mid); own = nb >= 0; nbl = nb >= 0; ok = nbl & np.where(nbl, tr.leaf[nb], False) & ((tr.lev[nb] < tr.lev[lf]) | ((tr.lev[nb] == tr.lev[lf]) & (sg == 1))); nn = np.zeros(2); nn[ax] = 1. if sg else -1.; P.append(p[ok]); D.append(d[ok]); c1.append(lf[ok]); c2.append(nb[ok]); Nn.append(np.tile(nn, (ok.sum(), 1)))
        P, D, c1, c2, Nn = [np.concatenate(z) for z in (P, D, c1, c2, Nn)]; box = sc.box[0][0]
        lo, hi = np.zeros(len(P)), np.ones(len(P))                              # inside the container: right of each of its sides
        for q in box:
            e = q[4:6] - q[2:4]; n = np.array([e[1], -e[0]]); f0, f1 = (P - q[2:4]) @ n, D @ n
            with np.errstate(all='ignore'): t = -f0 / f1
            lo = np.where(f1 > 1e-14, np.maximum(lo, t), np.where((abs(f1) <= 1e-14) & (f0 < 0), 2., lo)); hi = np.where(f1 < -1e-14, np.minimum(hi, t), hi)
        k = hi > lo + 1e-14; P, D, c1, c2, Nn = [z[k] for z in (P + lo[:, None] * D, (hi - lo)[:, None] * D, c1, c2, Nn)]; O2 = []
        for (n, p, q) in sc.open:
            d = q - p; A_, B_ = clip(p[None], d[None], a, a + H[:, None]); k = B_ > A_ + 1e-14; P = np.r_[P, p + A_[k, None] * d]; D = np.r_[D, (B_ - A_)[k, None] * d]; c1 = np.r_[c1, lf[k]]; c2 = np.r_[c2, np.full(k.sum(), -1)]; L = np.hypot(*d); Nn = np.r_[Nn, np.tile([-d[1] / L, d[0] / L], (k.sum(), 1))]; O2.append(n)
        # cut on the body's face
        Y = s.Y; E = np.roll(Y, -1, 0) - Y; ylo, yhi = Y.min(0), Y.max(0); Q, V, k1, k2, NN = [], [], [], [], []; near = (np.minimum(P, P + D) <= yhi).all(1) & (np.maximum(P, P + D) >= ylo).all(1)
        Q, V, k1, k2, NN = [P[~near]], [D[~near]], [c1[~near]], [c2[~near]], [Nn[~near]]
        for i in np.flatnonzero(near):
            w = Y - P[i]; den = D[i, 0] * E[:, 1] - D[i, 1] * E[:, 0]
            with np.errstate(all='ignore'): t = (w[:, 0] * E[:, 1] - w[:, 1] * E[:, 0]) / den; u = (w[:, 0] * D[i, 1] - w[:, 1] * D[i, 0]) / den
            t = np.sort(t[(abs(den) > 1e-300) & (u >= 0) & (u < 1) & (t > 0) & (t < 1)]); t = np.r_[0, t, 1]; A_, B_ = t[:-1], t[1:]; k = B_ > A_ + 1e-13; A_, B_ = A_[k], B_[k]; x = P[i] + (.5 * (A_ + B_))[:, None] * D[i]; k = s.g.mat(x) == -1; m = k.sum(); Q.append(P[i] + A_[k, None] * D[i]); V.append((B_ - A_)[k, None] * D[i]); k1.append(np.full(m, c1[i])); k2.append(np.full(m, c2[i])); NN.append(np.tile(Nn[i], (m, 1)))
        P, D, c1, c2, Nn = [np.concatenate(z) for z in (Q, V, k1, k2, NN)]
        # halved until a Gauss rule on the wall weight and on 1/Phi agrees with its halves
        t, w = GL[8]; done = []
        def val(P, D, c): X = (P[:, None] + t[None, :, None] * D[:, None]).reshape(-1, 2); F = s.g.fields(X, np.full(len(X), -1)); hh = np.repeat(tr.h / 2. ** tr.lev[c], len(t)); f = np.stack([1 / (1 + hh * F[0]), F[2][:, 0]], 1).reshape(len(P), len(t), 2); return np.einsum('q,iqk->ik', w, f)
        for lev in range(9):
            if not len(P): break
            v0 = val(P, D, c1); v1, v2 = val(P, D / 2, c1), val(P + D / 2, D / 2, c1); ok = (np.abs(.5 * (v1 + v2) - v0) < o['ltol']).all(1) | (lev == 8); done.append([z[ok] for z in (P, D, c1, c2, Nn)]); k = ~ok; P, D, c1, c2, Nn = np.r_[P[k], P[k] + D[k] / 2], np.r_[D[k] / 2, D[k] / 2], np.r_[c1[k], c1[k]], np.r_[c2[k], c2[k]], np.r_[Nn[k], Nn[k]]
        P, D, c1, c2, Nn = [np.concatenate(z) for z in zip(*done)]; od = np.argsort(c1, kind='stable'); P, D, c1, c2, Nn = [z[od] for z in (P, D, c1, c2, Nn)]; q1, q2 = s.piece[c1], np.where(c2 >= 0, s.piece[c2], -1); m = len(P); s.lost = float(np.hypot(*D[(q1 < 0) | ((c2 >= 0) & (q2 < 0))].T).sum()); X = (P[:, None] + t[None, :, None] * D[:, None]).reshape(-1, 2); W = (np.hypot(*D.T)[:, None] * w).ravel(); leaf = np.repeat(c1, len(t)); F = s.g.fields(X, np.full(len(X), -1)); Op = Sp.Ops(tr, X, W, leaf, np.full(len(X), -1), (F[0], F[1]), np.zeros((len(X), 2, 0)), np.zeros((len(X), 2, 2, 0))); n, nf = s.n, s.nf; sid = np.repeat(np.arange(m), len(t)); s.out = np.zeros(2 * nf); s.outl = np.zeros(2 * n)
        for g in range(len(Op.gl)):
            r = slice(Op.gp[g], Op.gp[g + 1]); N = r.stop - r.start; md = Op.dp[g + 1] - Op.dp[g]; d = Op.D[Op.dp[g]:Op.dp[g + 1]]; v = Op.V[Op.bp[g]:Op.bp[g + 1]].reshape(N, md); S = node_shares(s.Y, X[r], F[0][r], F[1][r])[0]; sr = sid[r]
            for side, qq in ((1., q1), (-1., q2)):
                for q in np.unique(qq[sr]):
                    if q < 0: continue
                    z = qq[sr] == q; rk = s.rows_at(np.full(z.sum(), q), X[r][z]) * W[r][z] * side; nx, ny = Nn[sr[z]].T
                    for k in range(3): a0, a1 = rk[k] * nx, rk[k] * ny; BI.append(np.full(2 * md, 3 * q + k)); BJ.append(np.r_[d, d + n]); BZ.append(np.r_[a0 @ v[z], a1 @ v[z]]); Bv[3 * q + k, :nf] += a0 @ S[z]; Bv[3 * q + k, nf:] += a1 @ S[z]
            z = c2[sr] < 0
            if z.any(): a0, a1 = W[r][z] * Nn[sr[z], 0], W[r][z] * Nn[sr[z], 1]; s.outl[d] += a0 @ v[z]; s.outl[d + n] += a1 @ v[z]; s.out[:nf] += a0 @ S[z]; s.out[nf:] += a1 @ S[z]
        s.Bl = sp.csr_matrix((np.concatenate(BZ), (np.concatenate(BI), np.concatenate(BJ))), (3 * s.np, 2 * n)); s.Bv = Bv; s.nseg = m
        # the body's face, edge by edge and cell by cell: int r_k phi_i dt
        i, c = [], []; A, B = [], []; hi_ = a + H[:, None]
        for j in range(nf):
            A_, B_ = clip(Y[j][None], E[j][None], a, hi_); k = B_ > A_ + 1e-14; i.append(np.full(k.sum(), j)); c.append(lf[k]); A.append(A_[k]); B.append(B_[k])
        i, c, A, B = [np.concatenate(z) for z in (i, c, A, B)]; s.cover = float(abs(np.bincount(i, B - A, nf) - 1).max()); q = s.piece[c]; s.lostf = float(((B - A) * np.hypot(*E[i].T))[q < 0].sum()); k = q >= 0; i, q, A, B = i[k], q[k], A[k], B[k]; t, w = GL[3]; tt = A[:, None] + t * (B - A)[:, None]; ww = w * (B - A)[:, None]; x = Y[i][:, None] + tt[..., None] * E[i][:, None]; rk = s.rows_at(np.repeat(q, 3), x.reshape(-1, 2)).reshape(3, len(i), 3); s.fi, s.fq = i, q; s.f1 = np.einsum('kqt,qt->kq', rk, ww * tt); s.f0 = np.einsum('kqt,qt->kq', rk, ww * (1 - tt)); s.film = np.zeros(s.np, bool); p, m_ = s.f.X(np.zeros(2)), s.f.v(np.array([0., 1.])); g_ = (s.Y - p) @ m_; lo = g_.min(); s.film[np.unique(q[(np.maximum(g_[i], np.roll(g_, -1)[i]) < 4 * lo + 8 * o['s'])])] = True
    def face(s, Ym):
        """rows on the face nodes' velocity, edges of the mid-step places Ym (nf, 2); outward from the fluid"""
        e = np.roll(Ym, -1, 0) - Ym; i, q = s.fi, s.fq; j = (i + 1) % s.nf; nx, ny = -e[i, 1], e[i, 0]; nf = s.nf; R, C, V = [], [], []
        for k in range(3):
            for f, a in ((s.f0[k], i), (s.f1[k], j)): R += [3 * q + k, 3 * q + k]; C += [a, a + nf]; V += [f * nx, f * ny]
        return s.Bv + sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), (3 * s.np, 2 * nf)).toarray()
def swept_tangent(S, v, p, c):
    """derivatives of the swept-area rows: J (2nf, 2nf), the change of the pressure's force on the nodes with their move; Q (rows, 2nf), the change of the rows' face part; c = dt / 2"""
    i, q = S.fi, S.fq; nf = S.nf; j = (i + 1) % nf; P0 = sum(p[3 * q + k] * S.f0[k] for k in range(3)); P1 = sum(p[3 * q + k] * S.f1[k] for k in range(3)); R, C, V = [], [], []
    for a, P in ((i, P0), (j, P1)):
        for r, cc, z in ((a, j + nf, -c * P), (a, i + nf, c * P), (a + nf, j, c * P), (a + nf, i, -c * P)): R.append(r); C.append(cc); V.append(z)
    J = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), (2 * nf, 2 * nf)); R, C, V = [], [], []
    for k in range(3):
        ux, uy = [S.f0[k] * v[i, a] + S.f1[k] * v[j, a] for a in (0, 1)]
        for cc, z in ((j + nf, -c * ux), (i + nf, c * ux), (j, c * uy), (i, -c * uy)): R.append(3 * q + k); C.append(cc); V.append(z)
    return J, sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), (3 * S.np, 2 * nf))
def elastic_exact(B, x):
    """second derivative of the mesh's elastic energy as it is (not made positive)"""
    f = B.F(x); n = len(x); J = f[:, 0] * f[:, 3] - f[:, 1] * f[:, 2]; c = np.stack([f[:, 3], -f[:, 2], -f[:, 1], f[:, 0]], 1); ls = np.log(J); G_, lam = B.G, B.lam          # energy G/2 (f.f - 2 - 2 ln J) + lam/2 ln^2 J
    H = G_ * np.eye(4) + ((G_ + lam * (1 - ls)) / J ** 2)[:, None, None] * c[:, :, None] * c[:, None, :] + ((lam * ls - G_) / J)[:, None, None] * Ca.D2J; Z = sp.csr_matrix((len(f), n)); Q = [sp.hstack([B.D0[j], Z], format='csr') if i == 0 else sp.hstack([Z, B.D0[j]], format='csr') for i in (0, 1) for j in (0, 1)]
    return sum(Q[a].T @ sp.diags(B.A0 * H[:, a, b]) @ Q[b] for a in range(4) for b in range(4)).tocsr()
def shoelace(Y): Z = np.roll(Y, -1, 0); return .5 * float((Y[:, 0] * Z[:, 1] - Y[:, 1] * Z[:, 0]).sum())
def rigid_basis(n0, y, nf):
    """the node moves written as one rigid motion (shift, turn about the mean place) + moves with three components held at zero (the top-most place of a list fixed once, and one near the middle): same space, but a rigid motion no longer stands on differences of large elastic numbers"""
    Nn = len(y); c = y.mean(0); i0 = nf // 2; i1 = int(np.argmin(((y - c) ** 2).sum(1))); w = y[i1] - y[i0]; k = int(abs(w[0]) > abs(w[1])); pin = np.array([i0, Nn + i0, k * Nn + i1]) + n0; N = n0 + 2 * Nn; one_ = np.ones(Nn); z = 0 * one_; q = y - c; V = [np.r_[one_, z], np.r_[z, one_], np.r_[-q[:, 1], q[:, 0]]]; keep = np.ones(N, bool); keep[pin] = False
    return sp.csr_matrix((np.r_[np.ones(keep.sum()), np.concatenate(V)], (np.r_[np.flatnonzero(keep), np.tile(n0 + np.arange(2 * Nn), 3)], np.r_[np.flatnonzero(keep), np.repeat(pin, 2 * Nn)])), (N, N))
class Saddle:
    def __init__(s, K, B, T=None, exact=None):
        s.T = T; K = K if T is None else (T.T @ K @ T).tocsr(); B = B if T is None else (B @ T).tocsr()
        d = np.abs(K.diagonal()); d = np.where(d > 0, 1 / np.sqrt(np.maximum(d, 1e-300)), 0.); s.i = np.flatnonzero(d); d = d[s.i]; s.d = d; D = sp.diags(d); K = (D @ K[s.i][:, s.i] @ D).tocsr(); G = (B[:, s.i] @ D).tocsr(); g = np.sqrt(np.asarray(G.multiply(G).sum(1)).ravel()); s.k = np.flatnonzero(g > 1e-300); s.g = g[s.k]; G = sp.diags(1 / s.g) @ G[s.k]; s.M = sp.bmat([[K, G.T], [G, None]], format='csr'); n, m = len(s.i), len(s.k); s.nk = n; s.sh = sp.diags(np.r_[np.full(n, 1e-11), np.full(m, -1e-12)]); s.F = Fac((s.M + s.sh).tocsr(), -2); s.lu = None; s.shape = B.shape; s.Mt = s.M
        if exact is not None: K2, B2 = exact; s.Mt = sp.bmat([[D @ K2[s.i][:, s.i] @ D, G.T], [sp.diags(1 / s.g) @ (B2[:, s.i] @ D).tocsr()[s.k], None]], format='csr')
    def __call__(s, r, c):
        r = r if s.T is None else s.T.T @ r
        R = np.r_[s.d * r[s.i], c[s.k] / s.g]; sc = max(np.linalg.norm(R), 1e-300); z, s.res = s.gmres(R, sc, lambda q: s.F(q[:, None])[:, 0], 30)
        if s.res > 1e-3:                                                  # the symmetric factor's fixed pivots lost digits: once with row exchanges
            try:
                if s.lu is None: s.lu = splu((s.M + s.sh * .1).tocsc())
                z2, q = s.gmres(R, sc, s.lu.solve, 10); z, s.res = (z2, q) if q < s.res else (z, s.res)
            except MemoryError: pass
        a = np.zeros(s.shape[1]); a[s.i] = s.d * z[:s.nk]; p = np.zeros(s.shape[0]); p[s.k] = z[s.nk:] / s.g; return a if s.T is None else s.T @ a, p
    def gmres(s, R, sc, f, m, tol=1e-6):
        """right-preconditioned, one cycle of at most m, restarted once from the true residual"""
        z = np.zeros(len(R)); s.n_it = 0
        for cyc in (0, 1, 2):
            e = R - s.Mt @ z; be = np.linalg.norm(e); q0 = be / sc
            if q0 < tol: break
            V = [e / be]; Z = []; H = np.zeros((m + 1, m)); best = None
            for j in range(m):
                Z.append(f(V[j])); w = s.Mt @ Z[j]
                for _ in (0, 1):
                    for i in range(j + 1): h = V[i] @ w; H[i, j] += h; w = w - h * V[i]
                H[j + 1, j] = np.linalg.norm(w); g = np.zeros(j + 2); g[0] = be; y, *_ = np.linalg.lstsq(H[:j + 2, :j + 1], g, rcond=None); q = np.linalg.norm(g - H[:j + 2, :j + 1] @ y) / sc; s.n_it += 1
                if q < .3 * tol or H[j + 1, j] < 1e-15 * abs(H[:j + 1, j]).max(): break
                V.append(w / H[j + 1, j])
            z2 = z + sum(c * v for c, v in zip(y, Z)); q1 = np.linalg.norm(R - s.Mt @ z2) / sc
            if q1 < q0: z = z2
            if not q1 < .1 * q0: break
        return z, float(np.linalg.norm(R - s.Mt @ z) / sc)
    def free(s): s.F.free()
def side_load(X, m, R):
    """horizontal load without a moment about the lowest point: m (1 - c (y - R)), sum 1"""
    y = X[:, 1] - X[:, 1].min(); c = (m @ y) / (m @ (y * (y - R))); f = m * (1 - c * (y - R)); return f / f.sum()
DEF = dict(R=6., G=1., nu=.3, bR=.2, sig=.1, p0r=10., Hs=1., Hbmax=.05, grow=.3, Hmax=.12, half=1.3, g0d=1., mu=1., law='law', steps=400, dt0=.02, grow_t=1.15, dtmax=1e9, dtev=1e9, gopen=14., tend=8., release=0., pull=.2, side=0., sidet=0., h=1., kap=8., beta=.5, rho=1.6, Kmax=9, qtol=1e-4, ltol=1e-7, ng=6, ox=.37, oy=.21, rot=0., nit=40, npass=3, rb=0, posf=1, mid=1, xtol=2e-5, ptol=3e-2, budget=3000., log=1, wide=2.2, high=3.2, swept=1, load='', save='')
def stats_(*a):
    """contact numbers; not a number while the pressure has no peak near the middle yet (reading only)"""
    try: return La.stats(*a)
    except TypeError: return {k: float('nan') for k in ('load', 'beff', 'bhalf', 'peak', 'gc', 'xc')}
def run(o):
    import cases25 as C; t0 = time.time(); b, P, pm, dep, s_, p0 = Re.params(o); Hc = min(o['Hs'] * s_, o['Hbmax'] * b); R = o['R']; X, T, loop, E = La.graded_disc(R, Hc, o['half'] * b, o['grow'], o['Hmax'] * R); lam = 2 * o['G'] * o['nu'] / (1 - 2 * o['nu']); ts = 4 * o['mu'] * b ** 3 / (P * (2.4 * s_) ** 2); o = dict(o, s=s_)
    Xw = X + [0, o['g0d'] * dep]; case = dict(eq='ns', rho=1., box=C.box(-o['wide'] * R, o['wide'] * R, 0., o['high'] * R, left='t', right='t', top='t'), bodies=[C.rigid(C.disc((0., R), R)) if hasattr(C, 'rigid') else dict(kind='rigid', curves=[C.disc((0., R), R)], c=np.array([0., R]))]); sc = M.Scene(case, (o['ox'], o['oy'], o['rot']), dict(M.OPT, h=o['h'])); sc.R = R; f = sc.f; X = f.X(Xw); B = Ca.Body(X, T, [loop], np.zeros(T.shape), o['G'], lam, 1., None, 0.); L = La.Law(X, E, [(f.X(np.zeros(2)), f.v(np.array([0., 1.])))], p0, s_, 6, o['law']); nf, Nn = len(loop), len(X); m = np.bincount(T.ravel(), np.repeat(B.A0 / 3, 3), Nn); m /= m.sum(); fs = side_load(Xw, m, R); x = X.copy(); t = 0.; dt = o['dt0'] * ts; Hh = []; v = np.zeros((Nn, 2)); stop = 'end'; info = dict(b=b, P=P, pm=pm, depth=dep, s=s_, p0=p0, tstar=ts, nodes=Nn, faces=nf); print(info, flush=True)
    class FL:
        def __init__(z): z.p0, z.s, z.w, z.N = p0, s_, L.w, L.N
        def gaps(z, y): return L.gaps(f.X(y))
    ang = 0.; done = 0; kk = 0
    if o['load']: q = np.load(o['load']); x, v, t, dt, ang, done, kk = q['x'], q['v'], float(q['t']), float(q['dt']), float(q['ang']), int(q['done']), int(q['kk'])
    Ee = B.energy(B.F(x)) + L.energy(x)
    for k in range(kk, int(o['steps'])):
        if k:
            ev = o['release'] or (o['sidet'] if o['side'] else 0.); nt = ev if ev > t / ts + 1e-12 else 0.; dt = min(dt * o['grow_t'], (o['dtev'] if done else o['dtmax']) * ts)
            if ev and not done and t / ts >= ev - 1e-12: dt = o['dt0'] * ts; done = 1
            elif nt and t + dt > nt * ts * (1 - 1e-9): dt = nt * ts - t
        t += dt; on = 1. if not o['release'] or t <= o['release'] * ts * (1 + 1e-12) else -o['pull']; fh = f.v(np.array([1., 0.])) * (o['side'] * P if t > o['sidet'] * ts * (1 + 1e-12) else 0.); fv = f.v(np.array([0., -P * on])); push = np.r_[fs * fh[0] + m * fv[0], fs * fh[1] + m * fv[1]]; tq = time.time(); dn = dt * v; dn = dn * L.reach(x, dn); y = x; hist = []; res = 0.; ps = 0; ta = 0.; E0 = Ee; npass = int(o['npass'])
        for pas in range(npass):
            tz = time.time(); Yg = x[:nf] + .5 * o['mid'] * dn[:nf]; S = Step(sc, Yg, o, S.tr if pas > 1 else None); ta += time.time() - tz; n = S.n; N = 2 * n + 2 * Nn; fn = np.r_[np.arange(nf), Nn + np.arange(nf)] + 2 * n
            Pf = sp.csr_matrix((np.ones(2 * nf), (np.arange(2 * nf), fn)), (2 * nf, N)); A = sp.bmat([[S.All, None], [None, sp.csr_matrix((2 * Nn, 2 * Nn))]], format='csr'); Z = sp.coo_matrix(S.Aln); A = A + sp.csr_matrix((Z.data, (Z.row, fn[Z.col])), (N, N)) + sp.csr_matrix((Z.data, (fn[Z.col], Z.row)), (N, N)) + Pf.T @ sp.csr_matrix(S.Ann) @ Pf; rel = sp.csr_matrix((np.ones(2 * Nn), (np.arange(2 * Nn), 2 * n + np.arange(2 * Nn))), (2 * Nn, N))
            rows = lambda d: sp.hstack([S.Bl, sp.csr_matrix((3 * S.np, 2 * Nn))], format='csr') + sp.csr_matrix(S.face(x[:nf] + .5 * d if o['swept'] else Yg)) @ Pf
            en = lambda a_, y_: .5 * a_ @ (A @ a_) - push @ a_[2 * n:] + (B.energy(B.F(y_)) + L.energy(y_) - E0) / dt
            a = np.zeros(N); p = np.zeros(3 * S.np); Bq = rows(dn[:nf]); last = np.inf; fresh = pas == 0; AA = []; bad = False; tol = o['xtol'] if pas == npass - 1 else o['ptol']
            if pas: a[2 * n:] = (y - x).T.ravel() / dt
            else: e = en(a, x)
            for it in range(int(o['nit'])):
                ge, Rm = Re.elastic(B, y); gl, Rl = L.deriv(y); g = A @ a; g[2 * n:] += ge + gl - push; Hl = Rl.T @ Rl if Rl is not None else sp.csr_matrix((2 * Nn,) * 2)
                pic = not fresh and (last > 1e-2 or bad)                    # far from the answer: made-positive matrix with mixing; near it: the exact tangent
                if fresh or pic: K = (A + dt * (rel.T @ (Rm.T @ Rm + Hl) @ rel)).tocsr(); Sd = Saddle(K, Bq)
                else:
                    J_, Q_ = swept_tangent(S, a[2 * n:].reshape(2, -1).T[:nf], p, .5 * dt * o['swept']); K0 = (A + dt * (rel.T @ (elastic_exact(B, y) + Hl) @ rel)).tocsr(); J_ = Pf.T @ J_ @ Pf; Sd = Saddle((A + dt * (rel.T @ (Rm.T @ Rm + Hl) @ rel)).tocsr() if o['posf'] else (K0 + .5 * (J_ + J_.T)).tocsr(), Bq, None, ((K0 + J_).tocsr(), (Bq + Q_ @ Pf).tocsr()))
                da, dp_ = Sd(-g - Bq.T @ p, -(Bq @ a)); p = p + dp_; Sd.free(); res = max(res, Sd.res); dv = da[2 * n:].reshape(2, -1).T; ps += 1; q = float(np.abs(dt * dv).max() / s_); hist.append(q)
                if fresh:                                                    # rows fixed: the convex potential must fall
                    st = L.reach(y, dt * dv); slope = g @ da
                    while st > 1e-10:
                        y1 = y + st * dt * dv; e1 = en(a + st * da, y1) if np.isfinite(B.energy(B.F(y1))) else np.inf
                        if e1 <= e + 1e-4 * st * slope + 1e-13 * abs(e) + 1e-13 * P * dep / dt: break
                        st /= 2
                    a = a + st * da; y = x + dt * a[2 * n:].reshape(2, -1).T; e = en(a, y); fresh = not (st > .99 and q < .3)
                else:                                                        # full Newton steps with the rows on the swept area
                    bad = bad or (not pic and q > 2 * last); AA = (AA + [(a, da)])[-6 if pic else -1:]; an = a + da
                    if len(AA) > 1:
                        dF = np.stack([(AA[i + 1][1] - AA[i][1])[2 * n:] for i in range(len(AA) - 1)], 1); c_ = np.linalg.lstsq(dF, da[2 * n:], rcond=1e-10)[0]; an = an - sum(c_[i] * (AA[i + 1][0] - AA[i][0] + AA[i + 1][1] - AA[i][1]) for i in range(len(c_)))
                    w = an - a; mv_ = dt * w[2 * n:].reshape(2, -1).T; st = L.reach(y, mv_)
                    while not np.isfinite(B.energy(B.F(y + st * mv_))): st /= 2
                    if st < 1: AA = []
                    a = a + st * w; y = x + dt * a[2 * n:].reshape(2, -1).T
                    if st == 1 and q < tol: break
                if not fresh and o['swept']: Bq = rows((y - x)[:nf])
                last = q
            else: stop = 'no convergence at step %d' % k; break
            dn = y - x; hist.append('|')
        Bq = rows((y - x)[:nf]); vn = a[2 * n:]; r = Bq @ a; nn = np.r_[vn[:nf], vn[Nn:Nn + nf]]; u = a[:2 * n]; sw = dt * float(r[::3] @ np.zeros(S.np)) ; Yn = y[:nf]; dA = shoelace(Yn) - shoelace(x[:nf]); out = dt * float(S.outl @ u + S.out @ nn); f3 = 3 * np.flatnonzero(S.film)
        e_ = np.roll(.5 * (x + y)[:nf], -1, 0) - .5 * (x + y)[:nf]; w_ = .5 * (np.roll(vn.reshape(2, -1).T[:nf], -1, 0) + vn.reshape(2, -1).T[:nf]); film = np.zeros(nf, bool); film[np.unique(S.fi[S.film[S.fq]])] = True; sq = dt * float(np.abs((w_[:, 0] * -e_[:, 1] + w_[:, 1] * e_[:, 0])[film]).sum())
        div = np.asarray(S.dvl @ u).ravel() + S.dv @ nn                         # the same field's divergence by the volume rule: an independent look
        En = B.energy(B.F(y)) + L.energy(y); wk = dt * float(push @ vn); dis = dt * float(a @ (A @ a)); gl = L.deriv(y)[0]; ge = Re.elastic(B, y, False)[0]; ff = -(A @ a + Bq.T @ p)[2 * n:]; mv = f.v(np.array([0., 1.])); mh = f.v(np.array([1., 0.])); vt = lambda q, w: float(w[0] * q[:Nn].sum() + w[1] * q[Nn:].sum()); xw = f.x(y); st_ = stats_(f.x(X), xw, FL(), P, b, pm) if o['law'] != 'off' else {}
        c = lambda z: m @ z; cx, cy = c(x), c(y); zx, zy = x - cx, y - cy; ang += float(np.arctan2(m @ (zx[:, 0] * zy[:, 1] - zx[:, 1] * zy[:, 0]), m @ (zx * zy).sum(1))); g_ = L.gaps(y)[0]
        Hh.append(dict(st_, t=t / ts, dt=dt / ts, share=-vt(gl, mv) / P, film=vt(ff, mv) / P, closure=(vt(-gl + ff, mv) - P * on) / P, elres=float(abs(vt(ge, mv))) / P, fric=vt(ff, mh) / P, noderes=float(np.abs(ff - gl - ge + push).max() / P), leak=(dA - out) / max(sq, 1e-300) if True else 0, leakmax=dt * float(np.abs(r[f3]).max()) / max(sq, 1e-300), leakfilm=dt * float(r[f3].sum()) / max(sq, 1e-300), div=dt * float(np.abs(div[S.film]).sum()) / max(sq, 1e-300), rise=(En - Ee - wk) / max(abs(wk), 1e-300), ledger=(En - Ee - wk + dis) / max(abs(wk), 1e-300), dis=dis / (P * dep), gmin=float(g_.min()) / s_, xw=float((m @ xw)[0]) / b, yw=float((m @ xw)[1] - R) / dep, ang=ang, its=ps, res=res, hist=' '.join(z if z == '|' else '%.0e' % z for z in hist), geom=float(np.abs(Yg - x[:nf] - .5 * (y - x)[:nf]).max() / s_), cells=S.np, K=S.tr.K, cap=bool(S.cap), pts=len(S.W), nseg=S.nseg, lost=S.lost + S.lostf, n=n, secs=round(time.time() - tq, 1), asm=round(ta, 1), last=q)); Ee = En; v = (y - x) / dt; x = y
        if o['log'] and k % int(o['log']) == 0: print(k, {a_: (float('%.4g' % z) if isinstance(z, float) else z) for a_, z in Hh[-1].items()}, flush=True)
        if stop != 'end': break
        if t >= o['tend'] * ts * (1 - 1e-9) or (done and Hh[-1]['gmin'] > o['gopen']): break
        if time.time() - t0 > o['budget']: stop = 'time'; break
    if o['save']: np.savez_compressed(o['save'], x=x, v=v, t=t, dt=dt, ang=ang, done=done, kk=k + 1)
    Tm = np.array([q['t'] for q in Hh]); Yy = np.array([q['share'] for q in Hh]); tt = {str(a): next((float(Tm[j - 1] + (Tm[j] - Tm[j - 1]) * (a - Yy[j - 1]) / (Yy[j] - Yy[j - 1])) for j in range(1, len(Tm)) if Yy[j] >= a > Yy[j - 1]), None) for a in (.5, .9, .99)}
    import resource
    return dict(stop=stop, times=tt, steps=len(Hh), info=info, end=Hh[-1], worst={k: float(max(abs(q[k]) for q in Hh)) for k in ('leak', 'leakmax', 'closure', 'ledger', 'res', 'noderes', 'lost', 'div', 'its')}, rise=max(q['rise'] for q in Hh), secs=time.time() - t0, peak_GB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, opt=o, hist=Hh, x=f.x(x)[:nf].tolist())
if __name__ == '__main__':
    import sys; o = Re.args(sys.argv[2:], DEF); r = run(o); json.dump(r, open(sys.argv[1], 'w'), default=float); print({k: v for k, v in r.items() if k not in ('hist', 'opt', 'x')})
