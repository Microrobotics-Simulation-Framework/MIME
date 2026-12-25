"""Weight x Q2 Stokes on a cut lattice with volume rows for each bit, optional ties between rows and between velocities."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from geo import Geo, UF
GX = {}


def gauss(n):
    if n not in GX: x, w = np.polynomial.legendre.leggauss(n); GX[n] = (.5 * (x + 1), .5 * w)
    return GX[n]


def q2(s):
    return np.stack([(1 - s) * (1 - 2 * s), 4 * s * (1 - s), s * (2 * s - 1)], -1), np.stack([4 * s - 3, 4 - 8 * s, 4 * s - 1], -1)


def phi(X, Y, E, ng):
    """Phi of each group: (1/pi) integral of 1/r^2 over its outline, with gradient; shape (ng, pts)"""
    F = np.zeros((ng, X.size)); Fx = np.zeros_like(F); Fy = np.zeros_like(F); x, y = X.ravel(), Y.ravel()
    for g, a, b in E:
        L = np.hypot(*(b - a))
        if L < 1e-15: continue
        tx, ty = (b - a) / L; xi = (x - a[0]) * tx + (y - a[1]) * ty; et = -(x - a[0]) * ty + (y - a[1]) * tx
        A = np.maximum(np.abs(et), 1e-15); sg = np.where(et >= 0, 1., -1.); s1, s2 = -xi, L - xi
        ang = np.arctan2(A * (s2 - s1), A * A + s1 * s2); f = ang / A
        f1, f2 = 1 / (s1 * s1 + A * A), 1 / (s2 * s2 + A * A)
        dxi = f1 - f2; da = -(s2 * f2 - s1 * f1 + f) / A * sg
        F[g] += f / np.pi; Fx[g] += (dxi * tx - da * ty) / np.pi; Fy[g] += (dxi * ty + da * tx) / np.pi
    return F, Fx, Fy


class Form:
    """rows: P (three a bit), F (constant a bit, gradient a cell, face ties), B (three a bit, face ties, ways ties)
    way: None, pair, mst, area; split: node unknowns by connected fluid; sv: strength of the tie of split unknowns
    gv: velocity tie; bub: bubbles"""

    def __init__(s, geo, rows='P', g=.01, way=None, split=False, sv=0., gv=0., bub=False, M=0., mov=1, nq=6, cen=None, gd=None,
                 faceties=True, dcut=False, add=False, ms='l'):
        s.geo = G = geo; s.o = dict(rows=rows, g=g, way=way, split=split, sv=sv, gv=gv, bub=bub, M=M); h, N = G.h, G.N
        gd = g if gd is None else gd; s.dcut = dcut
        T = G.T; nt = len(T); s.mov = mov; I, J = T[:, 0].astype(int), T[:, 1].astype(int)
        x1, w1 = gauss(nq); sx, sy = [a.ravel() for a in np.meshgrid(x1, x1, indexing='ij')]; ww = np.outer(w1, w1).ravel()
        X = T[:, 2, None] + (T[:, 3] - T[:, 2])[:, None] * sx
        lo = T[:, 4, None] * (1 - sx) + T[:, 5, None] * sx; hi = T[:, 6, None] * (1 - sx) + T[:, 7, None] * sx
        Y = lo + (hi - lo) * sy; W = ww * (T[:, 3] - T[:, 2])[:, None] * (hi - lo)
        s.cen = np.array([.5, .5]) if cen is None else np.asarray(cen, float)
        F, Fx, Fy = [a.reshape((-1,) + X.shape) for a in phi(X, Y, G.E, G.ng)]
        w = 1 / (1 + h * F.sum(0)); wx, wy = -h * w * w * Fx.sum(0), -h * w * w * Fy.sum(0)
        S, V = X / h - I[:, None], Y / h - J[:, None]; a, da = q2(S); b, db = q2(V)
        nb = 10 if bub else 9
        f = np.zeros(X.shape + (nb,)); fx = np.zeros_like(f); fy = np.zeros_like(f)
        f[..., :9] = np.einsum('tqi,tqj->tqij', a, b).reshape(X.shape + (9,))
        fx[..., :9] = np.einsum('tqi,tqj->tqij', da, b).reshape(X.shape + (9,)) / h
        fy[..., :9] = np.einsum('tqi,tqj->tqij', a, db).reshape(X.shape + (9,)) / h
        if bub:
            p, q = 4 * S * (1 - S), 4 * V * (1 - V); f[..., 9] = (p * q) ** 2
            fx[..., 9] = 2 * p * q * q * 4 * (1 - 2 * S) / h; fy[..., 9] = 2 * q * p * p * 4 * (1 - 2 * V) / h
        P0 = f; v = w[..., None] * f; vx = wx[..., None] * f + w[..., None] * fx; vy = wy[..., None] * f + w[..., None] * fy
        # lift of the moving body: three rigid motions
        Fm, Fmx, Fmy = F[mov], Fx[mov], Fy[mov]; m = h * w * Fm
        mx = h * (wx * Fm + w * Fmx); my = h * (wy * Fm + w * Fmy); rx, ry = X - s.cen[0], Y - s.cen[1]; o = np.zeros_like(m)
        l = np.stack([np.stack([m, o], -1), np.stack([o, m], -1), np.stack([-ry * m, rx * m], -1)], -2)          # t q mode comp
        lx = np.stack([np.stack([mx, o], -1), np.stack([o, mx], -1), np.stack([-ry * mx, rx * mx + m], -1)], -2)
        ly = np.stack([np.stack([my, o], -1), np.stack([o, my], -1), np.stack([-ry * my - m, rx * my], -1)], -2)
        s.qp = (X, Y, W, v, l)
        # node unknowns
        comp = s.comp = np.zeros((nt, 9), int); s.ntie = []; idx = {}; dof = np.zeros((nt, nb), int)
        bycell = {}
        for t, c in enumerate(G.cell): bycell.setdefault(c, []).append(t)
        s.node = []
        for ni in range(2 * N + 1):
            for nj in range(2 * N + 1):
                cs = [(ci, cj) for ci in {(ni - 1) // 2, ni // 2} for cj in {(nj - 1) // 2, nj // 2}
                      if 0 <= ci < N and 0 <= cj < N and 0 <= ni - 2 * ci <= 2 and 0 <= nj - 2 * cj <= 2]
                ts = [t for c in cs for t in bycell.get(c, [])]
                if not ts: continue
                lab = {t: 0 for t in ts}
                if split:
                    u = {t: k for k, t in enumerate(ts)}; q = UF(len(ts))
                    for t in ts:
                        for r, _ in G.nb[t]:
                            if r in u: q.u(u[t], u[r])
                    rt = {}; lab = {t: rt.setdefault(q.f(u[t]), len(rt)) for t in ts}
                    if len(rt) > 1:
                        bx = (min(c[0] for c in cs) * h, (max(c[0] for c in cs) + 1) * h, min(c[1] for c in cs) * h, (max(c[1] for c in cs) + 1) * h)
                        s.ntie += [(len(s.node) + p, len(s.node) + r, k) for p, r, k in s._pairs([[t for t in ts if lab[t] == c] for c in range(len(rt))], bx, way)]
                base = len(s.node)
                for t in ts: dof[t, (ni - 2 * I[t]) * 3 + nj - 2 * J[t]] = base + lab[t]
                s.node += [(ni, nj, c) for c in range(1 + max(lab.values()))]
        n = len(s.node)
        if bub: dof[:, 9] = n + G.bit; n += G.nbit
        s.dof = dof; s.n = n
        ii = np.repeat(dof[:, :, None], nb, 2).ravel(); jj = np.repeat(dof[:, None, :], nb, 1).ravel()
        e = lambda p, q: np.einsum('tq,tqi,tqj->tij', W, p, q, optimize=True).ravel()
        A = lambda z: sp.csr_matrix((z, (ii, jj)), (n, n)); kxx, kyy, kxy, mm = e(vx, vx), e(vy, vy), e(vx, vy), e(v, v)
        s.mass = A(mm); Kaa = 2 * kxx + kyy; Kbb = kxx + 2 * kyy                                  # 2 D : D
        K = sp.bmat([[A(Kaa) + M * s.mass, A(e(vy, vx))], [A(kxy), A(Kbb) + M * s.mass]]).tocsr()
        c = lambda p, z: np.einsum('tq,tqi,tqm->tim', W, p, z, optimize=True)
        def vec(z):
            out = np.zeros((n, 3)); np.add.at(out, dof.ravel(), z.reshape(-1, 3)); return out
        KL = np.r_[vec(2 * c(vx, lx[..., 0]) + c(vy, ly[..., 0] + lx[..., 1]) + M * c(v, l[..., 0])),
                   vec(2 * c(vy, ly[..., 1]) + c(vx, ly[..., 0] + lx[..., 1]) + M * c(v, l[..., 1]))]
        q = lambda p, z: np.einsum('tq,tqa,tqb->ab', W, p, z)
        LL = 2 * q(lx[..., 0], lx[..., 0]) + 2 * q(ly[..., 1], ly[..., 1]) + q(ly[..., 0] + lx[..., 1], ly[..., 0] + lx[..., 1]) + M * (q(l[..., 0], l[..., 0]) + q(l[..., 1], l[..., 1]))
        s.K0 = K
        # split unknowns tied
        nbit_ = G.nbit
        s.DU = None; s.Dp = []; s.kp = []
        if sv and bub and add and way:                  # bubbles of two pieces of one cell: the same rule
            for c_, bs in G.cb.items():
                if len(bs) > 1:
                    bx = (c_[0] * h, (c_[0] + 1) * h, c_[1] * h, (c_[1] + 1) * h)
                    s.ntie += [(n - nbit_ + bs[p], n - nbit_ + bs[r], k) for p, r, k in s._pairs([[t for t in bycell[c_] if G.bit[t] == z] for z in bs], bx, way)]
        if sv and s.ntie:
            a = [p for p, _, _ in s.ntie]; b = [r for _, r, _ in s.ntie]; k = sv * np.array([z for _, _, z in s.ntie]); m_ = len(k)
            D = sp.csr_matrix((np.r_[np.ones(m_), -np.ones(m_)], (np.r_[np.arange(m_)] .repeat(1).tolist() * 2, a + b)), (m_, n)); s.DU = sp.block_diag([D, D]).tocsr(); s.kU = np.r_[k, k]
        # rows: mean by faces and walls, two moments by volume
        nbit = G.nbit; bit = G.bit; xc = (np.array([c[0] for c in G.bcell]) + .5) * h; yc = (np.array([c[1] for c in G.bcell]) + .5) * h
        r, cc, vv = [], [], []; bL = np.zeros((3 * nbit, 3))
        div = lx[..., 0] + ly[..., 1]
        for k, qf in ((1, (X - xc[bit][:, None]) / h), (2, (Y - yc[bit][:, None]) / h)):
            for comp_, dv in ((0, vx), (1, vy)):
                z = np.einsum('tq,tq,tqi->ti', W, qf, dv); r.append(np.repeat(3 * bit + k, nb)); cc.append((dof + comp_ * n).ravel()); vv.append(z.ravel())
            np.add.at(bL, 3 * bit + k, np.einsum('tq,tq,tqm->tm', W, qf, div))
        x8, w8 = gauss(10); fc = []
        FV = [(t, u, y0, y1, x, 0) for t, u, y0, y1, x in G.fv] + [(t, u, a_, b_, y, 1) for t, u, a_, b_, y in G.fh]
        FA = np.array(FV); pt = FA[:, 2, None] + (FA[:, 3] - FA[:, 2])[:, None] * x8; wt = (FA[:, 3] - FA[:, 2])[:, None] * w8
        ax = FA[:, 5].astype(int); ta, tb = FA[:, 0].astype(int), FA[:, 1].astype(int); fix = np.repeat(FA[:, 4, None], 10, 1)
        XF = np.where(ax[:, None] == 0, fix, pt); YF = np.where(ax[:, None] == 0, pt, fix)
        FF = phi(XF, YF, G.E, G.ng)[0].reshape((-1,) + XF.shape); wf = 1 / (1 + h * FF.sum(0)); s.wfc = wf
        a, _ = q2(XF / h - I[ta][:, None]); b, _ = q2(YF / h - J[ta][:, None]); nf = np.einsum('fqi,fqj->fqij', a, b).reshape(XF.shape + (9,))
        fl = np.einsum('fq,fq,fqi->fi', wt, wf, nf); lm = h * wf * FF[mov]
        li = np.where(ax[:, None] == 0, 0, 1)
        lift = np.stack([np.where(li == 0, lm, 0), np.where(li == 1, lm, 0), np.where(li == 0, -(YF - s.cen[1]) * lm, (XF - s.cen[0]) * lm)], -1)
        lfl = np.einsum('fq,fqm->fm', wt, lift)
        for bb, sg in ((bit[ta], 1.), (bit[tb], -1.)):
            r.append(np.repeat(3 * bb, 9)); cc.append((dof[ta][:, :9] + ax[:, None] * n).ravel()); vv.append((sg * fl).ravel()); np.add.at(bL, 3 * bb, sg * lfl)
        s.flux = (fl, lfl, ta, tb, ax)
        # walls moving: outward normal of the fluid
        def wall(t, g, x0, y0, x1, y1, nx, ny):
            if G.pg[int(g)] == mov: mxx, myy = .5 * (x0 + x1) - s.cen[0], .5 * (y0 + y1) - s.cen[1]; bL[3 * bit[t]] += [nx, ny, -myy * nx + mxx * ny]
        for t in range(nt):
            xa, xb, l0, l1, u0, u1, o1, o2 = T[t, 2:]
            if o1 >= 0: wall(t, o1, xa, l0, xb, l1, l1 - l0, -(xb - xa))
            if o2 >= 0: wall(t, o2, xa, u0, xb, u1, -(u1 - u0), xb - xa)
        for t, side, gg, x, y0, y1 in G.vw: wall(t, gg, x, y0, x, y1, (y1 - y0) * (1 if side == 0 else -1), 0.)
        B = sp.csr_matrix((np.concatenate([np.asarray(z, float).ravel() for z in vv]), (np.concatenate([z.ravel() for z in r]), np.concatenate(cc))), (3 * nbit, 2 * n))
        # ties of the rows: quadratic form on (constant, gradient x h) of each bit
        tr, tc, tv = [], [], []
        def add(ro, Q):
            ro = np.asarray(ro); s.Cl.append((ro, np.asarray(Q))); k = len(ro); tr.append(np.repeat(ro, k)); tc.append(np.tile(ro, k)); tv.append(np.asarray(Q).ravel())
        s.tiew = 0; s.Cl = []; s.J_, s.I_ = J, I
        if rows != 'P':
            dry = {}
            for c, bs in G.cb.items(): dry[c] = 1 - sum(G.area[q_] for q_ in bs) / h ** 2
            key = {}
            for f_ in range(len(FA)): key.setdefault((ax[f_], round(FA[f_, 4] / h), (J if ax[f_] == 0 else I)[ta[f_]]), []).append(f_)
            for k, fs in key.items():
                i1 = sum((wt[f_] * wf[f_]).sum() for f_ in fs); i2 = sum((wt[f_] * wf[f_] ** 2).sum() for f_ in fs); le = i1 * i1 / i2
                ds = max(.5 * (dry[G.cell[ta[fs[0]]]] + dry[G.cell[tb[fs[0]]]]), 0.)
                lm_ = le
                if ms == 's': aa = [sum(G.area[q_] for q_ in G.cb[G.cell[z[fs[0]]]]) / max(sum(wt[f_].sum() for f_ in fs), 1e-300) for z in (ta, tb)]; lm_ = min(le, *aa)   # the thinner side's depth
                if ms == '0': lm_ = 0.
                st = (g if faceties else 0) * le * ds / (1 + M * lm_ ** 2)
                if st <= 0: continue
                for f_ in fs:
                    p, q_ = bit[ta[f_]], bit[tb[f_]]
                    Z = np.stack([np.ones(10), (XF[f_] - xc[p]) / h, (YF[f_] - yc[p]) / h, -np.ones(10), -(XF[f_] - xc[q_]) / h, -(YF[f_] - yc[q_]) / h], 1)
                    add([3 * p, 3 * p + 1, 3 * p + 2, 3 * q_, 3 * q_ + 1, 3 * q_ + 2], st * Z.T @ ((wt[f_] * wf[f_])[:, None] * Z)); s.tiew += 1
            s.wt = []
            if way:
                for c, bs in G.cb.items():
                    if len(bs) < 2: continue
                    bx = (c[0] * h, (c[0] + 1) * h, c[1] * h, (c[1] + 1) * h)
                    for p, q_, k in s._pairs([[t for t in bycell[c] if bit[t] == z] for z in bs], bx, way):
                        k0 = k; k = gd * h * h * k / (1 + M * (h * h if ms == 'l' else 0. if ms == '0' else min(h * h, h * h / k0))); s.wt.append((bs[p], bs[q_], k))
                        for z in range(3 if rows == 'B' else 1): s.Dp.append((3 * bs[p] + z, 3 * bs[q_] + z)); s.kp.append(k if z == 0 else k / 12)
        C = sp.csr_matrix((np.concatenate(tv), (np.concatenate(tr), np.concatenate(tc))), (3 * nbit,) * 2) if tr else sp.csr_matrix((3 * nbit,) * 2)
        nk = len(s.kp); Dp = sp.csr_matrix((np.r_[np.ones(nk), -np.ones(nk)], (list(range(nk)) * 2, [z[0] for z in s.Dp] + [z[1] for z in s.Dp])), (nk, 3 * nbit)) if nk else None
        if rows == 'F':                                 # one gradient a cell: moments of its bits are summed
            col = np.arange(3 * nbit)
            for c, bs in G.cb.items():
                for z in bs[1:]: col[3 * z + 1] = 3 * bs[0] + 1; col[3 * z + 2] = 3 * bs[0] + 2
            uq, inv = np.unique(col, return_inverse=True); R = sp.csr_matrix((np.ones(3 * nbit), (np.arange(3 * nbit), inv)), (3 * nbit, len(uq)))
            B = (R.T @ B).tocsr(); bL = R.T @ bL; C = (R.T @ C @ R).tocsr(); Dp = Dp @ R if nk else None; mean = [int(inv[3 * b]) for b in range(nbit)]
        else: mean = [3 * b for b in range(nbit)]
        s.mean = np.array(mean); s.Dp = Dp; s.kp = np.array(s.kp)
        # velocity tie of neighbours' polynomials
        s.nvt = 0
        if gv:
            e_ = np.einsum('tq,tq->t', W, w * w / h ** 2 + wx ** 2 + wy ** 2); eb = np.bincount(bit, e_, nbit)
            dry = {c: 1 - sum(G.area[q_] for q_ in bs) / h ** 2 for c, bs in G.cb.items()}; tt = np.zeros(nbit, int); tt[bit] = np.arange(nt)
            EK = {c: sum(eb[q_] for q_ in bs) for c, bs in G.cb.items()}; LK = {}; LP = {}
            for f_ in range(len(FA)):
                ln = (wt[f_] * wf[f_]).sum(); p, q_ = bit[ta[f_]], bit[tb[f_]]; LP[p, q_] = LP.get((p, q_), 0) + ln
                for z in (p, q_): LK[G.bcell[z]] = LK.get(G.bcell[z], 0) + ln
            x4, w4 = gauss(3); done = set(); r_, c_, v_ = [], [], []
            Mx = {}
            for d in (0, 1):
                s2 = 2 * x4 ; H = []
                a, _ = q2(2 * np.r_[x4 * .5, .5 + x4 * .5]); b, _ = q2(2 * np.r_[x4 * .5, .5 + x4 * .5] - 1); cX, _ = q2(x4)
                D = np.concatenate([np.einsum('pi,qj->pqij', a, cX).reshape(-1, 9), -np.einsum('pi,qj->pqij', b, cX).reshape(-1, 9)], 1) if d == 0 else \
                    np.concatenate([np.einsum('pi,qj->qpji', a, cX).reshape(-1, 9), -np.einsum('pi,qj->qpji', b, cX).reshape(-1, 9)], 1)
                wq = (np.outer(np.r_[w4, w4], w4) if d == 0 else np.outer(w4, np.r_[w4, w4])).ravel()
                Mx[d] = D.T @ (wq[:, None] * D)          # integral over both cells / h^2
            for f_ in range(len(FA)):
                p, q_ = bit[ta[f_]], bit[tb[f_]]
                if (p, q_) in done: continue
                done.add((p, q_)); ds = max(.5 * (dry[G.bcell[p]] + dry[G.bcell[q_]]), 0.); st = gv * 2 * eb[p] * eb[q_] / (eb[p] + eb[q_]) * ds
                if add: z1, z2 = [EK[G.bcell[z]] * LP[p, q_] / LK[G.bcell[z]] for z in (p, q_)]; st = gv * 2 * z1 * z2 / (z1 + z2) * ds
                if st <= 0: continue
                ro = np.r_[dof[ta[f_], :9], dof[tb[f_], :9]]; r_.append(np.repeat(ro, 18)); c_.append(np.tile(ro, 18)); v_.append((st * Mx[ax[f_]]).ravel()); s.nvt += 1
            if r_:
                Q = sp.csr_matrix((np.concatenate(v_), (np.concatenate(r_), np.concatenate(c_))), (n, n)); K = K + sp.block_diag([Q, Q])
        s.K, s.B, s.C, s.KL, s.LL, s.bL = K.tocsr(), B, C, KL, LL, bL

    def _pairs(s, sets, bx, way):
        """strength (h/depth)^2 (o/(o+h))^3 for pairs of pieces; pair: all; mst: strongest tree; area: weighted by area shares"""
        G = s.geo; h = G.h; out = []; d2 = (bx[1] - bx[0]) * (bx[3] - bx[2]); ar = []
        if not way: return []
        tc = [set().union(*[G.touch[t] for t in z]) for z in sets]; A = .5 * (G.T[:, 3] - G.T[:, 2]) * (G.T[:, 6] - G.T[:, 4] + G.T[:, 7] - G.T[:, 5])
        for a in range(len(sets)):
            ar.append(A[sets[a]].sum() / d2)
            for b in range(a):
                D = G.ways(sets[a], sets[b], bx)
                if not np.isfinite(D): continue
                cl = [G.clear[g] for g in tc[a] & tc[b] if g] or [min([G.clear[g] for g in tc[a] | tc[b] if g] or [h])]
                o = min(cl); o = h * 1e6 if not np.isfinite(o) else o; D = max(D, 1e-14 * h)
                if s.dcut:
                    k = max(h / D - 1, 0.) ** 2 * (o / (o + h)) ** 3
                else: k = (h / D) ** 2 * (o / (o + h)) ** 3
                if k > 0: out.append((a, b, min(k, 1e20)))
        if way == 'mst':
            u = UF(len(sets)); keep = []
            for a, b, k in sorted(out, key=lambda z: -z[2]):
                if u.f(a) != u.f(b): u.u(a, b); keep.append((a, b, k))
            return keep
        if way == 'area': return [(a, b, 4 * k * ar[a] * ar[b]) for a, b, k in out]
        return out

    def solve(s, V=None, old=None):
        """strong ties of pieces enter by their own multipliers, so that an infinite strength costs no digits"""
        K, B, C, G = s.K, s.B, s.C, s.geo; m = B.shape[0]; keep = np.ones(m, bool)
        for r in set(G.region.tolist()):
            bs = [b for b in range(G.nbit) if G.region[b] == r]; keep[s.mean[max(bs, key=lambda b: G.area[b])]] = False
        s.keep = keep; B = B[keep]; C = C[keep][:, keep]; d = 1 / np.sqrt(K.diagonal() + 1e-300); Bs = B @ sp.diags(d); n = len(d)
        e = 1 / np.sqrt(np.asarray(Bs.multiply(Bs).sum(1)).ravel() + C.diagonal() + 1e-300)
        Ks = sp.diags(d) @ K @ sp.diags(d); Bs = sp.diags(e) @ Bs; Cs = sp.diags(e) @ C @ sp.diags(e)
        M = [[Ks, Bs.T], [Bs, -Cs]]; 
        KL, bL = (s.KL, s.bL) if V is None else (s.KL @ V[:, None] - (old[0][:, None] if old else 0), s.bL @ V[:, None]); nr = KL.shape[1]
        rhs = [-d[:, None] * KL, -e[:, None] * bL[keep]]; sh = [np.full(n, 1e-14), np.full(len(e), -1e-15)]
        if s.DU is not None:
            D = s.DU @ sp.diags(d); q = 1 / np.sqrt(np.asarray(D.multiply(D).sum(1)).ravel() + 1 / s.kU); D = sp.diags(q) @ D
            M = [M[0] + [D.T], M[1] + [None], [D, None, -sp.diags(q * q / s.kU)]]; rhs.append(np.zeros((len(q), nr))); sh.append(np.full(len(q), -1e-15))
        if s.Dp is not None:
            D = -s.Dp[:, keep] @ sp.diags(e); q = 1 / np.sqrt(np.asarray(D.multiply(D).sum(1)).ravel() + 1 / s.kp); D = sp.diags(q) @ D
            nz = len(M); M[0].append(None); M[1].append(D.T); [r.append(None) for r in M[2:]]; M.append([None, D] + [None] * (nz - 2) + [sp.diags(q * q / s.kp)])
            rhs.append(np.zeros((len(q), nr))); sh.append(np.full(len(q), 1e-15))
        Z = sp.bmat(M).tocsc(); rhs = np.concatenate(rhs); lu = sla.splu((Z + sp.diags(np.concatenate(sh))).tocsc(), permc_spec='COLAMD'); x = lu.solve(rhs)
        for _ in range(6): x = x + lu.solve(rhs - Z @ x)
        s.res = np.abs(rhs - Z @ x).max() / np.abs(rhs).max(); s.U = d[:, None] * x[:n]; s.p = np.zeros((m, nr)); s.p[keep] = e[:, None] * x[n:n + len(e)]
        if V is not None: s.F = (s.LL @ V + (s.KL.T @ s.U + s.bL.T @ s.p)[:, 0] - (old[1] if old else 0)); return s.F
        s.R = s.LL + s.KL.T @ s.U + s.bL.T @ s.p; s.Ety = s.p.T @ (s.C @ s.p)
        if s.Dp is not None: j = s.Dp @ s.p; s.Ety = s.Ety + j.T @ (s.kp[:, None] * j)
        return s.R


def load(f, u, M):
    """work of M times an old velocity u (t, q, 2) against the functions and the lift of f"""
    X, Y, W, v, l = f.qp; n = f.n; out = np.zeros(2 * n)
    for c in (0, 1): np.add.at(out, (f.dof + c * n).ravel(), np.einsum('tq,tq,tqi->ti', W, u[..., c], v).ravel())
    return M * out, M * np.einsum('tq,tqc,tqmc->m', W, u, l)


def field(f, V, x, y):
    """velocity of a solved form (one column) at points; rigid inside the moving body, zero inside others"""
    G = f.geo; h = G.h; N = G.N; sh = x.shape; x, y = x.ravel(), y.ravel(); tr = np.full(x.size, -1); T = G.T
    i, j = np.clip((x / h).astype(int), 0, N - 1), np.clip((y / h).astype(int), 0, N - 1)
    for t in range(len(T)):
        k = np.where((T[t, 0] == i) & (T[t, 1] == j) & (x >= T[t, 2]) & (x <= T[t, 3]))[0]
        if len(k):
            z = (x[k] - T[t, 2]) / (T[t, 3] - T[t, 2]); k = k[(y[k] >= T[t, 4] * (1 - z) + T[t, 5] * z) & (y[k] <= T[t, 6] * (1 - z) + T[t, 7] * z)]; tr[k] = t
    out = np.zeros((x.size, 2)); rx, ry = x - f.cen[0], y - f.cen[1]; rg = np.stack([V[0] - V[2] * ry, V[1] + V[2] * rx], -1); out[:] = rg; w_ = tr >= 0
    F = phi(x[w_], y[w_], G.E, G.ng)[0]; w = 1 / (1 + h * F.sum(0)); a, b = q2(x[w_] / h - i[w_])[0], q2(y[w_] / h - j[w_])[0]; S, Q = x[w_] / h - i[w_], y[w_] / h - j[w_]
    p = np.einsum('ki,kj->kij', a, b).reshape(-1, 9)
    if f.o['bub']: p = np.c_[p, (16 * S * (1 - S) * Q * (1 - Q)) ** 2]
    d = f.dof[tr[w_]]
    for c in (0, 1): out[w_, c] = w * (p * f.U[d + c * f.n, 0]).sum(1) + h * w * F[f.mov] * rg[w_, c]
    return out.reshape(sh + (2,))


FORMS = {'P': dict(rows='P'), 'Ps': dict(rows='P', split=True), 'F': dict(rows='F'), 'F+': dict(rows='F', way='pair'),
         'B': dict(rows='B', way='pair', split=True, sv=1.), 'Bt': dict(rows='B', way='mst', split=True, sv=1.),
         'Va': dict(rows='B', way='area', split=True, sv=1., gv=.01, bub=True), 'Vn': dict(rows='B', way='area', split=True, sv=1., gv=.01),
         'Pv': dict(rows='P', split=True, gv=.01, bub=True), 'Pb': dict(rows='P', split=True, bub=True), 'Bb': dict(rows='B', way='area', split=True, sv=1., bub=True),
         'V': dict(rows='B', way='area', split=True, sv=1., gv=.01, bub=True, add=True), 'Wn': dict(rows='B', way='area', split=True, sv=1., gv=.01, add=True),
         'V0': dict(rows='B', way='area', split=True, sv=1., gv=.01, bub=True, add=True, ms='0'), 'Vs': dict(rows='B', way='area', split=True, sv=1., gv=.01, bub=True, add=True, ms='s'),
         'Vb': dict(rows='B', way='area', split=True, sv=1., bub=True, add=True),
         'Ba': dict(rows='B', way='area', split=True, sv=1.), 'Fa': dict(rows='F', way='area'), 'Ft': dict(rows='F', way='mst')}


def run(N, bodies, form, g=.01, mov=1, **k):
    o = dict(FORMS[form]); o.update(k)
    if o.get('sv') == 1.: o['sv'] = 100 * (k.get('gd') or g)
    f = Form(Geo(N, bodies), g=g, mov=mov, **o); f.solve(); return f
