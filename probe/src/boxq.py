"""One cell's own functions written in the smallest axis-parallel box that holds the cell's fluid; its rows 1 and t - mean by parts, one face rule for both sides.
Arms: basis letter, length letter, then Z (the plain writing with the zero), X (box + rows by parts), S (X, with the solid's own flux in row 1 taken over the chord between the same end points as the lattice faces use), V (box, rows by volume, zero written), C (control: every box = its cell, rows by volume, zero written), F (control: every box = its cell, rows by parts)."""
import numpy as np, scipy.sparse as sp, bz
from bz import ber, MU
from form import Fields, spans
from volx import boxes
def end(q, u, b):
    """the point of edge q at parameter u; where a line of the leaf made u, the numbers of the face rule are used for it"""
    if q[0] == 0:
        a, z = q[2:4], q[4:6]; D = z - a; P = a.copy() if u == 0. else z.copy() if u == 1. else a + D * u
        for d in (0, 1):
            for x in b[2 * d:2 * d + 2]:
                if abs(D[d]) > 1e-14 and (x - a[d]) / D[d] == u: P[d] = x; P[1 - d] = a[1 - d] + u * D[1 - d]
        return P
    c, r, a0 = q[2:4], q[4], q[5]; P = c + r * np.array([np.cos(u), np.sin(u)])
    for d in (0, 1):
        for x in b[2 * d:2 * d + 2]:
            z = (x - c[d]) / r
            if abs(z) < 1:
                t = np.arccos(z) if d == 0 else np.arcsin(z)
                for k, v in enumerate((t, -t) if d == 0 else (t, np.pi - t)):
                    if a0 + (v - a0) % (2 * np.pi) == u: P[d] = x; P[1 - d] = c[1 - d] + (1 if k == 0 else -1) * r * np.sqrt(1 - z * z)
    return P
class BP(bz.LP):
    def leafmap(p):
        p.at = {(int(k), int(i), int(j)): c for c, (k, i, j) in enumerate(zip(p.lv, p.li, p.lj))}
    def across(p, c, d, s):
        """the leaf on the other side of a face: (index, coarser?) or None (dry, or finer: the finer one asks)"""
        k = int(p.lv[c]); I = [int(p.li[c]), int(p.lj[c])]; I[d] += 1 if s else -1
        while k >= 0:
            R = p.reg[k]
            if not (0 <= I[0] < R.shape[0] and 0 <= I[1] < R.shape[1]): return None
            if R[I[0], I[1]]:
                if k < p.Lf and p.reg[k + 1][2 * I[0], 2 * I[1]]: return None
                o = p.at.get((k, *I)); return None if o is None else (o, k < p.lv[c])
            k -= 1; I = [I[0] // 2, I[1] // 2]
    def faces(p, tol=1e-9, ng=10):
        """wet parts of the lattice faces between two wet leaves, each once: points, weights, fields; and the fluid's edges in each leaf"""
        g = p.g; p.leafmap(); bb = boxes(g); e = 1e-12; t1, w1 = np.polynomial.legendre.leggauss(ng); A, B, own = [], [], []; near = []
        for c in range(p.nleaf):
            b = p.bx[c]; near.append(np.flatnonzero((bb[:, 0] <= b[1] + e) & (bb[:, 1] >= b[0] - e) & (bb[:, 2] <= b[3] + e) & (bb[:, 3] >= b[2] - e)))
            for d in (0, 1):
                for s in (0, 1):
                    q = p.across(c, d, s)
                    if q is None or (not q[1] and not s): continue
                    x = b[2 * d + s]; lo, hi = b[2 - 2 * d], b[3 - 2 * d]; br = [lo, hi]
                    for i in near[-1]:
                        r = g.E[i]
                        if r[0] == 0:
                            D = r[4:6] - r[2:4]
                            if abs(D[d]) > 1e-14:
                                z = (x - r[2 + d]) / D[d]
                                if -1e-12 <= z <= 1 + 1e-12: br.append(r[3 - d] + z * D[1 - d])
                        else:
                            z = (x - r[2 + d]) / r[4]
                            if abs(z) < 1: y = r[4] * np.sqrt(1 - z * z); br += [r[3 - d] + y, r[3 - d] - y]
                    br = np.unique(np.clip(br, lo, hi)); br = br[np.r_[True, np.diff(br) > 1e-14]]
                    for u, v in zip(br[:-1], br[1:]): P, Q = np.empty(2), np.empty(2); P[d] = Q[d] = x; P[1 - d], Q[1 - d] = u, v; A.append(P); B.append(Q); own.append((c, q[0], d, s))
        A, B, own = np.array(A), np.array(B), np.array(own); ok = g.sd(.5 * (A + B)) > 0; A, B, own = A[ok], B[ok], own[ok]; p.nface = len(A); new = np.r_[True, (own[1:] != own[:-1]).any(1) | (A[1:] != B[:-1]).any(1)]; sid = np.cumsum(new) - 1; own = np.c_[own, sid]; p.ST = [(A[k][0], B[k][-1], own[k[0], :4]) for k in np.split(np.arange(len(A)), np.flatnonzero(new)[1:])]
        def halve(A, B, own):
            def ev(A, B):
                X = (.5 * (A + B)[:, None] + .5 * t1[None, :, None] * (B - A)[:, None]).reshape(-1, 2); w = (.5 * np.hypot(*(B - A).T)[:, None] * w1).ravel(); f = Fields(g, X, p.l, False); return X, w, f, np.stack([(w * v).reshape(-1, ng).sum(1) for v in (f.w, *f.sh.T)], -1)
            X, w, f, I = ev(A, B); ref = I.copy(); L = np.hypot(*(B - A).T); out = []
            for lev in range(24):
                M = .5 * (A + B); n = len(A); A2, B2 = np.r_[A, M], np.r_[M, B]; X, w, f, J = ev(A2, B2); ok = (abs(J[:n] + J[n:] - I) <= tol * np.maximum(ref, L[:, None] * np.r_[0., np.ones(I.shape[1] - 1)])).all(1) | (lev == 23); o2 = np.r_[ok, ok]; q = np.repeat(o2, ng); out.append((X[q], w[q], np.repeat(np.r_[own, own], ng, 0)[q], 1 / f.w[q], f.sh[q])); r = ~o2
                if not r.any(): break
                A, B, own, I, ref, L = A2[r], B2[r], np.r_[own, own][r], J[r], np.r_[ref, ref][r], np.r_[L, L][r]
            X, w, o, iw, sh = [np.concatenate(z) for z in zip(*out)]
            return X, w, o, iw, sh
        X, w, o, iw, sh = halve(A, B, own); key = o[:, 4]; s = np.argsort(key, kind='stable'); st = np.r_[0, np.flatnonzero(np.diff(key[s])) + 1, len(s)]
        p.FC = [(o[s[a]], X[s[a:b]], w[s[a:b]], (iw[s[a:b]] - 1) / p.l, sh[s[a:b]]) for a, b in zip(st[:-1], st[1:])]
        p.WE = [[] for _ in range(p.nleaf)]; p.WL = []; oe = [i for i in range(len(g.E)) if i not in g.faceE]; names = list(g.ends); OE = []                                                              # the faces of the solids in each leaf
        for c in range(p.nleaf):
            b = p.bx[c]; cn = np.array([b[0] + b[1], b[2] + b[3]]) / 2; W = []
            for i in near[c]:
                q = g.E[i]
                for u, v in spans(q, b):
                    if q[0] == 0:
                        P, Q = q[2:4] + (q[4:6] - q[2:4]) * u, q[2:4] + (q[4:6] - q[2:4]) * v; T = Q - P; ln = np.hypot(*T)
                        if ln == 0: continue
                        T0 = q[4:6] - q[2:4]; n = np.array([-T0[1], T0[0]]) / np.hypot(*T0); X = .5 * (P + Q) + .5 * t1[:, None] * T; w = .5 * ln * w1; n = np.tile(n, (ng, 1))
                    else: th = .5 * (u + v) + .5 * (v - u) * t1; er = np.stack([np.cos(th), np.sin(th)], -1); X = q[2:4] + q[4] * er; n = -q[7] * er; w = .5 * (v - u) * q[4] * w1
                    if i in oe:
                        if n[ng // 2] @ (X[ng // 2] - cn) >= 0 or not any(abs(X[:, d] - b[2 * d + s]).max() < 1e-13 for d in (0, 1) for s in (0, 1)): OE.append((end(q, u, b), end(q, v, b), (c, oe.index(i), 0, 0), n[0]))
                        continue
                    bd = any(abs(X[:, d] - b[2 * d + s]).max() < 1e-13 for d in (0, 1) for s in (0, 1))
                    if bd and n[ng // 2] @ (X[ng // 2] - cn) < 0: continue                                      # an edge on the leaf's border: the fluid is on the other side
                    P, Q = end(q, u, b), end(q, v, b); T = Q - P
                    if T @ np.array([n[ng // 2, 1], -n[ng // 2, 0]]) < 0: P, Q, T = Q, P, -T                    # orientation of the chord: its left normal is n
                    p.WE[c].append((int(q[1]), P, Q)); W.append((int(q[1]), X, w, n, .5 * (P + Q) + .5 * t1[:, None] * T, .5 * w1, np.tile([-T[1], T[0]], (ng, 1))))
            p.WL.append(W)
        p.OF = []
        if OE:
            X, w, o, iw, sh = halve(np.array([z[0] for z in OE]), np.array([z[1] for z in OE]), np.array([z[2] for z in OE]))
            for q in range(len(OE)): k = np.flatnonzero((o[:, 0] == OE[q][2][0]) & (o[:, 1] == OE[q][2][1])); p.OF.append((OE[q][2][0], names[OE[q][2][1]], X[k], w[k], (iw[k] - 1) / p.l, sh[k], OE[q][3]))
    def lval(p, X, sh):
        """value of every lift column, both components"""
        g = p.g; a, b = np.zeros((len(X), p.nl)), np.zeros((len(X), p.nl))
        for k in range(g.nb + 1):
            a[:, 3 * k] = b[:, 3 * k + 1] = sh[:, k]
            if k < g.nb: r = X - g.cen[k]; a[:, 3 * k + 2] = -r[:, 1] * sh[:, k]; b[:, 3 * k + 2] = r[:, 0] * sh[:, k]
        return a, b
    @staticmethod
    def one(t, l, lo, up, e0, e1):
        """factors at the held ends times Bernstein functions of the degree left, values and derivatives; lo, up: distance of the box from the cell's two ends"""
        n = 2 - e0 - e1; o = np.ones_like(t); v, d = {0: (o[:, None], 0 * o[:, None]), 1: (np.stack([1 - t, t], -1), np.stack([-o, o], -1)), 2: ber(t)}[n]
        for on, z, dz in ((e0, (lo + t * l) / (lo + l), l / (lo + l)), (e1, (up + (1 - t) * l) / (up + l), -l / (up + l))):
            if on: d = d * z[:, None] + v * dz; v = v * z[:, None]
        return v, d / l
    def ownbox(p, c, X, S, box):
        """own functions of leaf c at points X: values and gradient. S: 3 x 3, True = control point held by another piece"""
        b = p.bx[c]; f = [bool(S[0].all()), bool(S[2].all()), bool(S[:, 0].all()), bool(S[:, 2].all())]; R = S.copy()
        if f[0]: R[0] = False
        if f[1]: R[2] = False
        if f[2]: R[:, 0] = False
        if f[3]: R[:, 2] = False
        V = np.argwhere(R)
        if any(i == 1 or j == 1 for i, j in V): return None
        def ev(X):
            o = []
            for d in (0, 1): a, z = box[2 * d], box[2 * d + 1]; o.append(p.one((X[:, d] - a) / (z - a), z - a, a - b[2 * d], b[2 * d + 1] - z, f[2 * d], f[2 * d + 1]))
            (u, du), (v, dv) = o; m = lambda a, b: (a[:, :, None] * b[:, None, :]).reshape(len(X), -1); return m(u, v), m(du, v), m(u, dv)
        N, gx, gy = ev(X)
        if len(V):
            P = np.eye(N.shape[1]); C = ev(np.stack([b[0 + V[:, 0] // 2], b[2 + V[:, 1] // 2]], -1))[0]
            for r in C:                                                       # one reflection a point: the first new function carries the value there, the rest vanish
                v = r @ P; v = v / np.linalg.norm(v); h = v.copy(); h[0] += 1. if v[0] >= 0 else -1.; h /= np.linalg.norm(h); P = (P - 2 * np.outer(P @ h, h))[:, 1:]
            N, gx, gy = N @ P, gx @ P, gy @ P
        return N, gx, gy, sum(f), len(V)
    def assemble(p, arm, zero=None):
        suf = arm[2:]
        if suf in ('', 'Z', 'A'): bz.LP.assemble(p, arm, zero); p.shape(); return
        if p.flux_ends() and suf not in 'XFS': raise NotImplementedError('open ends')
        if suf in 'XFS' and not hasattr(p, 'FC'): p.faces(ng=getattr(p, 'fng', 10))
        p.arm = arm; p.kind = arm[0]; lk = p.lk = p.h0 if arm[1] == '0' else p.h0 / 2 ** p.Lf; p.ex, p.num = {}, {}; h, i0, nl, g, nc = p.h0, p.i0, p.nl, p.g, p.nleaf; s2 = np.sqrt(.5); parts = suf in 'XFS'
        EX = [[p.expr(int(p.lv[c]), 2 * int(p.li[c]) + a, 2 * int(p.lj[c]) + b) for a in range(3) for b in range(3)] for c in range(nc)]; nn = p.nn = len(p.num); p.ns = 2 * nn
        ND = [np.array(sorted(set().union(*e)), int) for e in EX]; cnt = p.cnt = np.bincount(np.concatenate(ND), minlength=nn); r_, c_, v_, rc, cc, vc, p.cells, p.zer = [], [], [], [], [], [], [], []
        p.flux = {}; KL = np.zeros((p.ns, nl)); LL = np.zeros((nl, nl)); nR = 3 * nc; CL = np.zeros((nR, nl)); cq = np.zeros(nR); p.odd = []; p.kindof = np.zeros((nc, 2), int); TM, POS, VV, EE, DD = [], [], [], [], []; p.OS = {}; p.EE, p.ND, p.TM = EE, ND, TM
        for c in range(nc):
            s = slice(p.st[c], p.st[c + 1]); hk = p.hh[c]; ex, nd = EX[c], ND[c]; pos = {u: q for q, u in enumerate(nd)}; E = np.zeros((9, len(nd))); X = p.X[s]; W = p.W[s]
            for a, e in enumerate(ex):
                for u, v in e.items(): E[a, pos[u]] = v
            x = (X - i0 * h) / hk - (p.li[c], p.lj[c]); (Nx, dNx), (Ny, dNy) = ber(x[:, 0]), ber(x[:, 1]); w = 1 / (1 + lk * p.Ph[s]); dw = -(w * w * lk)[:, None] * p.dPh[s]
            m_ = lambda a, b: (a[:, :, None] * b[:, None, :]).reshape(-1, 9) @ E
            N, Gx, Gy = m_(Nx, Ny), m_(dNx, Ny) / hk, m_(Nx, dNy) / hk; o = np.flatnonzero(cnt[nd] == 1); box = p.bx[c] if suf in 'CF' else p.ext[c]
            if len(o):
                S = (abs(E[:, o]).max(1) == 0).reshape(3, 3); ob = None
                if (~S).sum() == len(o) == np.linalg.matrix_rank(E[:, o]): ob = p.ownbox(c, X, S, box)
                if ob is None or ob[0].shape[1] != len(o): p.odd.append(c)
                else: p.OS[c] = (o, S); N[:, o], Gx[:, o], Gy[:, o] = ob[:3]; p.kindof[c] = ob[3:]
            gx, gy = Gx * w[:, None] + N * dw[:, :1], Gy * w[:, None] + N * dw[:, 1:]; m = len(nd); a, b, e, dv = p.lift(X, p.F.sh[s], p.F.dsh[s]); z = np.zeros_like(gx); q2 = np.sqrt(2 * MU * W)[:, None]
            D = np.concatenate([np.hstack([gx, z, a]) * q2, np.hstack([z, gy, b]) * q2, np.hstack([gy, gx, e]) * (q2 * s2)]); M = D.T @ D; dof = np.r_[nd, nd + nn]
            l = np.array([box[1] - box[0], box[3] - box[2]]); t = (X - box[[0, 2]]) / l; mt = (W @ t) / W.sum(); R = np.stack([np.ones(len(t)), t[:, 0] - mt[0], t[:, 1] - mt[1]]); G = (R * W) @ R.T; TM.append((box[[0, 2]], l, mt)); POS.append(pos)
            if parts:
                V = np.zeros((3, 2 * m)); V[1, :m] = -(W * w) @ N / l[0]; V[2, m:] = -(W * w) @ N / l[1]; la, lb = p.lval(X, p.F.sh[s]); Cl = np.zeros((3, nl)); Cl[1] = -W @ la / l[0]; Cl[2] = -W @ lb / l[1]
                for bd, Y, wy, ny, Yc, wc, nc_ in p.WL[c]:
                    sh = np.zeros((len(Y), g.nb + 1)); sh[:, bd] = 1.; la, lb = p.lval(Y, sh); ty = (Y - box[[0, 2]]) / l - mt; Cl += np.stack([wy, wy * ty[:, 0], wy * ty[:, 1]]) @ (la * ny[:, :1] + lb * ny[:, 1:]) * (np.array([0., 1., 1.])[:, None] if suf == 'S' else 1.)
                    if suf == 'S': la, lb = p.lval(Yc, sh); Cl[0] += wc @ (la * nc_[:, :1] + lb * nc_[:, 1:])
            else: V = (R * W) @ np.hstack([gx, gy]); V[0, np.flatnonzero(np.tile(cnt[nd] == 1, 2))] = 0.; Cl = R * W @ dv
            VV.append(V); EE.append(E); DD.append((dof, m, D, M, Cl, G)); cq[3 * c:3 * c + 3] = R * W @ p.Qs[s]
        if parts:
            p.SF = []
            for (c, o, d, sd, _), X, wt, Ph, sh in p.FC:
                x = (X[:, 1 - d] - i0[1 - d] * h) / p.hh[c] - (p.li[c], p.lj[c])[1 - d]; T = ber(x)[0]; ij = [3 * 2 * sd + q for q in range(3)] if d == 0 else [3 * q + 2 * sd for q in range(3)]; w = 1 / (1 + lk * Ph)
                f = T @ EE[c][ij] * (w * wt)[:, None]; us = ND[c]; k = np.flatnonzero(abs(EE[c][ij]).max(0) > 0); f = f[:, k]; us = us[k]; lf = p.lval(X, sh)[d] * wt[:, None]; sg = 1. if sd else -1.; p.SF.append((c, o, d, sd, us + d * nn, f.sum(0)))
                for q, sn in ((c, sg), (o, -sg)):
                    a, l, mt = TM[q]; tt = (X - a) / l - mt; R = np.stack([np.ones(len(X)), tt[:, 0], tt[:, 1]]) * sn; col = np.array([POS[q][u] for u in us]) + d * len(ND[q]); VV[q][:, col] += R @ f; DD[q][4][:] += R @ lf
            p.flux = {k: (np.zeros(p.ns), np.zeros(nl)) for k in g.ends}
            for c, k, X, wt, Ph, sh, n in p.OF:
                f = p.values(c, X) * (wt / (1 + lk * Ph))[:, None]; a, l, mt = TM[c]; tt = (X - a) / l - mt; R = np.stack([np.ones(len(X)), tt[:, 0], tt[:, 1]]); F = np.hstack([f * n[0], f * n[1]]); la, lb = p.lval(X, sh); lf = (la * n[0] + lb * n[1]) * wt[:, None]; m = len(ND[c])
                VV[c] += R @ F; DD[c][4][:] += R @ lf; p.flux[k][0][DD[c][0]] += F.sum(0); p.flux[k][1][:] += lf.sum(0)
        for c in range(nc):
            dof, m, D, M, Cl, G = DD[c]; V = VV[c]; ri = 3 * c + np.arange(3); p.cells.append((dof, m, np.linalg.qr(D, 'r') if len(D) > D.shape[1] else D, V, Cl, G)); CL[ri] = Cl
            r_.append(np.repeat(dof, 2 * m)); c_.append(np.tile(dof, 2 * m)); v_.append(M[:2 * m, :2 * m].ravel()); KL[dof] += M[:2 * m, 2 * m:]; LL += M[2 * m:, 2 * m:]; rc.append(np.repeat(ri, 2 * m)); cc.append(np.tile(dof, 3)); vc.append(V.ravel())
        cat = np.concatenate; p.K = sp.csr_matrix((cat(v_), (cat(r_), cat(c_))), (p.ns, p.ns)); p.C = sp.csr_matrix((cat(vc), (cat(rc), cat(cc))), (nR, p.ns)); p.KL, p.LL, p.CL, p.cq = KL, LL, CL, cq; p.fS, p.fL = np.zeros(p.ns), np.zeros(nl)
        for k, v in p.flux.items(): pr = p.case.get({'left': 'P_left', 'right': 'P_right'}[k], 0.); p.fS -= pr * v[0]; p.fL -= pr * v[1]
        p.nz = (0, 0.); p.shape()
    def values(p, c, X):
        """every function of leaf c at points X, without the weight"""
        x = (X - p.i0 * p.h0) / p.hh[c] - (p.li[c], p.lj[c]); N = (ber(x[:, 0])[0][:, :, None] * ber(x[:, 1])[0][:, None, :]).reshape(-1, 9) @ p.EE[c]
        if c in p.OS: o, S = p.OS[c]; a, l, _ = p.TM[c]; N[:, o] = p.ownbox(c, X, S, p.bx[c] if p.arm[2:] in 'CF' else p.ext[c])[0]
        return N
    def outflow(p, S, U, ng=24):
        """outflow through every open end by another rule: Gauss of its own on the whole line, graded to its ends"""
        o = {}
        for k, (P, Q) in p.g.ends.items():
            p.h = p.h0 / 2 ** p.Lf; X, w = p.line(P, Q, ng); p.h = p.h0; F = Fields(p.g, X, p.l, False); wt = w / (1 + p.lk * (1 / F.w - 1) / p.l); d = (Q - P) / np.hypot(*(Q - P)); n = p.g.rot(np.array([-d[1], d[0]])); la, lb = p.lval(X, F.sh); q = w @ (la * n[0] + lb * n[1]) @ U; lc = np.full(len(X), -1)
            for c in np.flatnonzero(p.open): b = p.bx[c]; lc[(X[:, 0] >= b[0]) & (X[:, 0] <= b[1]) & (X[:, 1] >= b[2]) & (X[:, 1] <= b[3])] = c
            for c in np.unique(lc[lc >= 0]):
                i = np.flatnonzero(lc == c); nd = p.ND[c]; f = wt[i] @ p.values(c, X[i]); q = q + f @ (n[0] * S[nd] + n[1] * S[nd + p.nn])
            o[k] = float(np.ravel(q)[0])
        return o
    def flux_ends(p): return len(p.g.ends) > 0
    def shape(p):
        """for every cut leaf: least eigenvalue of its own functions' energy block (unit diagonal), least eigenvalue of rows x, y paid by them (rows orthonormal in the piece), least singular value of the row block over all functions (unit rows, unit energies)"""
        d2 = p.K.diagonal(); sc = np.where(d2 > 0, 1 / np.sqrt(np.where(d2 > 0, d2, 1)), 0.); out = []
        for c, (dof, m, D, V, Cl, G) in enumerate(p.cells):
            if p.pc[c] > 1 - 1e-9: continue
            nd = dof[:m]; o = np.flatnonzero(np.tile(p.cnt[nd] == 1, 2)); e1 = pay = np.nan; A = V * sc[dof]; n = np.sqrt((A ** 2).sum(1)); n = np.where(n > 0, n, 1); lv = np.linalg.svd(A / n[:, None], compute_uv=False)[-1]
            if len(o):
                Do = D[:, o]; s = 1 / np.sqrt((Do ** 2).sum(0)); u, q, vt = np.linalg.svd(Do * s, full_matrices=False); e1 = float(q[-1] ** 2) if len(q) == len(o) else 0.
                g = 1 / np.sqrt(np.diag(G)); L = np.linalg.cholesky(G * g[:, None] * g); B = np.linalg.solve(L, (V[:, o] * s) * g[:, None]); Y = (B @ vt.T) / np.maximum(q, 1e-300); pay = float(np.linalg.eigvalsh((Y @ Y.T)[1:, 1:])[0])
            b = p.ext[c]; ds = [b[1] - b[0], b[3] - b[2]]; out.append((float(p.pc[c]), len(o) // 2, e1, pay, float(lv), float(max(ds) / min(ds)), int(p.lv[c]), int(p.kindof[c, 0]) if hasattr(p, 'kindof') else -1, int(p.kindof[c, 1]) if hasattr(p, 'kindof') else -1, c))
        p.shp = out
