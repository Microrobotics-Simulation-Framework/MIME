"""dn3.py (R5SDN): a copy of v3.py (R5AS3) whose row model has a friction and an inertia part.
Original: own small 3-D model of the velocity form, to attack the solver claim.
u = T curl(Psi) + m (lift + chi q), m = 1 - T, q Q2 on a fixed lattice, one row a lattice corner (trilinear hat x div u).
Level boxes in a box room. Solver: GMRES, block triangle; stiffness by nested lattices with patches of one cell's velocities.
Use: python dn3.py out.json key=value ...
"""
import sys, json, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl

def ss(t): return t * t * (3 - 2 * t)

class Geo:
    def __init__(s, L, bodies, h):
        s.L = np.array(L, float); s.bodies = [(np.array(a, float), np.array(b, float)) for a, b in bodies]; s.h = h
        s.cen = [(a + b) / 2 for a, b in s.bodies]; s.nw = 1 + len(s.bodies)
    def dists(s, x):
        N = len(x); d = np.empty((N, s.nw)); g = np.empty((N, s.nw, 3))
        df = np.concatenate([x, s.L - x], 1).clip(1e-12)
        I = (df ** -3).sum(1); d0 = I ** (-1 / 3)
        d[:, 0] = d0; g[:, 0] = (d0 ** 4)[:, None] * (df[:, :3] ** -4 - df[:, 3:] ** -4)
        for b, (lo, hi) in enumerate(s.bodies):
            v = x - np.clip(x, lo, hi); dd = np.sqrt((v * v).sum(1)).clip(1e-12)
            d[:, b + 1] = dd; g[:, b + 1] = v / dd[:, None]
        return d, g
    def scal(s, x):
        """W, chi, T, and per wall H (normalised) and lift share chi*a"""
        h = s.h; d, g = s.dists(x); i = 1 / d; S = i.sum(1); Q = (S * S - (i * i).sum(1)) / 2
        D = S / Q; G = (i[:, :, None] * g).sum(1)
        C = -((G * G).sum(1) - (i * i * (g * g).sum(2)).sum(1)) / 2 / Q
        w = D / np.maximum((1 + C) / 2, 1e-12); t = np.clip(w / h - 1, 0, 1)
        T = (1 - ss(t)) * ss(np.clip(1 + C, 0, 1))
        tb = d / (2 * h); a = np.where(tb < 1, (1 - np.minimum(tb, 1)) ** 2 / tb, 0.)
        chi = 1 / (1 + a.sum(1)); sh = i / S[:, None]; H = sh * sh * (3 - 2 * sh); H = H / H.sum(1)[:, None]
        return T, chi, H, a * chi[:, None]
    def rigid(s, x, mot):
        out = []
        for b in range(len(s.bodies)):
            v, om = mot[b]; r = x - s.cen[b]
            out.append((np.array(v) + np.cross(np.array(om), r), 0.5 * np.cross(np.array(v), r) - 0.5 * (r * r).sum(1)[:, None] * np.array(om)))
        return out
    def psi(s, x, mot):
        T, chi, H, al = s.scal(x); rg = s.rigid(x, mot)
        return sum(H[:, b + 1, None] * rg[b][1] for b in range(len(s.bodies)))
    def pack(s, x, mot, d2=1e-4):
        """columns: W, chi, T, g(3), dfl(3)"""
        T, chi, H, al = s.scal(x); rg = s.rigid(x, mot)
        J = np.empty((len(x), 3, 3))
        for j in range(3):
            e = np.zeros(3); e[j] = d2
            J[:, :, j] = (s.psi(x + e, mot) - s.psi(x - e, mot)) / (2 * d2)
        F = np.stack([J[:, 2, 1] - J[:, 1, 2], J[:, 0, 2] - J[:, 2, 0], J[:, 1, 0] - J[:, 0, 1]], 1)
        lift = sum(al[:, b + 1, None] * rg[b][0] for b in range(len(s.bodies)))
        gg = T[:, None] * F + (1 - T)[:, None] * lift
        return np.concatenate([((1 - T) * chi)[:, None], chi[:, None], T[:, None], gg, F - lift], 1)
    def packg(s, x, mot, d1=1e-5):
        f = s.pack(x, mot); gr = np.empty(f.shape + (3,))
        for j in range(3):
            e = np.zeros(3); e[j] = d1
            gr[:, :, j] = (s.pack(x + e, mot) - s.pack(x - e, mot)) / (2 * d1)
        return f, gr

def q2(x):
    return np.stack([2 * (x - .5) * (x - 1), 4 * x * (1 - x), 2 * x * (x - .5)], -1), np.stack([4 * x - 3, 4 - 8 * x, 4 * x - 1], -1)

class Model:
    def __init__(s, L, bodies, h, off=(0., 0., 0.), H0=1., ng=4, dif=0, a=0.):
        s.geo = Geo(L, bodies, h); s.h = h; s.dif = dif; s.a = a; s.ng = ng
        r = int(round(H0 / h)); s.nlev = int(round(np.log2(r))) + 1
        s.x0 = -np.array(off, float) * h
        n = np.ceil((np.array(L) - s.x0) / h - 1e-9).astype(int); s.n = ((n + r - 1) // r) * r
        s.nn = 2 * s.n + 1; s.nu = 3 * int(np.prod(s.nn)); s.np_ = int(np.prod(s.n + 1))
        s.pieces()
    def pieces(s):
        L = s.geo.L; lists = []
        for d in range(3):
            br = [0., L[d]] + [b[k][d] for b in s.geo.bodies for k in (0, 1)]
            ci, aa, bb = [], [], []
            for i in range(s.n[d]):
                lo = s.x0[d] + i * s.h
                cuts = sorted(set([0., 1.] + [(c - lo) / s.h for c in br if 1e-12 < (c - lo) / s.h < 1 - 1e-12]))
                for u, v in zip(cuts[:-1], cuts[1:]):
                    ci.append(i); aa.append(u); bb.append(v)
            lists.append((np.array(ci), np.array(aa), np.array(bb)))
        I = np.meshgrid(*[np.arange(len(l[0])) for l in lists], indexing='ij'); I = [i.ravel() for i in I]
        cell = np.stack([lists[d][0][I[d]] for d in range(3)], 1)
        A = np.stack([lists[d][1][I[d]] for d in range(3)], 1); B = np.stack([lists[d][2][I[d]] for d in range(3)], 1)
        c = s.x0 + (cell + (A + B) / 2) * s.h
        ok = np.all((c > 0) & (c < L), 1)
        for lo, hi in s.geo.bodies: ok &= ~np.all((c > lo) & (c < hi), 1)
        s.cell, s.pa, s.pb = cell[ok], A[ok], B[ok]
    def assemble(s, mots):
        h = s.h; ng = s.ng; gp, gw = np.polynomial.legendre.leggauss(ng); gp = (gp + 1) / 2; gw = gw / 2
        P3 = np.stack([g.ravel() for g in np.meshgrid(gp, gp, gp, indexing='ij')], 1)
        W3 = np.einsum('i,j,k->ijk', gw, gw, gw).ravel(); nq = len(W3)
        nn = s.nn; npn = s.n + 1
        al = np.stack([g.ravel() for g in np.meshgrid(range(3), range(3), range(3), indexing='ij')], 1)
        hc = np.stack([g.ravel() for g in np.meshgrid(range(2), range(2), range(2), indexing='ij')], 1)
        rows, cols, vals = [], [], []; mrows, mvals = [], []
        brow, bcol, bval = [], [], []; hr, hcn, hv = [], [], [[], [], []]
        nm = len(mots); fu = np.zeros((nm, s.nu)); fp = np.zeros((nm, s.np_)); J0 = np.zeros(nm); fu1 = np.zeros((nm, s.nu)); J1 = np.zeros(nm); s.a = 1.; NC = int(np.prod(s.n)); cd = np.zeros((NC, 27)); ct = np.zeros(NC); npts = 0
        ch = 128; s.K0 = sp.csr_matrix((s.nu, s.nu)); s.Mv = sp.csr_matrix((s.nu, s.nu)); s.B = sp.csr_matrix((s.np_, s.nu))
        def flush():
            if not rows: return
            r = np.concatenate(rows).astype(np.int32); c = np.concatenate(cols).astype(np.int32)
            s.K0 = s.K0 + sp.csr_matrix((np.concatenate(vals), (r, c)), shape=(s.nu, s.nu))
            if s.a: s.Mv = s.Mv + sp.csr_matrix((np.concatenate(mvals), (r, c)), shape=(s.nu, s.nu))
            s.B = s.B + sp.csr_matrix((np.concatenate(bval), (np.concatenate(brow), np.concatenate(bcol))), shape=(s.np_, s.nu))
            rows.clear(); cols.clear(); vals.clear(); mvals.clear(); brow.clear(); bcol.clear(); bval.clear()
        for st in range(0, len(s.cell), ch):
            cell = s.cell[st:st + ch]; A = s.pa[st:st + ch]; B = s.pb[st:st + ch]; P = len(cell)
            xi = A[:, None, :] + (B - A)[:, None, :] * P3[None]
            wt = np.prod(B - A, 1)[:, None] * W3[None] * h ** 3
            x = (s.x0 + (cell[:, None, :] + xi) * h).reshape(-1, 3); npts += len(x)
            N1, D1 = q2(xi)
            N = np.einsum('pqa,pqb,pqc->pqabc', N1[:, :, 0], N1[:, :, 1], N1[:, :, 2]).reshape(P, nq, 27)
            dN = np.stack([np.einsum('pqa,pqb,pqc->pqabc', D1[:, :, 0], N1[:, :, 1], N1[:, :, 2]).reshape(P, nq, 27),
                           np.einsum('pqa,pqb,pqc->pqabc', N1[:, :, 0], D1[:, :, 1], N1[:, :, 2]).reshape(P, nq, 27),
                           np.einsum('pqa,pqb,pqc->pqabc', N1[:, :, 0], N1[:, :, 1], D1[:, :, 2]).reshape(P, nq, 27)], -1) / h
            hat1 = np.stack([1 - xi, xi], -1)
            hat = np.einsum('pqa,pqb,pqc->pqabc', hat1[:, :, 0], hat1[:, :, 1], hat1[:, :, 2]).reshape(P, nq, 8)
            node = ((2 * cell[:, None, 0] + al[None, :, 0]) * nn[1] + 2 * cell[:, None, 1] + al[None, :, 1]) * nn[2] + 2 * cell[:, None, 2] + al[None, :, 2]
            dof = (3 * node[:, :, None] + np.arange(3)).reshape(P, 81)
            pn = ((cell[:, None, 0] + hc[None, :, 0]) * npn[1] + cell[:, None, 1] + hc[None, :, 1]) * npn[2] + cell[:, None, 2] + hc[None, :, 2]
            Ke = 0; Me = 0
            for im, mot in enumerate(mots):
                f, gr = s.geo.packg(x, mot)
                f = f.reshape(P, nq, 9); gr = gr.reshape(P, nq, 9, 3)
                Wv, chi, T = f[:, :, 0], f[:, :, 1], f[:, :, 2]; m = 1 - T
                def strain(G):
                    S = np.zeros((P, nq, 27, 3, 3, 3))
                    for c in range(3):
                        S[:, :, :, c, c, :] += G; S[:, :, :, c, :, c] += G
                    return S.reshape(P, nq, 81, 9)
                G = Wv[:, :, None, None] * dN + N[:, :, :, None] * gr[:, :, 0, None, :]
                S = strain(G)
                sg = (gr[:, :, 3:6, :] + gr[:, :, 3:6, :].transpose(0, 1, 3, 2)).reshape(P, nq, 9)
                fe = -.5 * np.einsum('pq,pqnk,pqk->pn', wt, S, sg)
                J0[im] += .25 * np.einsum('pq,pqk,pqk->', wt, sg, sg)
                divg = gr[:, :, 3, 0] + gr[:, :, 4, 1] + gr[:, :, 5, 2]
                fpe = -np.einsum('pq,pqi,pq->pi', wt, hat, divg)
                NW = (N * Wv[:, :, None])
                if s.a:
                    fe1 = -np.einsum('pq,pqn,pqc->pnc', wt, NW, f[:, :, 3:6]).reshape(P, 81)
                    J1[im] += .5 * np.einsum('pq,pqc,pqc->', wt, f[:, :, 3:6], f[:, :, 3:6])
                if s.dif:
                    wd = wt * T * m
                    Gc = chi[:, :, None, None] * dN + N[:, :, :, None] * gr[:, :, 1, None, :]
                    Sc = strain(Gc)
                    sd = (gr[:, :, 6:9, :] + gr[:, :, 6:9, :].transpose(0, 1, 3, 2)).reshape(P, nq, 9)
                    fe += .5 * np.einsum('pq,pqnk,pqk->pn', wd, Sc, sd)
                    J0[im] += .25 * np.einsum('pq,pqk,pqk->', wd, sd, sd)
                    Nc = N * chi[:, :, None]
                    if s.a:
                        fe1 += np.einsum('pq,pqn,pqc->pnc', wd, Nc, f[:, :, 6:9]).reshape(P, 81)
                        J1[im] += .5 * np.einsum('pq,pqc,pqc->', wd, f[:, :, 6:9], f[:, :, 6:9])
                np.add.at(fu[im], dof, fe); np.add.at(fu1[im], dof, fe1); np.add.at(fp[im], pn, fpe)
                if im == 0:
                    Sx = S.transpose(0, 1, 3, 2).reshape(P, nq * 9, 81); Ke = .5 * np.matmul((Sx * np.repeat(wt, 9, 1)[:, :, None]).transpose(0, 2, 1), Sx)
                    M1 = np.einsum('pq,pqa,pqb->pab', wt, NW, NW)
                    if s.dif:
                        Sx = Sc.transpose(0, 1, 3, 2).reshape(P, nq * 9, 81); Ke += .5 * np.matmul((Sx * np.repeat(wd, 9, 1)[:, :, None]).transpose(0, 2, 1), Sx)
                        M1 += np.einsum('pq,pqa,pqb->pab', wd, Nc, Nc)
                    ic = (cell[:, 0] * s.n[1] + cell[:, 1]) * s.n[2] + cell[:, 2]
                    np.add.at(cd, ic, np.einsum('paa->pa', M1)); np.add.at(ct, ic, np.einsum('pq,pq->p', wt, Wv ** 2) + (np.einsum('pq,pq->p', wd, chi ** 2) if s.dif else 0))
                    Me = np.einsum('pab,cd->pacbd', M1, np.eye(3)).reshape(P, 81, 81) if s.a else 0
                    Be = np.einsum('pq,pqi,pqac->piac', wt, hat, G).reshape(P, 8, 81)
                    rows.append(np.repeat(dof, 81, 1).ravel()); cols.append(np.tile(dof, (1, 81)).ravel()); vals.append(Ke.ravel()); mvals.append(Me.ravel() if s.a else Me)
                    brow.append(np.repeat(pn, 81, 1).ravel()); bcol.append(np.tile(dof, (1, 8)).ravel()); bval.append(Be.ravel())
                    hr.append(np.repeat(pn, 8, 1).ravel()); hcn.append(np.tile(pn, (1, 8)).ravel())
                    for k, ww in enumerate([wt, wt * (m > 0), wt * m]):
                        hv[k].append(np.einsum('pq,pqi,pqj->pij', ww, hat, hat).ravel())
            if (st // ch) % 6 == 5: flush()
        flush()
        hr = np.concatenate(hr); hcn = np.concatenate(hcn)
        s.Mp = [sp.csr_matrix((np.concatenate(v), (hr, hcn)), shape=(s.np_, s.np_)) for v in hv]
        s.fu0, s.fu1, s.fp, s.J00, s.J1, s.npts = fu, fu1, fp, J0, J1, npts
        # lumped lattice mass: each cell's total shared in proportion to its diagonal
        lc = cd * (ct / np.where(ct > 0, cd.sum(1), 1.).clip(1e-300))[:, None]
        cells = np.stack([g.ravel() for g in np.meshgrid(*[range(k) for k in s.n], indexing='ij')], 1)
        node = ((2 * cells[:, None, 0] + al[None, :, 0]) * nn[1] + 2 * cells[:, None, 1] + al[None, :, 1]) * nn[2] + 2 * cells[:, None, 2] + al[None, :, 2]
        D = np.zeros(int(np.prod(nn))); np.add.at(D, node, lc); s.D = np.repeat(D, 3)
    def seta(s, a):
        s.a = a; s.K = (s.K0 + a * s.Mv).tocsr() if a else s.K0
        s.fu = s.fu0 + a * s.fu1; s.J0 = s.J00 + a * s.J1

def prol1(nc):
    """1-D Q2 nested: coarse nodes 2nc+1 -> fine 4nc+1"""
    P = sp.lil_matrix((4 * nc + 1, 2 * nc + 1))
    for c in range(nc):
        for k in range(5):
            N, _ = q2(np.array(k / 4.))
            for a in range(3):
                if abs(N[a]) > 1e-14: P[4 * c + k, 2 * c + a] = N[a]
    return P.tocsr()

class MG:
    def __init__(s, K, n, nlev, ek, pinv=False):
        s.lev = []; s.work = 0; s.stored = 0
        for l in range(nlev):
            n = np.array(n); lv = {'K': K, 'n': n}
            if l == nlev - 1:
                d = K.diagonal(); dead = d <= 0
                lv['lu'] = spl.splu((K + sp.diags(np.where(dead, 1., 1e-13 * d))).tocsc()); lv['dead'] = dead
                s.stored += lv['lu'].L.nnz + lv['lu'].U.nnz
                s.lev.append(lv); break
            nn = 2 * n + 1
            al = np.stack([g.ravel() for g in np.meshgrid(range(3), range(3), range(3), indexing='ij')], 1)
            cells = np.stack([g.ravel() for g in np.meshgrid(*[range(k) for k in n], indexing='ij')], 1)
            node = ((2 * cells[:, None, 0] + al[None, :, 0]) * nn[1] + 2 * cells[:, None, 1] + al[None, :, 1]) * nn[2] + 2 * cells[:, None, 2] + al[None, :, 2]
            dof = (3 * node[:, :, None] + np.arange(3)).reshape(-1, 81)
            col = (cells % 3) @ np.array([9, 3, 1])
            d = K.diagonal(); cols = []
            Kc = K.tocsr()
            for c in range(27):
                pd = dof[col == c]
                if len(pd) == 0: continue
                live = (d[pd] > 0).any(1); pd = pd[live]
                if len(pd) == 0: continue
                Ap = np.empty((len(pd), 81, 81))
                for i, p in enumerate(pd): Ap[i] = Kc[p][:, p].toarray()
                dd = np.einsum('pii->pi', Ap).copy(); dead = dd <= 0
                idx = np.arange(81)
                if pinv:
                    Ap[:, idx, idx] += dead
                    Ai = np.linalg.pinv(Ap, rcond=1e-14, hermitian=True)
                else:
                    Ap[:, idx, idx] += np.where(dead, 1., 0.)
                    Ai = np.linalg.inv(Ap)
                Ai *= (~dead)[:, :, None] * (~dead)[:, None, :]
                cols.append((pd, Ai, Kc[pd.ravel()] if K.shape[0] < 400000 else None))
                s.stored += Ai.size
            lv['cols'] = cols
            s.stored += K.nnz
            Pm = sp.kron(sp.kron(sp.kron(prol1(n[0] // 2), prol1(n[1] // 2)), prol1(n[2] // 2)), sp.eye(3)).tocsr()
            lv['P'] = Pm; s.lev.append(lv)
            K = (Pm.T @ K @ Pm).tocsr(); n = n // 2
    def sweep(s, lv, x, b, rev):
        for pd, Ai, Kr in (lv['cols'][::-1] if rev else lv['cols']):
            r = (b[pd.ravel()] - Kr @ x).reshape(pd.shape) if Kr is not None else (b - lv['K'] @ x)[pd]
            np.add.at(x, pd, np.einsum('pab,pb->pa', Ai, r))
        return x
    def vc(s, b, l=0):
        lv = s.lev[l]
        if 'lu' in lv:
            return lv['lu'].solve(np.where(lv['dead'], 0., b))
        x = s.sweep(lv, np.zeros_like(b), b, False)
        r = b - lv['K'] @ x
        x += lv['P'] @ s.vc(lv['P'].T @ r, l + 1)
        return s.sweep(lv, x, b, True)

def tri(nc):
    P = sp.lil_matrix((2 * nc + 1, nc + 1))
    for i in range(nc + 1):
        P[2 * i, i] = 1.
        if i < nc: P[2 * i + 1, i] = .5; P[2 * i + 1, i + 1] = .5
    return P.tocsr()

class GS:
    """one symmetric Gauss-Seidel pass (no number)"""
    def __init__(s, A):
        s.A = A.tocsr(); s.d = A.diagonal(); s.dead = s.d <= 0
        o = dict(permc_spec='NATURAL', diag_pivot_thresh=0., options=dict(SymmetricMode=True))
        A1 = A + sp.diags(np.where(s.dead, 1., 0.))
        s.lo = spl.splu(sp.tril(A1).tocsc(), **o); s.up = spl.splu(sp.triu(A1).tocsc(), **o)
    def fwd(s, x, b): return x + np.where(s.dead, 0., s.lo.solve(b - s.A @ x))
    def bwd(s, x, b): return x + np.where(s.dead, 0., s.up.solve(b - s.A @ x))

class RowMG:
    """one V(1,1) for L = B D^-1 B^T on nested trilinear corners"""
    def __init__(s, L, n):
        n = np.array(n); s.lev = []; s.nnz = 0
        while True:
            s.nnz += L.nnz
            if np.any(n % 2) or n.min() <= 2 or L.shape[0] < 60:
                s.pin = PinLU(L); break
            P = sp.kron(sp.kron(tri(n[0] // 2), tri(n[1] // 2)), tri(n[2] // 2)).tocsr()
            s.lev.append((GS(L), P)); L = (P.T @ L @ P).tocsr(); n = n // 2
    def __call__(s, b, l=0):
        if l == len(s.lev): return s.pin(b)
        g, P = s.lev[l]; x = g.fwd(np.zeros_like(b), b)
        x = x + P @ s(P.T @ (b - g.A @ x), l + 1)
        return g.bwd(x, b)

class PinLU:
    """L is singular by the constant: hold one live row at 0"""
    def __init__(s, L):
        d = L.diagonal(); s.live = np.flatnonzero(d > 1e-14 * d.max()); k = s.live[np.argmax(d[s.live])]
        s.live = s.live[s.live != k]; s.lu = spl.splu(L.tocsr()[s.live][:, s.live].tocsc())
    def __call__(s, b):
        x = np.zeros_like(b); x[s.live] = s.lu.solve(b[s.live]); return x

def rowinertia(M, lump, inner):
    B = M.B
    if lump == 'cons':
        d = M.Mv.diagonal(); lv = np.flatnonzero(d > 0); sc = 1 / np.sqrt(d[lv])
        S = sp.diags(sc); lu = spl.splu((S @ M.Mv[lv][:, lv] @ S + 1e-12 * sp.eye(len(lv))).tocsc()); Bs = (B[:, lv] @ S)
        L = np.zeros((B.shape[0],) * 2); BT = Bs.T.tocsc()
        for i in range(0, B.shape[0], 200): L[:, i:i + 200] = Bs @ lu.solve(BT[:, i:i + 200].toarray())
        L = sp.csr_matrix((L + L.T) / 2)
    else:
        D = M.D if lump == 'cell' else M.Mv.diagonal()
        L = (B @ sp.diags(np.where(D > 0, 1 / np.where(D > 0, D, 1.), 0.)) @ B.T).tocsr()
    return (PinLU(L) if inner == 'lu' else RowMG(L, M.n)), L

def fgmres(A, Pinv, b, kmax, tol):
    n = len(b); V = [b / np.linalg.norm(b)]; Z = []; H = np.zeros((kmax + 1, kmax)); beta = np.linalg.norm(b); res = [1.]
    for k in range(kmax):
        z = Pinv(V[k]); Z.append(z); w = A(z)
        for j in range(k + 1):
            H[j, k] = V[j] @ w; w = w - H[j, k] * V[j]
        for j in range(k + 1):
            c = V[j] @ w; H[j, k] += c; w = w - c * V[j]
        H[k + 1, k] = np.linalg.norm(w)
        e1 = np.zeros(k + 2); e1[0] = beta
        y, rr = np.linalg.lstsq(H[:k + 2, :k + 1], e1, rcond=None)[:2]
        r = np.linalg.norm(H[:k + 2, :k + 1] @ y - e1) / beta; res.append(r)
        if r < tol or H[k + 1, k] < 1e-14 * beta: break
        V.append(w / H[k + 1, k])
    Zm = np.array(Z).T; xs = []
    for j in range(1, len(Z) + 1):
        e1 = np.zeros(j + 1); e1[0] = beta
        y = np.linalg.lstsq(H[:j + 1, :j], e1, rcond=None)[0]; xs.append(Zm[:, :j] @ y)
    return xs, res

def run(M, mots_names, rows='mpos', ek=1e-8, er=1e-8, kmax=150, pinv=False, sscale=1., epre=0, parts='both', lump='cell', inner='lu'):
    K = M.K; d = K.diagonal(); act = d > 0
    Ke = (K + ek * sp.diags(d)).tocsr()
    B = M.B; ract = np.asarray(abs(B).sum(1)).ravel() > 0; nra = ract.sum()
    Mrow = M.Mp[{'plain': 0, 'mpos': 1, 'm': 2}[rows]]
    dm = Mrow.diagonal(); mok = dm > 0
    Ms = (Mrow + sp.diags(np.where(mok, 0., 1.))).tocsc(); mlu = spl.splu(Ms)
    Mer = M.Mp[1]; Li = None; Lnnz = 0
    if M.a and parts != 'fric': Li, Lm = rowinertia(M, lump, inner); Lnnz = Lm.nnz
    if inner == 'mg':
        gsm = GS(Mrow); mso = lambda b: gsm.bwd(gsm.fwd(np.zeros_like(b), b), b)
    else: mso = mlu.solve
    t0 = time.time(); mg = MG(Ke, M.n, M.nlev, ek, pinv); tset = time.time() - t0
    if epre: Ke = K; er = 0.   # e only in the solver's patches, not in the equations
    nu = M.nu
    def proj(p): 
        p = np.where(ract, p, 0.); return p - ract * (p.sum() / nra)
    def A(x):
        u, p = x[:nu], proj(x[nu:])
        return np.concatenate([Ke @ u + B.T @ p, proj(B @ u) - er * proj(Mer @ p)])
    def Pinv(r):
        g = proj(r[nu:]); zp = 0.
        if parts != 'inert' or not M.a: zp = zp - sscale * proj(mso(g))
        if Li is not None: zp = zp - M.a * proj(Li(g))
        zu = mg.vc(np.where(act, r[:nu] - B.T @ zp, 0.))
        return np.concatenate([zu, zp])
    res = {}
    for im, nm in enumerate(mots_names):
        b = np.concatenate([np.where(act, M.fu[im], 0.), proj(M.fp[im])])
        t0 = time.time(); xs, rs = fgmres(A, Pinv, b, kmax, 1e-13); tt = time.time() - t0
        us = xs[-1][:nu]; E = us @ (Ke @ us)
        err = np.array([(x[:nu] - us) @ (Ke @ (x[:nu] - us)) / E for x in xs])
        conv = rs[-1] < 1e-11
        nE = int(np.argmax(err <= 1e-8)) + 1 if (err <= 1e-8).any() else -1
        nR = int(np.argmax(err <= 1e-16)) + 1 if (err <= 1e-16).any() and conv else -1
        Jm = M.J0[im] + .5 * us @ (Ke @ us) - M.fu[im] @ us
        res[nm] = dict(n2=int(np.argmax(err <= 1e-2)) + 1, nE=nE, nR=nR, its=len(xs), res=float(rs[-1]), conv=bool(conv), J=float(Jm), J0=float(M.J0[im]), divres=float(np.linalg.norm(proj(B @ us) - proj(M.fp[im])) / max(np.linalg.norm(proj(M.fp[im])), 1e-300)), sec=round(tt, 1))
    info = dict(nu=int(act.sum()), nrows=int(nra), cells=int(np.prod(M.n)), pieces=len(M.cell), pts=int(M.npts), nlev=M.nlev, nnzK=int(K.nnz), nnzB=int(B.nnz), nnzL=int(Lnnz), solver_stored=int(mg.stored), setup_sec=round(tset, 1),
                mindiag=float(d[act].min() / d.max()))
    return res, info

def main():
    out = sys.argv[1]; kw = dict(a.split('=') for a in sys.argv[2:])
    f = lambda k, dv: [float(v) for v in kw[k].split(',')] if k in kw else dv
    L = f('L', [4., 4., 4.]); size = f('size', [1., 1., .5]); gap = float(kw.get('gap', .1)); h = float(kw.get('h', 1.))
    pos = f('pos', [L[0] / 2, L[1] / 2]); off = f('off', [.37, .21, .13])
    lo = [pos[0] - size[0] / 2, pos[1] - size[1] / 2, gap]; hi = [pos[0] + size[0] / 2, pos[1] + size[1] / 2, gap + size[2]]
    bodies = [(lo, hi)]
    if 'sep' in kw:   # second body beside the first, sep apart in x
        sp_ = float(kw['sep']); bodies.append(([hi[0] + sp_, lo[1], lo[2]], [hi[0] + sp_ + size[0], hi[1], hi[2]]))
    nb = len(bodies); z = ([0, 0, 0], [0, 0, 0])
    mall = {'push': ([0, 0, 1.], [0, 0, 0]), 'slide': ([1., 0, 0], [0, 0, 0]), 'tilt': ([0, 0, 0], [0, 1., 0])}
    names = kw.get('mot', 'push,slide,tilt').split(',')
    mall['rand'] = mall['push']; mots = [[mall[n]] + [z] * (nb - 1) for n in names]
    t0 = time.time()
    M = Model(L, bodies, h, off, float(kw.get('H0', 1.)), int(kw.get('ng', 4)), int(kw.get('dif', 0)), 1.)
    M.assemble(mots); ta = time.time() - t0
    recs = []
    arms = kw.get('arms', 'both/cell/lu').split(',')
    for a in f('a', [0.]):
        M.seta(a)
        for i, n in enumerate(names):   # a rough load on everything, rows' side zero
            if n == 'rand': M.fu[i] = np.sqrt(M.K.diagonal()) * np.random.default_rng(1).standard_normal(M.nu); M.fp[i] = 0.; M.J0[i] = 0.
        for arm in arms:
            pt, lm, inn = arm.split('/')
            if a == 0 and arm != arms[0] and inn == 'lu': continue
            res, info = run(M, names, kw.get('rows', 'm' if M.dif else 'mpos'), float(kw.get('ek', 1e-8)), float(kw.get('er', 0.)), int(kw.get('kmax', 150)), False, 2., int(kw.get('epre', 0)), pt, lm, inn)
            info['asm_sec'] = round(ta, 1); recs.append(dict(args=kw, a=a, arm=arm, info=info, res=res))
            json.dump(recs, open(out, 'w'), indent=1)
            print(out, ' '.join(v for v in sys.argv[2:] if v[:2] != 'a=' and v[:5] != 'arms='), '| a %g %s' % (a, arm), '| nE', '/'.join(str(res[n]['nE']) for n in names), '| nR', '/'.join(str(res[n]['nR']) for n in names),
              '| J', '/'.join('%.8g' % res[n]['J'] for n in names), '| div', '%.0e' % max(res[n]['divres'] for n in names), 'dofs', info['nu'], 'lev', info['nlev'], 'conv', ''.join('ny'[res[n]['conv']] for n in names), 'sec', info['setup_sec'], [res[n]['sec'] for n in names], flush=True)

if __name__ == '__main__': main()
