"""Starts and loop on a System: merge tree with its local solves (rank cut 1e-10), scalar graph map, face-carrier graph map, single CG, reference."""
import numpy as np
import scipy.linalg as sla
import bf

CUT, TOL = 1e-10, 1e-10


def closing(rows, adj, wt):
    where = {r: i for i, r in enumerate(rows)}
    seen, T, sets = set(), [], []
    for r in rows:
        if r in seen:
            continue
        comp, st = [r], [r]; seen.add(r)
        while st:
            for j in adj.get(st.pop(), ()):
                if j in where and j not in seen:
                    seen.add(j); comp.append(j); st.append(j)
        v = np.zeros(len(rows))
        for j in comp:
            v[where[j]] = np.sqrt(wt[j])
        T.append(v / np.linalg.norm(v)); sets.append(sorted(comp))
    return np.array(T).reshape(len(T), len(rows)), sets


def local(D, G, t, restore=False):
    """METHOD 3.4: energy-orthonormal functions, rank cut, kernel and restoring map. D, G on the chosen functions"""
    c = 1 / np.linalg.norm(D, axis=0)
    A = D * c
    R = np.linalg.qr(A, mode='r') if len(A) > A.shape[1] else A
    U, sa, Vt = np.linalg.svd(R)
    k = int((sa > CUT * sa[0]).sum())
    F = c[:, None] * (Vt[:k].T / sa[:k])
    Q = np.linalg.svd(t)[2][len(t):] if len(t) else np.eye(len(G))
    info = dict(cut=len(c) - k, short=0, amp=0.0)
    if len(Q) == 0:
        return F, np.zeros((len(c), len(G))), info
    U, sv, Vm = np.linalg.svd((Q @ G) @ F)
    rk = int((sv > TOL * sv[0]).sum()) if len(sv) and sv[0] > 0 else 0
    info.update(short=len(Q) - rk, amp=float(1 / sv[rk - 1]) if rk else 0.0)
    T = F @ (Vm[:rk].T / sv[:rk]) @ (U[:, :rk].T @ Q) if restore else None
    return F @ Vm[rk:].T, T, info


class Tree:
    """levels of METHOD 3.2 to 3.9 in 2-D; coarse functions: lattice functions of the coarser mesh and the face functions between its cells"""

    def __init__(s, sy, Bs, wt3):
        m = sy.mesh
        s.stat = dict(amp=0.0, short=0, cut=0, pshort=0)
        nl = sy.nl
        l = dict(mesh=m, D=sy.D, cell=sy.cell, G=Bs, crow=[[3 * i, 3 * i + 1, 3 * i + 2] for i in range(nl)], wt=np.array(wt3) ** 2,
                 mean=np.arange(3 * nl) % 3 == 0, edges=[(3 * a, 3 * b) for a, b in sy.join], wet=list(map(int, sy.wet)))
        p = sy.pose
        # leaf level: nodal ids, own coefficients from nodal values, face functions
        nid = np.where(sy.pos[:2 * m.nn] >= 0)[0]
        l['node'] = (nid // 2, nid % 2, sy.pos[nid])
        l['ownmap'] = []
        for n, C in p.own.items():
            k = len(C['own'])
            if k == 0:
                continue
            u = (np.array([.1, .5, .9])[:, None] * np.ones(3)).ravel(), (np.array([.1, .5, .9]) * np.ones(3)[:, None]).ravel()
            x, y = C['a'][0] + u[0] * C['l'][0], C['a'][1] + u[1] * C['l'][1]
            v = p.cand(C, x, y)[0]
            v = v @ C['N'] if C['N'] is not None else v
            h = m.hc[n]; NX, NY = bf.q2(x / h)[0], bf.q2(y / h)[0]
            N = (NY[:, :, None] * NX[:, None, :]).reshape(9, 9)[:, C['own']]
            sc = np.linalg.norm(v, axis=0)
            X = np.linalg.lstsq(v / sc, N, rcond=None)[0] / sc[:, None]
            l['ownmap'].append((m.Tid[n], m.T[n][C['own']], X, C['ids']))
        l['bw'] = [(j, a, b) for j, a, b in sy.bw]
        l['pos'] = sy.pos
        s.lv, s.P, s.Tt, s.R, s.patch = [l], [], [], [], []
        while not (len(l['mesh'].regs) == 0 and l['mesh'].nx <= 2):
            s.supp(l); s.patch.append(s.patches(l)); l = s.merge(l); s.lv.append(l)
        rows = list(range(len(l['G'])))
        t, _ = s.close(l, rows)
        s.Y0, s.T0, info = local(l['D'], l['G'], t, True); s.note(info)

    def note(s, i, patch=False):
        if patch:
            s.stat['pshort'] += i['short']
        else:
            s.stat['amp'] = max(s.stat['amp'], i['amp']); s.stat['short'] += i['short']
        s.stat['cut'] += i['cut']

    def supp(s, l):
        nz = l['D'] != 0
        S = np.zeros((len(l['crow']), nz.shape[1]), bool)
        np.logical_or.at(S, l['cell'], nz)
        l['S'] = S

    def close(s, l, rows):
        if 'adj' not in l:
            a = {}
            for i, j in l['edges']:
                a.setdefault(i, set()).add(j); a.setdefault(j, set()).add(i)
            l['adj'] = a
        mr = [r for r in rows if l['mean'][r]]
        t, sets = closing(mr, l['adj'], l['wt'])
        T = np.zeros((len(t), len(rows))); T[:, [rows.index(r) for r in mr]] = t
        return T, sets

    def patches(s, l):
        S = l['S']; cs = sorted({tuple(np.where(S[:, j])[0]) for j in range(S.shape[1])}, key=lambda q: (-len(q), q))
        big = []
        for q in cs:
            if not any(set(q) <= set(b) for b in big):
                big.append(q)
        m = l['mesh']; K = len(m.regs); out = []
        for q in sorted(big):
            if K > 0 and not any(m.lev[l['wet'][c]] == K for c in q):
                continue
            ins = np.zeros(len(S), bool); ins[list(q)] = True
            C = np.where(~S[~ins].any(0))[0]
            rw = np.isin(l['cell'], q)
            rows = [r for c in q for r in l['crow'][c]]
            t, _ = s.close(l, rows)
            Y, _, i = local(l['D'][np.ix_(rw, C)], l['G'][np.ix_(rows, C)], t); s.note(i, True)
            if Y.shape[1]:
                out.append((C, Y, rw, l['D'][np.ix_(rw, C)]))
        return out

    def merge(s, l):
        m = l['mesh']; K = len(m.regs)
        c = bf.Mesh(m.nx, m.ny, m.regs[:-1], m.H) if K else bf.Mesh(m.nx // 2, m.ny // 2, (), 2 * m.H)
        shift = 0 if K else 1
        par = []                                                         # leaf of the coarse mesh over each wet cell
        for n in l['wet']:
            k, i, j = m.leaves[n]
            key = (k, i, j) if K and k < K else (k - 1, i >> 1, j >> 1) if K else (0, i >> 1, j >> 1)
            par.append(c.id[key])
        cw = sorted(set(par)); ci = {n: i for i, n in enumerate(cw)}
        par = np.array([ci[x] for x in par]); nch = np.bincount(par)
        merged = np.array([nch[i] > 1 or c.hc[cw[i]] > m.hc[l['wet'][int(np.where(par == i)[0][0])]] for i in range(len(cw))])
        # values of the coarse lattice functions at the fine nodes
        X = m.xy * m.q; V = np.zeros((m.nn, c.nn)); done = np.zeros(m.nn, bool)
        lo = c.i0 * c.q
        for n in range(c.nl):
            h = c.hc[n]; a = X - lo[n]
            g = (a >= -1e-12).all(1) & (a <= h + 1e-12).all(1) & ~done
            if g.any():
                NX, NY = bf.q2(a[g, 0] / h)[0], bf.q2(a[g, 1] / h)[0]
                W = (NY[:, :, None] * NX[:, None, :]).reshape(-1, 9) @ c.T[n]
                q = np.where(g)[0]; V[np.ix_(q, c.Tid[n])] += W; done |= g
        cn = np.where(~c.boxn)[0]
        nf = l['D'].shape[1]
        E = np.zeros((nf, 2 * len(cn)))
        nn, cc, ps = l['node']
        for d in range(2):
            g = cc == d; E[ps[g], d::2] = V[np.ix_(nn[g], cn)]
        for tid, T, X_, ids in l['ownmap']:
            v = X_ @ T @ V[np.ix_(tid, cn)]
            for d in range(2):
                q = l['pos'][2 * ids + d]; E[q, d::2] = v
        keepbw = [(j, int(par[a]), int(par[b])) for j, a, b in l['bw'] if par[a] != par[b]]
        I = np.zeros((nf, len(keepbw))); I[[j for j, _, _ in keepbw], np.arange(len(keepbw))] = 1
        E = np.concatenate([E, I], 1)
        nr = len(l['G']); Tt = np.zeros((nf, nr)); Rr, crow, wt, mean, rowof = [], [], [], [], -np.ones(nr, int)
        S = l['S']
        for e in range(len(cw)):
            ch = np.where(par == e)[0]; rows = [r for x in ch for r in l['crow'][x]]; cr = []
            if not merged[e]:
                for r in rows:
                    v = np.zeros(nr); v[r] = 1; rowof[r] = len(Rr); cr.append(len(Rr)); Rr.append(v); wt.append(l['wt'][r]); mean.append(l['mean'][r])
                crow.append(cr); continue
            t, sets = s.close(l, rows)
            if len(rows) > len(t):
                ins = np.zeros(len(S), bool); ins[ch] = True
                C = np.where(~S[~ins].any(0))[0]
                if len(C):
                    rw = np.isin(l['cell'], ch)
                    _, T, i = local(l['D'][np.ix_(rw, C)], l['G'][np.ix_(rows, C)], t, True); s.note(i)
                    Tt[np.ix_(C, rows)] = T
            for i in range(len(t)):
                v = np.zeros(nr); v[rows] = t[i]; cr.append(len(Rr))
                for r in sets[i]:
                    rowof[r] = len(Rr)
                Rr.append(v); wt.append(sum(l['wt'][r] for r in sets[i])); mean.append(True)
            crow.append(cr)
        R = np.array(Rr); P = E - Tt @ (l['G'] @ E); D = l['D'] @ P
        live = np.linalg.norm(l['D'] @ E, axis=0) > 0
        P, D = P[:, live], D[:, live]
        new = -np.ones(E.shape[1], int); new[live] = np.arange(live.sum())
        ed = sorted({(min(rowof[i], rowof[j]), max(rowof[i], rowof[j])) for i, j in l['edges'] if rowof[i] != rowof[j]})
        s.P.append(P); s.Tt.append(Tt); s.R.append(R)
        cell = par[l['cell']]; DD, ce = [], []
        for e in range(len(cw)):                                         # exact compression, cell by cell; a function without support there keeps an exact zero
            sub = D[cell == e]; far = ~(S[par == e].any(0) @ (abs(P) > 0))
            sub[:, far] = 0; nz = np.where(~far)[0]
            q = np.linalg.qr(sub[:, nz], mode='r') if len(nz) else np.zeros((0, 0))
            a = np.zeros((len(q), D.shape[1])); a[:, nz] = q; DD.append(a); ce += [e] * len(q)
        nid = np.concatenate([2 * cn, 2 * cn + 1]); ps = np.concatenate([np.arange(0, 2 * len(cn), 2), np.arange(1, 2 * len(cn), 2)])
        g = live[ps]
        out = dict(mesh=c, D=np.concatenate(DD), cell=np.array(ce), G=R @ l['G'] @ P, crow=crow, wt=np.array(wt), mean=np.array(mean), edges=ed, wet=cw,
                   node=(nid[g] // 2, nid[g] % 2, new[ps[g]]), ownmap=[], bw=[(int(new[2 * len(cn) + k]), a, b) for k, (_, a, b) in enumerate(keepbw)])
        return out

    def once(s, g):
        r, xs = g, []
        for l, T, R in zip(s.lv, s.Tt, s.R):
            x = T @ r; xs.append(x); r = R @ (r - l['G'] @ x)
        x = s.T0 @ r
        for P, xl in zip(s.P[::-1], xs[::-1]):
            x = P @ x + xl
        return x

    def onceT(s, f):
        x, ys = f, []
        for T, P in zip(s.Tt, s.P):
            ys.append(T.T @ x); x = P.T @ x
        p = s.T0.T @ x
        for l, T, R, y in zip(s.lv[-2::-1], s.Tt[::-1], s.R[::-1], ys[::-1]):
            p = R.T @ p; p = p - T.T @ (l['G'].T @ p) + y
        return p

    def cycle(s, b, i=0):
        if i == len(s.lv) - 1:
            return s.Y0 @ (s.Y0.T @ b)
        D = s.lv[i]['D']; x = np.zeros_like(b); y = np.zeros(len(D))
        for C, Y, rw, DC in s.patch[i]:
            dx = Y @ (Y.T @ (b[C] - DC.T @ y[rw])); x[C] += dx; y[rw] += DC @ dx
        dx = s.P[i] @ s.cycle(s.P[i].T @ (b - D.T @ y), i + 1); x += dx; y += D @ dx
        for C, Y, rw, DC in s.patch[i][::-1]:
            dx = Y @ (Y.T @ (b[C] - DC.T @ y[rw])); x[C] += dx; y[rw] += DC @ dx
        return x

    def numbers(s):
        """stored numbers: transfers and restoring maps, patches"""
        return dict(transfer=int(sum((P != 0).sum() for P in s.P)), restore=int(sum((T != 0).sum() for T in s.Tt) + s.T0.size), patch=int(sum(Y.size for pl in s.patch for _, Y, _, _ in pl) + s.Y0.size))


class Graph:
    """T g: mean rows by one scalar solve over the leaves, then each leaf's own functions for its rows x, y.
    carrier 'all': every function that is not own (Cholesky); 'face': the face functions alone, elimination without subtraction"""

    def __init__(s, sy, Bs, rs, carrier='all'):
        s.sy, s.Bs, s.rs, s.kind = sy, Bs, rs, carrier
        nl = s.nl = sy.nl; n = sy.n; di = 1 / sy.d; s.fail = None
        own = np.zeros(n, bool)
        for u in sy.own:
            own[u] = True
        s.lab = sy.sets(); s.ns = s.lab.max() + 1; s.one = 1 / rs[::3]     # the constant of a set in scaled rows
        B0 = sy.B[::3].copy(); w = np.where(own, 0.0, 1.0)
        S = (B0 * (w * di)) @ B0.T
        dg = np.diag(S).copy()
        s.anchor = np.array([np.where(s.lab == k)[0][np.argmax(dg[s.lab == k])] for k in range(s.ns)])
        s.keep = np.setdiff1d(np.arange(nl), s.anchor)
        if carrier == 'all':
            sd = s.sd = np.sqrt(dg[s.keep]); A = S[np.ix_(s.keep, s.keep)] / sd[:, None] / sd
            ev = np.linalg.eigvalsh(A); s.cond = float(ev[-1] / ev[0]) if ev[0] > 0 else np.inf
            try:
                s.L = np.linalg.cholesky(A); s.piv = float(np.diag(s.L).min() ** 2)
            except np.linalg.LinAlgError as ex:
                s.fail = 'cholesky'; s.L = None; s.piv = 0.0
            s.C = (w * di)[:, None] * B0.T
            s.nnz = int((np.abs(np.tril(A)) > 0).sum())
        else:
            W = np.zeros((nl, nl)); s.C = np.zeros((n, nl)); s.cond = s.piv = np.nan
            for j, a, b in sy.bw:
                f = B0[a, j]; s.C[j, a] = f * di[j]; s.C[j, b] = -f * di[j]
                W[a, b] += f * f * di[j]; W[b, a] = W[a, b]
            s.nnz = len(sy.bw)
            s.elim(W)
        r, c, v = [], [], []
        s.Q = np.zeros((n, 2 * nl)); s.im = np.array([j for j in range(3 * nl) if j % 3])
        for i, u in enumerate(sy.own):
            A = sy.D[sy.cell == i][:, u]; sc = 1 / np.linalg.norm(A, axis=0); Rt = np.linalg.qr(A * sc, mode='r')
            X = sla.solve_triangular(Rt, (sy.B[3 * i + 1:3 * i + 3][:, u] * sc).T, trans='T')
            cw = np.linalg.norm(X, axis=0); q, rr = np.linalg.qr(X / cw)
            s.Q[np.ix_(u, [2 * i, 2 * i + 1])] = sc[:, None] * sla.solve_triangular(Rt, q @ sla.solve_triangular(rr, np.diag(1 / cw), trans='T'))
        s.B = sy.B

    def elim(s, W):
        """order: least degree; ground weights a; every number is a sum, product or quotient of positive numbers"""
        W = W.copy(); anc = np.zeros(s.nl, bool); anc[s.anchor] = True
        a = W[:, anc].sum(1); left = [int(i) for i in s.keep]; s.steps = []; fill = 0
        while left:
            k = min(left, key=lambda i: ((W[i, left] > 0).sum(), i)); left.remove(k)
            nb = [j for j in left if W[k, j] > 0]; w = W[k, nb]; sm = w.sum() + a[k]
            s.steps.append((k, nb, w / sm, sm)); fill += len(nb) + 1
            W[np.ix_(nb, nb)] += np.outer(w, w) / sm; W[nb, nb] = 0
            a[nb] += w * (a[k] / sm)
        s.nf = fill

    def sinv(s, g):
        lam = np.zeros_like(g)
        if s.kind == 'all':
            sh = s.sd.reshape(-1, *[1] * (g.ndim - 1))
            lam[s.keep] = sla.cho_solve((s.L, True), g[s.keep] / sh) / sh
            return lam
        g = g.copy()
        for k, nb, f, sm in s.steps:
            if nb:
                g[nb] += np.multiply.outer(f, g[k])
        for k, nb, f, sm in s.steps[::-1]:
            lam[k] = g[k] / sm + (np.tensordot(f, lam[nb], 1) if nb else 0)
        return lam

    def T(s, g):
        """raw rows in, unknowns out. face: flux from the difference of the two potentials"""
        lam = s.sinv(g[::3])
        if s.kind == 'all':
            u = s.C @ lam
        else:
            u = np.zeros((s.sy.n,) + g.shape[1:])
            for j, a, b in s.sy.bw:
                u[j] = s.C[j, a] * (lam[a] - lam[b])
        return u + s.Q @ (g[s.im] - s.B[s.im] @ u)

    def Tt(s, f):
        pm = s.Q.T @ f; r = f - s.B[s.im].T @ pm
        p = np.zeros((3 * s.nl,) + f.shape[1:]); p[s.im] = pm
        p[::3] = s.sinv(s.C.T @ r)
        return p

    def numbers(s):
        return dict(matrix=int(s.nnz), factor=int((s.L != 0).sum()) if s.kind == 'all' and s.L is not None else getattr(s, 'nf', 0), carriers=int((s.C != 0).sum()), own=int((s.Q != 0).sum()))


class Problem:
    def __init__(s, sy):
        s.sy = sy
        w = np.sqrt(((sy.B ** 2) / sy.d).sum(1)); s.rs = 1 / w           # each row over its strength
        s.Bs = sy.B * s.rs[:, None]
        s.lab = sy.sets(); s.ns = s.lab.max() + 1
        s.one = 1 / s.rs[::3]

    def pj(s, g):
        """scaled rows: one constant a joined set taken out"""
        h = g.copy()
        for k in range(s.ns):
            q = s.lab == k; o = s.one[q] / np.linalg.norm(s.one[q]); h[::3][q] -= o * (o @ g[::3][q])
        return h

    def rows(s, u, g, BU=None):
        """raw mean rows left over the largest datum; all scaled rows; net of each side"""
        r = g - (s.sy.B @ u if BU is None else BU(u))
        return dict(mean=float(abs(r[::3]).max()), scaled=float(np.linalg.norm(r * s.rs) / max(np.linalg.norm(g * s.rs), 1e-300)))


def loop(pr, F, g, U, cyc, read, back, uref, limit=60, stop=1e-10, sign=-1.0, BT=None, BU=None, cy=None):
    """single CG on the rows; whole = residual over the load; scl = residual over the size of its terms; en = energy error over the reference's"""
    BU = BU or (lambda u: sy.B @ u)
    sy = pr.sy; D, B = sy.D, pr.Bs; gs = g * pr.rs
    si = 1 / np.sqrt(sy.d)
    fn = np.sqrt(((F * si) ** 2).sum() + (gs ** 2).sum()); eR = np.linalg.norm(D @ uref); H = []; q = None
    aD, aB = abs(D), abs(B)
    for k in range(limit + 1):
        y = D @ U; rr = F - D.T @ y
        if cy is not None:
            a = cy.read(rr); r2 = rr - cy.BT(a); b_ = cy.read(r2); r2 = r2 - cy.BT(b_); p = pr.pj(cy.pot((a[0] + b_[0], a[1] + b_[1])) / pr.rs)
        else:
            p = pr.pj(read(rr))
        if cy is not None:
            pass
        elif BT is None:
            r2 = rr - B.T @ p
        else:                                                            # by face: differences of the multiplier first, and a second read
            p = read(rr) * pr.rs; r2 = rr - BT(p); p2 = read(r2) * pr.rs; r2 = r2 - BT(p2); p = pr.pj((p + p2) / pr.rs)
        gq = (g - BU(U)) * pr.rs
        wh = np.sqrt(((r2 * si) ** 2).sum() + (gq ** 2).sum()) / fn
        sc = np.linalg.norm(r2 * si) / np.linalg.norm(si * (aD.T @ (aD @ abs(U)) + aB.T @ abs(p) + abs(F)))
        H.append(dict(whole=float(wh), scl=float(sc), en=float(np.linalg.norm(D @ (U - uref)) / eR), **pr.rows(U, g, BU)))
        if k == limit or not np.isfinite(wh) or wh < stop:
            break
        z = cyc(r2)
        if back is not None:
            z = z + sign * (back(BU(z)) if cy is None else cy.back(z))
        dz = D @ z
        if q is not None:
            for _ in range(2):
                a = dq @ dz; z, dz = z - a * q, dz - a * dq
        n = np.linalg.norm(dz)
        if not n > 0 or not np.isfinite(n):
            H[-1]['broke'] = 1; break
        q, dq = z / n, dz / n; U = U + q * (q @ r2)
    H[-1]['p'] = p * pr.rs
    return U, H


def ldlu(A, b):
    """LU with row pivoting in 80-bit numbers"""
    A = A.copy(); n = len(A); pv = np.arange(n)
    for k in range(n - 1):
        j = k + int(np.argmax(abs(A[k:, k])))
        if j != k:
            A[[k, j]] = A[[j, k]]; pv[[k, j]] = pv[[j, k]]
        i = k + 1 + np.nonzero(A[k + 1:, k])[0]
        if len(i):
            A[i, k] /= A[k, k]; c = k + 1 + np.nonzero(A[k, k + 1:])[0]
            A[np.ix_(i, c)] -= np.outer(A[i, k], A[k, c])
    return A, pv


def lsolve(LU, b):
    A, pv = LU; x = b[pv].copy(); n = len(x)
    for k in range(n):
        x[k + 1:] -= A[k + 1:, k:k + 1] * x[k]
    for k in range(n - 1, -1, -1):
        x[k] /= A[k, k]; x[:k] -= A[:k, k:k + 1] * x[k]
    return x


def reference(pr, Fs, gs, anchors, orders=2, face=None):
    """least energy with the rows, (n, columns), and the relative energy difference of two elimination orders"""
    sy = pr.sy; ld = np.longdouble; si = 1 / np.sqrt(sy.d); D = (sy.D * si).astype(ld); n = sy.n
    rows = np.setdiff1d(np.arange(3 * sy.nl), 3 * anchors); B = (pr.Bs[rows] * si).astype(ld)
    if face is not None:                                                 # mean rows as sums over faces, in 80-bit numbers
        N, Phi = face; b3 = pr.sy.B.astype(ld); b3[::3] = N.astype(ld) @ Phi.astype(ld); B = b3[rows] * pr.rs[rows][:, None] * si
    K = np.zeros((n, n), ld)
    for i in range(sy.nl):
        r = sy.cell == i; c = np.nonzero(sy.D[r].any(0))[0]; a = D[np.ix_(r, c)]; K[np.ix_(c, c)] += a.T @ a
    M = np.block([[K, B.T], [B, np.zeros((len(rows),) * 2, ld)]])
    b = np.concatenate([Fs * si[:, None], (gs * pr.rs[:, None])[rows]]).astype(ld); out = []
    ps = np.zeros((3 * sy.nl, b.shape[1]))
    for o in range(orders):
        q = np.arange(len(M)) if o == 0 else np.random.default_rng(7).permutation(len(M))
        LU = ldlu(M[np.ix_(q, q)], None); x = lsolve(LU, b[q])
        for _ in range(3):
            x += lsolve(LU, b[q] - M[np.ix_(q, q)] @ x)
        y = np.empty_like(x); y[q] = x; out.append(y[:n])
        if o == 0:
            ps[rows] = (y[n:] * pr.rs[rows][:, None]).astype(float)
    e = np.sqrt(((D @ (out[0] - out[-1])) ** 2).sum(0) / ((D @ out[0]) ** 2).sum(0))
    return (out[0] * si[:, None]).astype(float), e.astype(float), ps


# the arm with data by face carried by the face function (asked for by the coordinator at 04:02; first looked at without a card, see PRED.md)
class Cycles:
    """The same map as Graph(carrier='face') for corrections and for the read, written with face numbers only. The part of the face fluxes f that is a circulation
    (no net flux in any leaf) is removed through the closed walks of the face graph (fundamental ones of the tree of largest weights);
    what is left goes on the face functions. No sum over a region, no potential: a face that is the only way out keeps its own flux exactly."""

    def __init__(s, sy, Phi, J, G):
        s.sy, s.Phi, s.J, s.G = sy, Phi, J, G
        m = len(J); s.j = np.zeros(m, int); key = {(int(a), int(b)): k for k, (a, b) in enumerate(J)}
        assert len(key) == m
        s.j[:] = -1
        for j, a, b in sy.bw:                                      # one carrier a face: of several (one a wet interval) the cheapest
            k = key[int(a), int(b)]; o = s.j[k]
            if o < 0 or Phi[k, j] ** 2 / sy.d[j] > Phi[k, o] ** 2 / sy.d[o]:
                s.j[k] = j
        assert (s.j >= 0).all()
        s.phi = Phi[np.arange(m), s.j]; s.wi = sy.d[s.j] / s.phi ** 2
        par = list(range(sy.nl)); adj = {i: [] for i in range(sy.nl)}; off = []

        def find(i):
            while par[i] != i:
                i = par[i]
            return i
        for k in np.argsort(s.wi, kind='stable'):
            a, b = map(int, J[k])
            if find(a) == find(b):
                off.append(k)
            else:
                par[find(a)] = find(b); adj[a].append((b, k, 1.0)); adj[b].append((a, k, -1.0))
        up = {}; dep = {}; s.order = []
        for r in range(sy.nl):
            if r in dep:
                continue
            dep[r] = 0; st = [r]; up[r] = None
            while st:
                i = st.pop(); s.order.append(i)
                for b, k, sg in adj[i]:
                    if b not in dep:
                        dep[b] = dep[i] + 1; up[b] = (i, k, sg); st.append(b)          # walking i -> b runs along face k with sign sg
        s.up = up; s.ontree = np.ones(m, bool); s.ontree[off] = False
        Z = s.Z = np.zeros((m, len(off)))
        for c, k in enumerate(off):
            a, b = map(int, J[k]); Z[k, c] = 1.0                                       # a -> b, back along the tree
            while a != b:
                if dep[b] >= dep[a]:
                    i, q, sg = up[b]; Z[q, c] -= sg; b = i
                else:
                    i, q, sg = up[a]; Z[q, c] += sg; a = i
        M = Z.T @ (s.wi[:, None] * Z); s.sc = 1 / np.sqrt(np.diag(M)); s.L = np.linalg.cholesky(M * np.outer(s.sc, s.sc)) if len(off) else None
        s.im = G.im

    def msolve(s, x):
        return s.sc * sla.cho_solve((s.L, True), s.sc * x) if s.L is not None else x

    def back(s, z):
        f = s.Phi @ z; d = f - s.Z @ s.msolve(s.Z.T @ (s.wi * f))
        u = np.zeros(s.sy.n); u[s.j] = d / s.phi
        return u + s.G.Q @ (s.sy.B[s.im] @ z - s.sy.B[s.im] @ u)

    def read(s, f):
        """drops of the multiplier over the faces, and the multipliers of the rows x, y"""
        pm = s.G.Q.T @ f; r = f - s.sy.B[s.im].T @ pm; e = r[s.j] / s.phi
        return e - s.wi * (s.Z @ s.msolve(s.Z.T @ e)), pm

    def BT(s, q):
        return s.Phi.T @ q[0] + s.sy.B[s.im].T @ q[1]

    def pot(s, q):
        """potentials, for the report: summed along the tree; each set from its first leaf"""
        p = np.zeros(3 * s.sy.nl); p[s.im] = q[1]
        for i in s.order:
            if s.up[i] is not None:
                a, k, sg = s.up[i]; p[3 * i] = p[3 * a] - sg * q[0][k]
        return p

    def start(s, phi, gxy):
        """field with the face data phi (net of every leaf; a circulation is free) and the rows x, y"""
        f = phi; d = f - s.Z @ s.msolve(s.Z.T @ (s.wi * f)); u = np.zeros(s.sy.n); u[s.j] = d / s.phi
        return u + s.G.Q @ (gxy - s.sy.B[s.im] @ u)

    def cuts(s):
        """one row a tree edge: the net flux through the faces that part the set there; formed from those faces only"""
        m, off = s.Z.shape; k_off = [int(np.nonzero((s.Z[:, c] == 1) & ~s.ontree)[0][0]) for c in range(off)]
        C = np.zeros((int(s.ontree.sum()), m)); tr = np.nonzero(s.ontree)[0]
        for r, t in enumerate(tr):
            C[r, t] = 1; C[r, k_off] = -s.Z[t]
        return C


def refcut(sy, Phi, cy, Fs, phis, gxy, im):
    """80-bit reference on cut rows (data by face); exactly dependent functions left out (same space)"""
    ld = np.longdouble; si = 1 / np.sqrt(sy.d); use = np.ones(sy.n, bool); ndep = 0; X = sy.D * si
    while True:
        c = np.nonzero(use)[0]; _, sg, vt = np.linalg.svd(X[:, c], full_matrices=False)
        if sg[-1] > 1e-11:
            break
        ndep += 1; use[c[np.argmax(abs(vt[-1]))]] = False
    C = cy.cuts().astype(ld); P = C @ Phi.astype(ld); c = np.nonzero(use)[0]; n = len(c)
    R = np.concatenate([P, sy.B[im].astype(ld)]) * si; q = np.concatenate([C @ phis.astype(ld), gxy.astype(ld)])
    w = 1 / np.sqrt((R[:, c] ** 2).sum(1)); R = (R * w[:, None])[:, c]; q = q * w[:, None]
    D = X[:, c].astype(ld); K = D.T @ D
    M = np.block([[K, R.T], [R, np.zeros((len(R),) * 2, ld)]]); b = np.concatenate([(Fs * si[:, None])[c].astype(ld), q]); out = []
    for o in range(2):
        z = np.random.default_rng(o).permutation(len(M)); A = M[np.ix_(z, z)]; LU = ldlu(A, None); x = lsolve(LU, b[z])
        for _ in range(3):
            x += lsolve(LU, b[z] - A @ x)
        y = np.empty_like(x); y[z] = x; out.append(y[:n])
    e = np.sqrt(((D @ (out[0] - out[1])) ** 2).sum(0) / ((D @ out[0]) ** 2).sum(0)); u = np.zeros((sy.n, Fs.shape[1])); u[c] = (out[0] * si[c][:, None]).astype(float)
    S = np.linalg.svd(np.linalg.solve(np.linalg.cholesky(K.astype(float)), R.T.astype(float)), compute_uv=False)
    return u, e.astype(float), ndep, float(S[-1])
