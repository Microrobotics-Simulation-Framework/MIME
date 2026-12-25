"""two 2-D forms of slow flow on one cut lattice, their nested halves and doubles, and local estimates of the error of every cell's mean velocity"""
import sys, json, math, time, traceback
import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import base, scenes
from cut import cut, grade
from ref2 import Ref
from jet import T, var
V13 = (0, 1, 2, 3, 4, 5, 6, 9, 14, 15, 16, 18, 19); r2 = 2 ** .5


class Join:
    def __init__(s): s.p = {}
    def f(s, a):
        s.p.setdefault(a, a)
        while s.p[a] != a: s.p[a] = s.p[s.p[a]]; a = s.p[a]
        return a
    def u(s, a, b): s.p[s.f(a)] = s.f(b)


def pieces(cell, J, k):
    """connected parts of every box of k x k fine cells; nodes of the parts (one copy a side)"""
    n = len(cell); q = cell // k; U = Join(); [U.f(i) for i in range(n)]
    for a, b, d in J:
        if (q[a] == q[b]).all(): U.u(a, b)
    root = np.array([U.f(i) for i in range(n)]); lab = np.unique(root, return_inverse=True)[1]; pc = np.zeros((lab.max() + 1, 2), int); pc[lab] = q; W = Join(); [W.f((p, a, b)) for p in range(len(pc)) for a in range(3) for b in range(3)]
    for a, b, d in J:
        A, B = lab[a], lab[b]
        if (q[a] == q[b]).all(): continue
        for m in range(3): W.u((A, 2, m), (B, 0, m)) if d == 0 else W.u((A, m, 2), (B, m, 0))
    key = [W.f((p, a, b)) for p in range(len(pc)) for a in range(3) for b in range(3)]; ids = {x: i for i, x in enumerate(dict.fromkeys(key))}; return lab, pc, np.array([ids[x] for x in key]).reshape(len(pc), 9), len(ids)


def lag(t): return np.stack([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)]), np.stack([4 * t - 3, 4 - 8 * t, 4 * t - 1])


class Form:
    """items: fine boxes with (dofs, stiffness, mean 2 x n, mass, rows 3 x n); dofs: motions, curve numbers, functions"""
    def __init__(s, form, C, S, mv, h, nq, small, ref, back):
        s.form, s.h, s.hf = form, h, h / 2; polys = [C] + S; sg = [-1] + [1] * len(S); A, cell, J = cut(polys, s.hf); s.cell, s.J = cell, J; gmin = min(small, 1.)
        B, frm = grade(A, np.concatenate(polys), 1., .03 * gmin, .5 * s.hf); x, y, w, own = base.points(B, nq); tr = frm[own]; s.npt = len(x); s.nm = 3 * len(mv); s.nc = len(S) if form == 'Z' else 0; s.nl = s.nm + s.nc
        if form == 'P': s.lab, s.pc, s.nod, s.nn = pieces(cell, J, 1); grp = s.lab[tr]; s.N = s.nl + 2 * s.nn; F = base.faces(polys, sg)
        else:
            s.i0, s.j0 = cell.min(0) // 4 * 4 - 8; s.ni, s.nj = cell.max(0) - [s.i0, s.j0] + 3 + 4; s.ns = s.ni * s.nj; key = (cell[:, 0] - s.i0) * s.nj + cell[:, 1] - s.j0; u, s.lab = np.unique(key, return_inverse=True); s.pc = np.stack([u // s.nj + s.i0, u % s.nj + s.j0], 1); grp = s.lab[tr]; s.N = s.nl + len(V13) * s.ns; F, Cm = base.panels(polys, sg, .5 * h, 2 * h)
        s.items = []; s.cross = []; s.sq = np.zeros((len(s.pc), s.nm)); s.ref = np.zeros((len(s.pc), 2, s.nm)); s.ref2 = 0 * s.ref; s.area = np.zeros(len(s.pc)); o = np.argsort(grp, kind='stable'); cu = np.searchsorted(grp[o], np.arange(len(s.pc) + 1))
        for p, (i, j) in enumerate(s.pc):
            q = o[cu[p]:cu[p + 1]]; px, py, wt = x[q], y[q], w[q]; X, Y = var(px, py, 3); tx, ty = px / s.hf - i, py / s.hf - j; E = []; s.area[p] = wt.sum()
            if form == 'Z':
                lift, num, L = base.shapes('S', S, mv, F, Cm, X, Y); f = lambda t: (np.stack([.5 * (1 - t) ** 2, .5 + t - t * t, .5 * t * t]), np.stack([t - 1, 1 - 2 * t, t]) / s.hf, np.stack([0 * t + 1, 0 * t - 2, 0 * t + 1]) / s.hf ** 2); (f0, f1, f2), (g0, g1, g2) = f(tx), f(ty); tn = lambda a, b: (a[:, None] * b[None]).reshape(9, -1); P0, P1, P2, P11, P12, P22 = tn(f0, g0), tn(f1, g0), tn(f0, g1), tn(f2, g0), tn(f1, g1), tn(f0, g2)
                E = [np.stack(lift + num, 0).transpose(0, 2, 1)]
                for k in V13: a0, ax, ay, axx, axy, ayy = L[k].c; xx = 2 * axx * P0 + 2 * ax * P1 + a0 * P11; yy = 2 * ayy * P0 + 2 * ay * P2 + a0 * P22; xy = axy * P0 + ax * P2 + ay * P1 + a0 * P12; E.append(np.stack([r2 * xy, -r2 * xy, yy - xx, a0 * P2 + ay * P0, -a0 * P1 - ax * P0], 1))
                nd = ((i - s.i0 + np.arange(3))[:, None] * s.nj + j - s.j0 + np.arange(3)[None]).ravel(); d = np.r_[np.arange(s.nl), (s.nl + nd[None] + np.arange(len(V13))[:, None] * s.ns).ravel()]
            else:
                pb = [None] * len(polys)
                for f in F: v = base.face_potential(f, X, Y); pb[f[5]] = v if pb[f[5]] is None else pb[f[5]] + v
                Ph = sum(pb[1:], pb[0]); I = Ph.inv(); we = (Ph * h + 1).inv(); z = 0 * px; vec = lambda a, b: np.stack([r2 * a[1], r2 * b[2], a[2] + b[1], a[0], b[0]]); O = np.zeros((3, len(px)))
                for k, b in enumerate(mv):
                    a = (pb[b + 1] * I); c = S[b].mean(0); rx = (a * (X - c[0])).c; ry = (a * (Y - c[1])).c; a = a.c; E += [vec(a, O), vec(O, a), vec(-ry, rx)]
                E = [np.stack(E)]; (f0, f1), (g0, g1) = lag(tx), lag(ty); tn = lambda a, b: (a[:, None] * b[None]).reshape(9, -1); N0, Nx, Ny = tn(f0, g0), tn(f1, g0) / s.hf, tn(f0, g1) / s.hf; a0, ax, ay = we.c[:3]; Q = np.stack([a0 * N0, a0 * Nx + ax * N0, a0 * Ny + ay * N0], 1); O = 0 * Q; E += [np.stack([vec(q_, z_) for q_, z_ in zip(Q, O)]), np.stack([vec(z_, q_) for q_, z_ in zip(Q, O)])]; d = np.r_[np.arange(s.nl), s.nl + s.nod[p], s.nl + s.nn + s.nod[p]]
            E = np.concatenate(E); e = (E[:, :3] * np.sqrt(wt)).reshape(len(d), -1); v = E[:, 3:]; m = (v * np.sqrt(wt)).reshape(len(d), -1); dv = (E[:, 0] + E[:, 1]) / r2; g = np.stack([0 * tx + 1, tx - .5, ty - .5]) * wt; s.items.append((d, e @ e.T, (v @ wt).T, m @ m.T, g @ dv.T)); u0 = ref(*back(px, py)); s.ref[p] = np.einsum('kqm,q->km', u0[:, :, :s.nm], wt); s.ref2[p] = np.einsum('kqm,q->km', u0[:, :, s.nm:], wt); s.cross.append(np.einsum('akq,kqm,q->am', v, u0[:, :, :s.nm], wt)); s.sq[p] = np.einsum('kqm,q->m', u0[:, :, :s.nm] ** 2, wt)
        L = [len(t[0]) for t in s.items]; I = np.concatenate([np.repeat(t[0], len(t[0])) for t in s.items]); Jj = np.concatenate([np.tile(t[0], len(t[0])) for t in s.items]); s.K = sp.csr_matrix((np.concatenate([t[1].ravel() for t in s.items]), (I, Jj)), (s.N,) * 2)
        s.B = sp.csr_matrix((np.concatenate([t[4].ravel() for t in s.items]), (np.concatenate([np.repeat(3 * p + np.arange(3), l) for p, l in enumerate(L)]), np.concatenate([np.tile(t[0], 3) for t in s.items]))), (3 * len(s.pc), s.N)) if form == 'P' else None
        lo = np.full((s.N, 2), 10 ** 9); hi = -lo
        for t, c in zip(s.items, s.pc): lo[t[0]] = np.minimum(lo[t[0]], c); hi[t[0]] = np.maximum(hi[t[0]], c)
        s.lo, s.hi = lo, hi

    def up(s, k):
        """functions and rows of boxes k times as wide in terms of the fine ones"""
        if k == 1: return sp.eye(s.N).tocsr(), s.B
        if s.form == 'Z':
            P = sp.eye(s.nl); i0, j0, ni, nj = s.i0, s.j0, s.ni, s.nj; tot = None; q = 1
            def one(n, a0):
                A0 = a0 // 2 - 1; m = (a0 + n) // 2 - A0 + 3; I, J, V = [], [], []
                for A in range(m):
                    for d, w in enumerate((.25, .75, .75, .25)):
                        a = 2 * (A + A0) - 2 + d + 0 - a0
                        if 0 <= a < n: I.append(a); J.append(A); V.append(w)
                return sp.csr_matrix((V, (I, J)), (n, m)), A0, m
            while q < k: Pi, i0, ni = one(ni, i0); Pj, j0, nj = one(nj, j0); t = sp.kron(Pi, Pj); tot = t if tot is None else tot @ t; q *= 2
            return sp.block_diag([P, sp.kron(sp.eye(len(V13)), tot)]).tocsr(), None
        lab, pc, nod, nn = pieces(s.cell, s.J, k); par = np.zeros(len(s.pc), int); par[s.lab] = lab; I, J, V = [], [], []; done = np.zeros(s.nn, bool); Ti, Tj, Tv = [], [], []
        for p, c in enumerate(s.pc):
            q = par[p]; off = c - pc[q] * k; f = lag((off[0] + np.arange(3) / 2) / k)[0]; g = lag((off[1] + np.arange(3) / 2) / k)[0]
            for a in range(3):
                for b in range(3):
                    n = s.nod[p, 3 * a + b]
                    if done[n]: continue
                    done[n] = True; w = np.outer(f[:, a], g[:, b]).ravel(); m = abs(w) > 1e-14; I += [n] * m.sum(); J += list(nod[q][m]); V += list(w[m])
            o = (off + .5) / k - .5; Ti += [3 * q, 3 * q + 1, 3 * q + 1, 3 * q + 2, 3 * q + 2]; Tj += [3 * p, 3 * p, 3 * p + 1, 3 * p, 3 * p + 2]; Tv += [1, o[0], 1 / k, o[1], 1 / k]
        Q = sp.csr_matrix((V, (I, J)), (s.nn, nn)); Q = sp.block_diag([sp.eye(s.nl), Q, Q]).tocsr(); return Q, sp.csr_matrix((Tv, (Ti, Tj)), (3 * len(pc), 3 * len(s.pc))) @ s.B @ Q

    def solve(s, k, dual=None):
        P, B = s.up(k); K = (P.T @ s.K @ P).tocsr(); n = K.shape[0]; d = K.diagonal(); nm = s.nm; f = np.arange(nm, n); f = f[d[f] > 1e-13 * np.median(d[f][d[f] > 0])] if s.form == 'P' else f[d[f] > 1e-300]; D = sp.diags(1 / np.sqrt(d[f])); A = D @ K[f][:, f] @ D; r = -(D @ K[f][:, :nm].toarray()); nf = len(f); G = None if dual is None else D @ (P.T @ dual)[f]
        if B is not None:
            Bf = B[:, f] @ D; rn = np.sqrt(np.asarray(Bf.multiply(Bf).sum(1)).ravel()); ok = np.flatnonzero(rn > 1e-13); t = sp.diags(1 / rn[ok]); Bf = t @ Bf[ok]; M0 = sp.bmat([[A, Bf.T], [Bf, None]]).tocsr(); M = sp.bmat([[A, Bf.T], [Bf, -1e-11 * sp.eye(len(ok))]]).tocsc(); r = np.vstack([r, -(t @ B[ok][:, :nm].toarray())]); G = None if G is None else np.vstack([G, np.zeros((len(ok), G.shape[1]))])
        else: M0 = A.tocsr(); M = (A + 1e-12 * sp.eye(nf)).tocsc()
        lu = spl.splu(M, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0. if B is None else .1)
        def go(r):
            z = lu.solve(r)
            for _ in range(5): z += lu.solve(r - (M0 @ z if B is not None else M @ z))
            return z
        z = go(r); x = np.zeros((n, nm)); x[np.arange(nm), np.arange(nm)] = 1; x[f] = D @ z[:nf]; X = P @ x; lc = np.diff(lu.L.indptr).astype(float)
        inf = dict(n=int(nf), rows=M.shape[0] - nf, res=float(abs(r - M0 @ z).max()), flop=float((lc ** 2).sum()), nnzL=float(lc.sum()), nnz=int(M0.nnz)); C = None if G is None else (G * go(G)).sum(0)
        return X, X.T @ (s.K @ X), inf, C

    def patch(s, X, lo, hi):
        """fine re-solve on the fine boxes lo..hi with the velocity X held outside; change of X"""
        d = np.flatnonzero((s.lo >= lo).all(1) & (s.hi <= hi).all(1)); d = d[d >= s.nl]; 
        if not len(d): return np.zeros_like(X), 0.
        A = s.Kr[d][:, d].toarray(); g = np.diag(A); k = g > 1e-13 * np.median(g[g > 0]) if s.form == 'P' else g > 1e-300; d = d[k]; A = A[k][:, k]; q = 1 / np.sqrt(np.diag(A)); A = A * q * q[:, None]; r = -q[:, None] * (s.Kr[d] @ X); n = len(d)
        if s.form == 'Z': A[np.arange(n), np.arange(n)] += 1e-12; z = sl.solve(A, r, assume_a='pos'); z += sl.solve(A, r - A @ z, assume_a='pos'); fl = n ** 3 / 3
        else:
            pp = np.flatnonzero((s.pc >= lo).all(1) & (s.pc <= hi).all(1)); ro = (3 * pp[:, None] + np.arange(3)).ravel(); B = s.Br[ro][:, d].toarray() * q; rn = np.sqrt((B * B).sum(1)); ok = rn > 1e-13; B = B[ok] / rn[ok, None]; m = len(B); M = np.block([[A, B.T], [B, -1e-10 * np.eye(m)]]); b = np.vstack([r, -(s.Br[ro[ok]] @ X) / rn[ok, None]]); lu = sl.lu_factor(M); z = sl.lu_solve(lu, b); M0 = M.copy(); M0[n:, n:] = 0
            for _ in range(3): z += sl.lu_solve(lu, b - M0 @ z)
            z = z[:n]; fl = (n + m) ** 3 / 3
        o = np.zeros_like(X); o[d] = q[:, None] * z; return o, fl


def run(form, kind, seed, h, eps=.01, nq=8, dual=True):
    r = np.random.default_rng([seed, 77, len(kind)]); C, S, mv, info = scenes.draw(kind, seed); th = 0. if seed % 2 else r.uniform(.05, math.pi / 2 - .05); sh = r.uniform(0, 1, 2) * h; c, s_ = math.cos(th), math.sin(th); G = np.array([[c, s_], [-s_, c]]); lat = lambda P: P @ G.T + sh
    t0 = time.time(); Rf = Ref(C, S, mv, eps=eps); Rc = Ref(C, S, mv, eps=3 * eps); nm = 3 * len(mv); Q = np.eye(nm)
    for k in range(len(mv)): Q[3 * k:3 * k + 2, 3 * k:3 * k + 2] = G.T                                  # motions along the lattice, in room axes
    both = lambda px, py: np.concatenate([np.einsum('ab,bqm->aqm', G, R_.at(px, py) @ Q) for R_ in (Rf, Rc)], 2)
    def back(X, Y): p = (np.stack([X, Y], 1) - sh) @ G; return p[:, 0], p[:, 1]
    class RR: pass
    small = min(info.get(k, 9.) for k in ('w', 'w2', 'e', 'z', 'v')); F = Form(form, lat(C), [lat(P) for P in S], mv, h, nq, small, both, back); F.Kr = F.K; F.Br = F.B; t1 = time.time()
    speed = np.array([v for b in mv for v in (1., 1., np.hypot(*(S[b] - S[b].mean(0)).T).max())])
    cc = F.pc // 2; cells, ci = np.unique(cc, axis=0, return_inverse=True); ci = ci.ravel(); nC = len(cells); area = np.bincount(ci, F.area); Mn = sp.lil_matrix((F.N, 2 * nC)); I, J, V = [], [], []
    for p, t in enumerate(F.items):
        for a in range(2): I.append(t[0]); J.append(np.full(len(t[0]), 2 * ci[p] + a)); V.append(t[2][a] / area[ci[p]])
    Mn = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (F.N, 2 * nC)); ref = np.zeros((nC, 2, nm)); np.add.at(ref, ci, F.ref); ref /= area[:, None, None]; mean = lambda X: (Mn.T @ X).reshape(nC, 2, -1)
    def rms(D, only=None):
        o = np.zeros((nC, nm)); en = np.zeros((nC, nm))
        for p, t in enumerate(F.items):
            if only is None or ci[p] == only: d = D[t[0]]; o[ci[p]] += ((t[3] @ d) * d).sum(0); en[ci[p]] += ((t[1] @ d) * d).sum(0)
        return np.sqrt(np.maximum(o, 0) / area[:, None]), np.sqrt(np.maximum(en, 0))
    du = Mn.toarray() if dual else None; X, E, inf, Cc = F.solve(2, du); Xf, Ef, inff, Cf = F.solve(1, du); X2, E2, inf2, _ = F.solve(4); R0 = Q.T @ Rf.R @ Q; R1 = Q.T @ Rc.R @ Q; t2 = time.time(); mag = lambda a: np.sqrt((a ** 2).sum(1))
    ok = area >= 5 / 256 * h * h; ref2 = np.zeros((nC, nm)); out = dict(form=form, kind=kind, seed=seed, h=h, info=info, th=th, speed=speed.tolist(), pts=F.npt, inf=inf, inff=inff, inf2=inf2, E=np.diag(E).tolist(), Ef=np.diag(Ef).tolist(), E2=np.diag(E2).tolist(), Er=np.diag(R0).tolist(), Er2=np.diag(R1).tolist(), nref=Rf.n, resref=Rf.res, cells=cells[ok].tolist(), area=(area[ok] / h / h).round(4).tolist())
    um = mean(X); sg = lambda a: [[float('%.3g' % v) for v in l] for l in a[ok]]; out['true'] = sg(mag(ref))
    rb = np.zeros((nC, 2, nm)); np.add.at(rb, ci, F.ref2); out['referr'] = sg(mag(rb / area[:, None, None] - ref))
    er2 = np.zeros((nC, nm))
    for p, t in enumerate(F.items): x_ = X[t[0]]; er2[ci[p]] += ((t[3] @ x_) * x_).sum(0) - 2 * (x_ * F.cross[p]).sum(0) + F.sq[p]
    out['errr'] = sg(np.sqrt(np.maximum(er2, 0) / area[:, None]));
    out['uh'] = sg(mag(um)); out['err'] = sg(mag(um - ref)); d = Xf - X; a, b = rms(d); out['glob'] = sg(mag(mean(d))); out['globr'] = sg(a); d = X - X2; a, b = rms(d); out['two'] = sg(mag(mean(d))); out['twor'] = sg(a)
    if form == 'P':                                                      # four times as wide as the run's cells, only for the rate of change
        try: X4 = F.solve(8)[0]; d = X2 - X4; a, b = rms(d); out['fourr'] = sg(np.where(np.isfinite(a), a, 1e9)); out['four'] = sg(np.where(np.isfinite(a), mag(mean(d)), 1e9))
        except Exception as ex: out['four_bad'] = repr(ex)[:80]
    if dual: out['Cc'] = sg(Cc.reshape(nC, 2)); out['Cf'] = sg(Cf.reshape(nC, 2))
    for nme, pad in (('p1', 1),):
        A = np.zeros((nC, nm)); B = A.copy(); D = A.copy(); fl = 0
        for q in np.flatnonzero(ok):
            d, f = F.patch(X, cells[q] * 2 - pad, cells[q] * 2 + 1 + pad); fl += f; A[q] = mag(mean(d))[q]; a, b = rms(d, q); B[q] = a[q]; D[q] = b[q]
        out[nme] = sg(A); out[nme + 'r'] = sg(B); out[nme + 'flop'] = fl
    w = 2 if form == 'P' else 3; lo, hi = cells.min(0), cells.max(0); box = [(i, j) for i in range(lo[0] - w + 1, hi[0] + 1) for j in range(lo[1] - w + 1, hi[1] + 1)]; Y = X.copy(); fl = 0
    for n_, order in enumerate((box, box[::-1]), 1):                    # sweeps over boxes of w x w whole cells, each solved with the newest field round it
        for i, j in order: d, f = F.patch(Y, np.array([i, j]) * 2, np.array([i + w, j + w]) * 2 - 1); Y += d; fl += f if n_ == 1 else 0
        d = Y - X; a, b = rms(d); out[f's{n_}'] = sg(mag(mean(d))); out[f's{n_}r'] = sg(a)
    out['sflop'] = fl
    out['t'] = [round(t1 - t0, 1), round(t2 - t1, 1), round(time.time() - t2, 1)]; return out


if __name__ == '__main__':
    fo = open('out.jsonl', 'a')
    for c in sys.argv[1].split(','):
        form, kind, seeds, h = c.split(':'); a, b = map(int, seeds.split('-'))
        for sd in range(a, b + 1):
            try: o = run(form, kind, sd, float(h), dual=form == 'Z' or float(h) > .3)
            except Exception: o = dict(form=form, kind=kind, seed=sd, h=float(h), bad=traceback.format_exc()[-600:]); print(o['bad'])
            fo.write(json.dumps(o) + '\n'); fo.flush()
            if 'err' in o: e = np.array(o['err']); print(c, sd, o['info'], 'force', (np.array(o['E']) / o['Er'] - 1).round(4).tolist(), 'err', e.max(0).round(3).tolist(), 'fine', (np.array(o['Ef']) / o['Er'] - 1).round(4).tolist(), o['pts'], o['t'], flush=True)
