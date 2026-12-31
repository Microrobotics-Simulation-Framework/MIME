"""The cube tilted about y, one edge nearest the floor; half by one mirror. Coat in the body's frame, lattice in the room's: nothing lines up."""
import sys, time, json, numpy as np, scipy.sparse as sp
import fadex as fx
from fadex import *; from run import lines
class Tilt(Scene):
    def __init__(s, g, th, n, layers, hr, L=.5, half=0, film='all', const=False, nq=3, theta=1., shake=.12, seed=0, verbose=True):
        t0 = time.time(); s.th = th; s.R = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]]); s.h = g + np.cos(th) + abs(np.sin(th)); s.g = s.h - 1; s.zm = s.h; s.a = 0; s.nq = nq; s.nqf = nq; s.theta = theta; s.planted = None; s.film = film; s.L = L; s.way = 'z'
        X, D = np.linspace(0, 1, n + 1), np.linspace(0, L, layers + 1)
        for _ in range(half): X, D = [np.sort(np.concatenate([q, (q[1:] + q[:-1]) / 2])) for q in (X, D)]
        Y = np.concatenate([X, 1 + D[1:]]); F = np.concatenate([-Y[::-1], Y[1:]]); s.c = np.array([0, 0, s.zm]); g_ = s.g
        inside = lambda p: (np.abs(p[:, 0]) < 1) & (p[:, 1] < 1) & (np.abs(p[:, 2] - s.zm) < 1)
        s.m = boxmesh(F, Y, s.zm + F, lambda p: ~inside(p), ((-1, 1), (0, 1), (g_, g_ + 2)), shake, seed)
        s.f = s.fade(L); rx = lines((2.0, 3.), hr); s.ax = [Axis(np.concatenate([-rx[:0:-1], rx])), Axis(rx), Axis(lines((s.h + 1.9, 5.), hr))]
        s.box = None; s.pieces(); s.sums(); s.tell(const)
        if verbose: print(f'  cells {s.m.nt} pieces {len(s.V)} unknowns {s.T.shape[1]} (coat {s.nco}, room {s.nro}) entries {s.K.nnz} volume error {s.vol - (6 * 3 * 5 - 4):.1e} time {time.time() - t0:.0f}', flush=True)
    def rm(s, x): return (x - s.c) @ s.R.T + s.c
    def bk(s, x): return (x - s.c) @ s.R + s.c
    def weight(s, t, sub, x):                                       # height above the floor is the room's
        d = s.f[s.m.ld[t]]; v, g, H = s.m.table(t, sub, x); f = np.einsum('pqf,pf->pq', v, d); fg = np.einsum('pqfk,pf->pqk', g, d); fH = np.einsum('pqfk,pf->pqk', H, d)
        D, n, DH = s.dist(x); z = s.rm(x)[..., 2]; S = D + z; ez = s.R[2]; Sg = n + ez; i, j = S6
        q = D / S; qg = n / S[..., None] - (D / S ** 2)[..., None] * Sg
        qH = DH / S[..., None] - (n[..., i] * Sg[..., j] + n[..., j] * Sg[..., i]) / S[..., None] ** 2 - (D / S ** 2)[..., None] * DH + 2 * (D / S ** 3)[..., None] * Sg[..., i] * Sg[..., j]
        h, h1, h2 = 1 - q * q * (3 - 2 * q), -6 * q * (1 - q), -(6 - 12 * q); hg = h1[..., None] * qg; hH = h1[..., None] * qH + h2[..., None] * qg[..., i] * qg[..., j]
        return f * h, f[..., None] * hg + h[..., None] * fg, f[..., None] * hH + h[..., None] * fH + fg[..., i] * hg[..., j] + fg[..., j] * hg[..., i], (v, g, H)
    def room(s, ce, x):
        v, g, H = Scene.room(s, ce, s.rm(x)); ix = np.array([[0, 3, 4], [3, 1, 5], [4, 5, 2]]); H = np.einsum('ka,...kl,lb->...ab', s.R, H[..., ix], s.R, optimize=True); return v, g @ s.R, H[..., S6[0], S6[1]]
    def lattice(s, m):
        V = s.rm(m.SV.reshape(-1, 4, 3)); tag = np.arange(len(V))
        for k in range(3):
            for c in s.ax[k].l: V, tag = cut(V, tag, k, c)
        i = V[:, :, 2].mean(1) > 0; return V[i], tag[i]
    def pieces(s):
        def bad(V):
            B = s.bk(V); S = np.stack([s.dist(B[:, j])[0] + V[:, j, 2] for j in range(4)], 1).min(1); d = np.sqrt(np.stack([((V[:, i] - V[:, j]) ** 2).sum(1) for i, j in EDG], 1).max(1)); return d > s.theta * np.maximum(S, 1e-3)
        V, tag = s.lattice(s.m); V, tag = halve(V, tag, bad); s.ce = s.cell(V); s.pv = np.abs(np.linalg.det(V[:, 1:] - V[:, :1])) / 6; s.V, s.tag = s.bk(V), tag
    def cell(s, V): c = V.mean(1); return np.stack([np.clip(np.searchsorted(s.ax[k].l, c[:, k]) - 1, 0, s.ax[k].nc - 1) for k in range(3)], 1)
    def sums(s):
        m = s.m; nt = m.nt; t, sub = s.tag // 12, s.tag % 12; nr = [q.nc for q in s.ax]; cid = (s.ce[:, 0] * nr[1] + s.ce[:, 1]) * nr[2] + s.ce[:, 2]; key = t * np.prod(nr) + cid; o = np.argsort(key, kind='stable')
        s.V, s.tag, s.ce, s.pv = s.V[o], s.tag[o], s.ce[o], s.pv[o]; t, sub, cid, key = t[o], sub[o], cid[o], key[o]; KC = np.zeros((nt, 112, 112)); KR = {}; u, st = np.unique(key, return_index=True); st = chop(np.append(st, len(key)), 40000 // s.nq ** 3); u = st[:-1]; vol = 0.
        nC, nR = 4 * m.nd, 3 * int(np.prod([q.n for q in s.ax])); s.nC, s.nR = nC, nR; ldc = (4 * m.ld[:, :, None] + np.arange(4)).reshape(nt, -1); X = sp.csr_matrix((nC, nR)); buf = []; nq = s.nq; lam, wq = conical(nq); cap = 40000 // nq ** 3; p = 0; i, j = S6; Rt = s.R.T
        def flush(X, buf):
            if not buf: return X
            I = np.concatenate([np.repeat(b[0], 192) for b in buf]); J = np.concatenate([np.tile(b[1], 112) for b in buf]); return X + sp.csr_matrix((np.concatenate([b[2].ravel() for b in buf]), (I, J)), shape=(nC, nR))
        def prod(w, wg, wH, v, g, H): return (w[..., None, None] * g + v[..., None] * wg[:, :, None], w[..., None, None] * H + v[..., None] * wH[:, :, None] + g[..., i] * wg[:, :, None][..., j] + g[..., j] * wg[:, :, None][..., i])
        while p < len(u):
            q = min(max(np.searchsorted(st, st[p] + cap) - 1, p + 1), len(u)); a, b = st[p], st[q]; x = np.einsum('qa,pak->pqk', lam, s.V[a:b]); W = s.pv[a:b, None] * wq; vol += W.sum()
            w, wg, wH, (v, g, H) = s.weight(t[a:b], sub[a:b], x); N, Ng, NH = s.room(s.ce[a:b], x); c1, r1 = prod(w, wg, wH, v, g, H), prod(1 - w, -wg, -wH, N, Ng, NH); Of, _ = s.frows(wg, wH, g, H)
            for k in range(p, q):
                c, d = st[k] - a, st[k + 1] - a; ww = np.sqrt(np.repeat(W[c:d].ravel(), 3))[:, None]; r = lambda G, HH, nf: s.rows(G[c:d].reshape(-1, nf, 3), HH[c:d].reshape(-1, nf, 6))[0]
                BC = np.concatenate([r(*c1, 28), Of[c:d].reshape(-1, 3, 28, 1)], 3).reshape(-1, 112) * ww; BR = (r(*r1, 64) @ Rt).reshape(-1, 192) * ww
                KC[t[c + a]] += BC.T @ BC; y = cid[c + a]; KR[y] = KR.get(y, 0) + BR.T @ BR; buf.append((ldc[t[c + a]], s.rid(s.ce[c + a:c + a + 1])[0], BC.T @ BR))
            if len(buf) > 2000: X = flush(X, buf); buf = []
            p = q
        X = flush(X, buf); out = vol
        # the room outside the coat's (tilted) box: whole cells by bricks, cut ones by tetrahedra
        I = np.stack(np.meshgrid(*[np.arange(q) for q in nr], indexing='ij'), -1).reshape(-1, 3); l = [q.l for q in s.ax]; co = np.array([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)]); P = s.bk(np.stack([l[k][I[:, None, k] + co[:, k]] for k in range(3)], -1)) - s.c; M = 1 + s.L
        pl = [(0, M, 1), (0, -M, -1), (1, M, 1), (2, M, 1), (2, -M, -1)]; whole = np.stack([(sg * (P[:, :, k] - c) > -1e-12).all(1) for k, c, sg in pl], 1).any(1); s.whole = I[whole]
        ku = np.array([[4 * c[0] + 2 * c[1] + c[2] for c in t] for t in KUHN]); V = P[~whole][:, ku].reshape(-1, 4, 3); tag = np.repeat(np.where(~whole)[0], 6); OV, OT = [], []
        for k, c, sg in pl: V, tag = cut(V, tag, k, c); o = sg * (V[:, :, k].mean(1) - c) > 0; OV.append(V[o]); OT.append(tag[o]); V, tag = V[~o], tag[~o]
        V, tag = np.concatenate(OV) + s.c, np.concatenate(OT); ce = I[tag]; pv = np.abs(np.linalg.det(V[:, 1:] - V[:, :1])) / 6; tot = pv.sum(); lam, wq = conical(5)
        cid = (ce[:, 0] * nr[1] + ce[:, 1]) * nr[2] + ce[:, 2]; o = np.argsort(cid, kind='stable'); V, ce, pv, cid = V[o], ce[o], pv[o], cid[o]; u, st = np.unique(cid, return_index=True); st = np.append(st, len(cid))
        for k in range(len(u)):
            for a in range(st[k], st[k + 1], 300):
                b = min(a + 300, st[k + 1]); x = np.einsum('qa,pak->pqk', lam, V[a:b]); N, Ng, NH = s.room(ce[a:b], x); B = (s.rows(Ng.reshape(-1, 64, 3), NH.reshape(-1, 64, 6))[0] @ Rt).reshape(-1, 192) * np.sqrt(np.repeat((pv[a:b, None] * wq).ravel(), 3))[:, None]; KR[u[k]] = KR.get(u[k], 0) + B.T @ B
        gx, gw = np.polynomial.legendre.leggauss(4); gx = (gx + 1) / 2; gw = gw / 2; q = np.stack(np.meshgrid(gx, gx, gx, indexing='ij'), -1).reshape(-1, 3); qw = np.einsum('i,j,k', gw, gw, gw).ravel();
        for a, b, c in s.whole:
                    ce = np.array([[a, b, c]]); lo = np.array([s.ax[k].l[ce[0, k]] for k in range(3)]); h = np.array([s.ax[k].h[ce[0, k]] for k in range(3)]); y = (a * nr[1] + b) * nr[2] + c; N, Ng, NH = Scene.room(s, ce, (lo + q * h)[None]); B = s.rows(Ng[0], NH[0])[0].reshape(-1, 192) * np.sqrt(np.repeat(qw * h.prod(), 3))[:, None]; KR[y] = KR.get(y, 0) + B.T @ B; tot += h.prod()
        s.vol = tot + out
        def asm(ids, K, n):
            r = sp.csr_matrix((n, n))
            for z in range(0, len(ids), 1500): i = ids[z:z + 1500]; k = i.shape[1]; r = r + sp.csr_matrix((np.asarray(K[z:z + 1500]).ravel(), (np.repeat(i, k, 1).ravel(), np.tile(i, (1, k)).ravel())), shape=(n, n))
            return r
        y = np.array(sorted(KR)); cy = np.stack([y // (nr[1] * nr[2]), y // nr[2] % nr[1], y % nr[2]], 1); s.K = sp.bmat([[asm(ldc, KC, nC), X], [X.T, asm(s.rid(cy), [KR[q] for q in y], nR)]], 'csr')
    def tell(s, const):
        m = s.m; hold, skin = np.zeros((m.nd, 3), bool), np.zeros((m.nd, 3), bool); s.ph, s.phh = np.zeros(m.nd, bool), np.zeros(m.nd, bool); tol = 1e-9; al = lambda p: (np.abs(p[:, 0]) < 1 + tol) & (p[:, 1] < 1 + tol) & (np.abs(p[:, 2] - s.zm) < 1 + tol)
        for k, c, sk in ((1, 0., 0), (0, -1., 1), (0, 1., 1), (1, 1., 1), (2, s.g, 1), (2, s.g + 2, 1)):
            on = np.abs(m.X[:, k] - c) < tol; on = on & al(m.X) if sk else on; iv, ie = np.where(on)[0], np.where(on[m.E].all(1))[0]; ink = [j for j in range(3) if j != k]; ac = np.where(np.abs(m.n1[ie, k]) > .5, 0, 1); I, A = 4 * m.nv + 2 * ie + 1 - ac, 4 * m.nv + 2 * ie + ac
            tgt = s.ph if sk else s.phh; tgt[4 * iv] = True; tgt[I] = True
            for j in ink: tgt[4 * iv + 1 + j] = True
            for p in range(3):
                if sk or p != k:
                    for H in ((hold, skin) if sk else (hold,)):
                        H[4 * iv, p] = True; H[I, p] = True
                        for j in ink: H[4 * iv + 1 + j, p] = True
                        if sk and p != k: H[4 * iv + 1 + k, p] = True; H[A, p] = True
                else: hold[4 * iv + 1 + k, p] = True; hold[A, p] = True
        fr3 = ~hold; G = []
        for U in (np.array([0, 0, 1.]), np.array([1., 0, 0])):
            Ub = U @ s.R; E = lambda x: np.cross(Ub, x - s.c) / 2; J = np.stack([np.cross(Ub, np.eye(3)[k]) / 2 for k in range(3)]); g = np.zeros((m.nd, 4)); g[:4 * m.nv:4, :3] = E(m.X)
            for k in range(3): g[k + 1:4 * m.nv:4, :3] = J[k]
            g[4 * m.nv::2, :3] = m.n1 @ J; g[4 * m.nv + 1::2, :3] = m.n2 @ J; g[:, :3] *= skin; G.append(np.concatenate([g.ravel(), np.zeros(s.nR)]))
        c1 = np.zeros((m.nd, 4)); c1[:4 * m.nv:4, 1] = 1; c1[:, :3] *= skin; pf = ((s.ph | (s.film == 'all')) & ~s.phh) if s.film else s.ph & False; free = np.hstack([fr3, pf[:, None]]); fr = np.where(free.ravel())[0]
        TC = sp.csr_matrix((np.ones(len(fr)), (fr, np.arange(len(fr)))), shape=(s.nC, len(fr)))
        if const: TC = sp.hstack([TC, sp.csr_matrix(c1.reshape(-1, 1))], 'csr')
        P = []
        for c in range(3):
            far = ['zero' if k == c else 'clamp' for k in range(3)]; P.append(sp.kron(sp.kron(s.ax[0].red(far[0], far[0]), s.ax[1].red('even' if c == 1 else 'zero', far[1])), s.ax[2].red(far[2], far[2]), 'csr'))
        n = P[0].shape[0]; Q = sp.vstack([sp.csr_matrix((np.ones(n), (np.arange(n), np.arange(n) * 3 + c)), shape=(n, 3 * n)) for c in range(3)], 'csr'); T = sp.block_diag([TC, Q.T @ sp.block_diag(P, 'csr')], 'csr')
        d = np.asarray((T.multiply(s.K @ T)).sum(0)).ravel(); nc = TC.shape[1]; ok = np.where(np.arange(len(d)) < nc, d > 1e-22 * d.max(), d > 1e-11 * d[nc:].max()); s.nco, s.nro = int(ok[:nc].sum()), int(ok[nc:].sum()); s.Tdead = T[:, np.where(~ok)[0]]; s.T = T[:, np.where(ok)[0]]; s.G = np.stack(G, 1)
        KT = s.K @ s.T; s.A = (s.T.T @ KT).tocsr(); s.B = -(KT.T @ s.G)
if __name__ == '__main__':
    for a in sys.argv[1:]:
        k = json.loads(a); t = time.time(); ex = k.pop('extra', True); s = Tilt(**k); Y = []
        for q in (0, 1): x, i = solve(s.A, s.B[:, q], extra=ex and q == 0); Y.append(s.G[:, q] + s.T @ x)
        Y = np.stack(Y, 1); F = 2 * Y.T @ (s.K @ Y); print(f'TILT {json.dumps(k)} towards {F[0, 0]:.5f} along {F[1, 1]:.5f} cross {F[0, 1]:.5f} ' + ' '.join(f'{q} {v:.1e}' for q, v in i.items()) + f' time {time.time() - t:.0f}', flush=True)
