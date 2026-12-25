"""Steady plane Stokes with bodies on a lattice that is not fitted. Several discrete forms side by side; own code."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, scipy.linalg as sl
import ga
from ga import mul, inv, dx, dy, lin, const
D3 = np.array([2., 2., 1.])
NG = 6
g1, w1 = np.polynomial.legendre.leggauss(NG); GA, GB = [q.ravel() for q in np.meshgrid(g1, g1, indexing='ij')]; GW = np.outer(w1, w1).ravel()


def solver(K):
    """direct solve of a symmetric system (MKL Pardiso if there, else SuperLU), its factors then lead a GMRES to the true residual"""
    d = np.sqrt(np.maximum(np.abs(K).max(0).toarray().ravel(), 1e-300)); S = sp.diags(1 / d); A = (S @ K @ S).tocsr(); A.sort_indices()
    try:
        from pypardiso import PyPardisoSolver
        P = PyPardisoSolver(mtype=11); P.set_iparm(10, 13); P.factorize(A); f = lambda b: P.solve(A, b)
    except ImportError:
        lu = spl.splu(A.tocsc(), diag_pivot_thresh=.5); f = lu.solve
    def one(b):
        n0 = np.linalg.norm(b); x = f(b).ravel()
        if n0 == 0: return x * 0
        for _ in range(4):
            r = b - A @ x; n1 = np.linalg.norm(r)
            if n1 < 1e-14 * n0: break
            m = 40; Q = [r / n1]; Z = []; H = np.zeros((m + 1, m)); best = None
            for j in range(m):
                z = f(Q[j]).ravel(); Z.append(z); w = A @ z
                for _2 in range(2):
                    for i in range(j + 1): c = Q[i] @ w; H[i, j] += c; w = w - c * Q[i]
                H[j + 1, j] = np.linalg.norm(w); e = np.zeros(j + 2); e[0] = n1; y, *_3 = np.linalg.lstsq(H[:j + 2, :j + 1], e, rcond=None); rn = np.linalg.norm(H[:j + 2, :j + 1] @ y - e)
                if rn < 1e-14 * n0 or H[j + 1, j] < 1e-15: break
                Q.append(w / H[j + 1, j])
            x = x + np.array(Z).T @ y
        return x
    def go(b):
        b = b / d[:, None]; x = np.stack([one(np.ascontiguousarray(b[:, k])) for k in range(b.shape[1])], 1)
        return x / d[:, None], np.linalg.norm(b - A @ x, axis=0) / np.maximum(np.linalg.norm(b, axis=0), 1e-300)
    return go


class Fields:
    """global functions at points: value (2), strain (exx, eyy, gxy); and weight, G"""
    def __init__(s, sc, x, y, h):
        n = len(x); ph = sc.phis(x, y); S = sum(ph); iS = inv(S); sh = [mul(q, iS) for q in ph]; N = len(ph); s.n = n; nm = sc.nm
        w = inv(const(1., n) + h * S) * h; s.w = w[:3]; s.w2 = w                     # weight of the lattice part: h / (1 + h sum Phi)
        ot = []
        for b in range(N): ot.append(mul(sum(ph[c] for c in range(N) if c != b), iS) if N > 1 else const(0., n))
        iG = .5 * mul(S, sum(mul(sh[b], ot[b]) for b in range(N))) if N > 1 else const(1e-9, n)
        G = inv(iG); s.G = G[0]; s.gG = np.hypot(G[1], G[2])
        Hb = [mul(mul(q, q), const(3., n) - 2 * q) for q in sh]; iH = inv(sum(Hb)); B = [mul(q, iH) for q in Hb]
        s.old, s.film, s.chi = [], [], []
        for b in range(nm):
            c = sc.mov[b][0][0].c; X, Y = lin(x - c[0], 1., 0.), lin(y - c[1], 0., 1.); one = const(1., n); d = inv(ph[b]); nx, ny = dx(d), dy(d)
            sg = -2 * mul(mul(mul(sh[b], sh[b]), mul(ot[b], ot[b])), G)
            for v, psi, t in (((one, 0 * one), Y, ny), ((0 * one, one), -X, -nx), ((-Y, X), -.5 * (mul(X, X) + mul(Y, Y)), -mul(Y, ny) - mul(X, nx))):
                u1, u2 = mul(sh[b], v[0]), mul(sh[b], v[1]); s.old.append((u1[0], u2[0], u1[1], u2[2], u1[2] + u2[1]))
                s.film.append(s.curl(mul(B[b], psi) + mul(sg, t)))

        s.chi = [s.curl(B[b]) for b in range(nm + sc.ni)]                     # one flux number a solid that stands free of the outer box
        s.old, s.film, s.chi = (np.array(q).reshape(-1, 5, n) for q in (s.old, s.film, s.chi))
    @staticmethod
    def curl(p): return p[2], -p[1], p[4], -p[4], 2 * p[5] - 2 * p[3]


def q2(t): return np.stack([2 * (t - .5) * (t - 1), 4 * t * (1 - t), 2 * t * (t - .5)], -1), np.stack([4 * t - 3, 4 - 8 * t, 4 * t - 1], -1)


def spl_1d(X, k, i, x):
    """B-splines of degree k on knots X (no repeats, long enough): values, first, second slopes of the k + 1 that live on span i"""
    from scipy.interpolate import BSpline
    out = np.zeros((3, len(x), k + 1))
    for a in range(k + 1):
        j = i - k + a
        for J in np.unique(j):
            m = j == J; b = BSpline.basis_element(X[J:J + k + 2], extrapolate=False)
            for d in range(3): out[d, m, a] = np.nan_to_num(b(x[m], nu=d) if d <= k else 0.)
    return out


class Rig:
    def __init__(s, sc, X, Y, h, tau=.6, vfl=.01):
        s.sc, s.X, s.Y, s.h = sc, X, Y, h; s.p = p = ga.cover(sc, X, Y, tau, vfl); s.np = p.n
        x, y, xt, yt, ye = p.pts(GA, GB); s.x, s.y, s.xt, s.yt, s.ye = x, y, xt, yt, ye; s.W = xt * ye * GW; s.sh = x.shape
        s.F = Fields(sc, x.ravel(), y.ravel(), h); s.nx, s.ny = len(X) - 1, len(Y) - 1; s.cell = p.ci * s.ny + p.cj
        s.vf, s.hf = ga.faces(p); s.same = [q for q in s.vf if s.cell[q[0]] == s.cell[q[1]]]
        s.bit = ga.label(p.n, [q[:2] for q in s.same + s.hf]); s.nb = s.bit.max() + 1
        bp = {}
        for k in range(p.n): bp.setdefault(p.par[k], k)
        s.sea = ga.label(p.n, [q[:2] for q in s.vf + s.hf] + [(bp[a], bp[b]) for a, b in p.join])
        s._rows = {}
    # lattice functions at the points, per patch: value (np, nq, nf, 2), strain (np, nq, nf, 3), numbers
    def lattice(s, kind, i=None):
        i = np.arange(s.np) if i is None else i; x, y = s.x[i], s.y[i]; ci, cj = s.p.ci[i], s.p.cj[i]
        nq = x.shape[1]; w = s.F.w2.reshape(10, *s.sh)[:, i]
        if kind == 'Q2':
            hx, hy = (s.X[ci + 1] - s.X[ci])[:, None], (s.Y[cj + 1] - s.Y[cj])[:, None]
            a, da = q2((x - s.X[ci][:, None]) / hx); b, db = q2((y - s.Y[cj][:, None]) / hy); da /= hx[..., None]; db /= hy[..., None]
            N = np.einsum('pqi,pqj->pqij', a, b).reshape(*x.shape, 9); Nx = np.einsum('pqi,pqj->pqij', da, b).reshape(*x.shape, 9); Ny = np.einsum('pqi,pqj->pqij', a, db).reshape(*x.shape, 9)
            V = w[0][..., None] * N; Vx = w[1][..., None] * N + w[0][..., None] * Nx; Vy = w[2][..., None] * N + w[0][..., None] * Ny
            Z = 0 * V; val = np.stack([np.concatenate([V, Z], -1), np.concatenate([Z, V], -1)], -1)
            e = np.stack([np.concatenate([Vx, Z], -1), np.concatenate([Z, Vy], -1), np.concatenate([Vy, Vx], -1)], -1)
            my = 2 * s.ny + 1; nd = ((2 * ci[:, None, None] + np.arange(3)[None, :, None]) * my + 2 * cj[:, None, None] + np.arange(3)[None, None]).reshape(len(i), 9); T = (2 * s.nx + 1) * my
            return val, e, np.concatenate([nd, nd + T], 1), 2 * T
        k = kind; KX, KY = [np.concatenate([Z[0] - (Z[1] - Z[0]) * np.arange(k, 0, -1), Z, Z[-1] + (Z[-1] - Z[-2]) * np.arange(1, k + 1)]) for Z in (s.X, s.Y)]
        A = spl_1d(KX, k, np.repeat(ci + k, nq), x.ravel()); B = spl_1d(KY, k, np.repeat(cj + k, nq), y.ravel()); W2 = mul(s.F.w2, s.F.w2).reshape(10, *s.sh)[:, i].reshape(10, -1); m = (k + 1)**2
        f = lambda d, e: np.einsum('qi,qj->qij', A[d], B[e]).reshape(-1, m)
        P, Px, Py, Pxx, Pxy, Pyy = f(0, 0), f(1, 0), f(0, 1), f(2, 0), f(1, 1), f(0, 2); w0, wx, wy, wxx, wxy, wyy = (q[:, None] for q in (W2[0], W2[1], W2[2], 2 * W2[3], W2[4], 2 * W2[5]))
        fx, fy = wx * P + w0 * Px, wy * P + w0 * Py; fxx = wxx * P + 2 * wx * Px + w0 * Pxx; fyy = wyy * P + 2 * wy * Py + w0 * Pyy; fxy = wxy * P + wx * Py + wy * Px + w0 * Pxy
        val = np.stack([fy, -fx], -1).reshape(*x.shape, m, 2); e = np.stack([fxy, -fxy, fyy - fxx], -1).reshape(*x.shape, m, 3); my = s.ny + k
        return val, e, ((ci[:, None, None] + np.arange(k + 1)[None, :, None]) * my + cj[:, None, None] + np.arange(k + 1)[None, None]).reshape(len(i), m), (s.nx + k) * my

    def rows(s, kind, deg=3, sig=1e3, eps=0.):
        """row functions at the points: (np, nq, 3), orthonormal on each connected bit of a cell"""
        if (kind, deg, sig, eps) in s._rows: return s._rows[kind, deg, sig, eps]
        Q = np.zeros((*s.sh, 3)); one = np.ones(s.sh); G = s.F.G.reshape(s.sh); order = np.argsort(s.bit, kind='stable'); st = np.searchsorted(s.bit[order], np.arange(s.nb + 1)); drop = 0
        if kind == 'step': XT = s.step(deg, sig, order, st, eps)
        for b in range(s.nb):
            i = order[st[b]:st[b + 1]]; W = s.W[i]; m = W.sum(); X = s.x[i] - (W * s.x[i]).sum() / m; Y = s.y[i] - (W * s.y[i]).sum() / m
            if kind == 'step': X, Y = XT[0][i], XT[1][i]; X = X - (W * X).sum() / m; Y = Y - (W * Y).sum() / m
            f = np.stack([one[i], X, Y], -1)
            if kind == 'weight': f = f / G[i][..., None]**2 * G[i].min()**2
            f = f / np.sqrt((W[..., None] * f**2).sum((0, 1))); q, r = np.linalg.qr((np.sqrt(W)[..., None] * f).reshape(-1, 3))
            k = np.abs(np.diag(r)) > 1e-9 * abs(r[0, 0]); drop += 3 - k.sum(); Q[i] = (q * k).reshape(-1, NG * NG, 3) / np.sqrt(W)[..., None]
        s.drop = drop; s._rows[kind, deg, sig, eps] = Q; return Q

    def step(s, deg, sig, order, st, eps=0.):
        """x + c, y + c' on each bit: int G^2 grad(x + c).grad v = K int grad x.grad v, natural sides; broken Legendre functions with a strong tie"""
        m = deg + 1; L = np.polynomial.legendre; C = np.eye(m); pv = lambda t: np.stack([L.legval(t, C[k]) for k in range(m)], -1); pd = lambda t: np.stack([L.legval(t, L.legder(C[k])) if k else 0 * t for k in range(m)], -1)
        A, B = pv(GA), pv(GB); Ad, Bd = pd(GA), pd(GB); f = np.einsum('qi,qj->qij', A, B).reshape(-1, m * m); ft = np.einsum('qi,qj->qij', Ad, B).reshape(-1, m * m); fe = np.einsum('qi,qj->qij', A, Bd).reshape(-1, m * m)
        G2 = s.F.G.reshape(s.sh)**2; fy = fe[None] / s.ye[..., None]; fx = (ft[None] - s.yt[..., None] * fy) / s.xt[..., None]
        loc = np.zeros(s.np, int); out = [s.x.copy(), s.y.copy()]; gg, gw = np.polynomial.legendre.leggauss(4); p = s.p
        LT = 2 * np.hypot(s.xt, s.yt).mean(1); LE = 2 * np.abs(s.ye).mean(1); LX = 2 * np.abs(s.xt).mean(1)
        fb = [[] for _ in range(s.nb)]
        for q in s.same: fb[s.bit[q[0]]].append((0,) + q)
        for q in s.hf: fb[s.bit[q[0]]].append((1,) + q)
        yl = [p.pts(np.full(2, z), np.array([-1., 1.]))[1] for z in (1., -1.)]
        for b in range(s.nb):
            i = order[st[b]:st[b + 1]]; W, g2 = s.W[i], G2[i]; K = (W * g2).sum() / W.sum(); n = len(i) * m * m; loc[i] = np.arange(len(i))
            Fx, Fy = fx[i], fy[i]; wg = (W * g2)[..., None]; Ke = np.einsum('pqa,pqb->pab', wg * Fx, Fx) + np.einsum('pqa,pqb->pab', wg * Fy, Fy); r = (W * (K - g2))[..., None]
            R = np.stack([(r * Fx).sum(1), (r * Fy).sum(1)], -1).reshape(n, 2)
            idx = (np.arange(len(i))[:, None] * m * m + np.arange(m * m)); I = [np.repeat(idx, m * m, 1).ravel()]; J = [np.tile(idx, (1, m * m)).ravel()]; Vv = [Ke.ravel()]
            for ty, u, v, lo, hi in fb[b]:
                z = (lo + hi) / 2 + (hi - lo) / 2 * gg; c = .5 * (G2[u].mean() + G2[v].mean()) * sig
                if ty == 0:
                    au = 2 * (z - yl[0][u, 0]) / (yl[0][u, 1] - yl[0][u, 0]) - 1; av = 2 * (z - yl[1][v, 0]) / (yl[1][v, 1] - yl[1][v, 0]) - 1
                    fu = np.einsum('i,qj->qij', pv(np.array(1.)), pv(au)).reshape(4, -1); fv = np.einsum('i,qj->qij', pv(np.array(-1.)), pv(av)).reshape(4, -1); c *= (hi - lo) / 2 / min(LX[u], LX[v])
                else:
                    au = 2 * (z - p.t0[u]) / (p.t1[u] - p.t0[u]) - 1; av = 2 * (z - p.t0[v]) / (p.t1[v] - p.t0[v]) - 1
                    fu = np.einsum('qi,j->qij', pv(au), pv(np.array(1.))).reshape(4, -1); fv = np.einsum('qi,j->qij', pv(av), pv(np.array(-1.))).reshape(4, -1); c *= .5 * (LT[u] * (hi - lo) / (p.t1[u] - p.t0[u])) / min(LE[u], LE[v])
                j = np.concatenate([fu, -fv], 1); jj = np.concatenate([idx[loc[u]], idx[loc[v]]]); I.append(np.repeat(jj, len(jj))); J.append(np.tile(jj, len(jj))); Vv.append((c * (j.T * gw) @ j).ravel())
            I, J, Vv = np.concatenate(I), np.concatenate(J), np.concatenate(Vv)
            A_ = sp.coo_matrix((Vv, (I, J)), shape=(n, n)).tocsc(); d = 1 / np.sqrt(A_.diagonal() + 1e-300); A_ = sp.diags(d) @ A_ @ sp.diags(d) + eps * sp.identity(n)
            if eps == 0: A_ = A_.tolil(); k0 = int(np.argmax((W * g2).sum(1))) * m * m; A_[k0, k0] += 1.; A_ = A_.tocsc()   # the free constant, tied at one place; exact, as the data have no sum
            if n <= 400: sol = np.linalg.solve(A_.toarray(), d[:, None] * R)
            else: sol = spl.splu(A_.tocsc()).solve(d[:, None] * R)
            sol = (d[:, None] * sol).reshape(len(i), m * m, 2)
            for k in range(2): out[k][i] += np.einsum('qa,pa->pq', f, sol[..., k])
        return out

    def resist(s, lat='Q2', lift='free', rows='step', kap=1., deg=3, full=False, info=False, sig=1e3, eps=0., kw=0., kwp=1., rdt=0., ut=None):
        F = s.F; sh = s.sh; nm = 3 * s.sc.nm; W = s.W
        glob = {'old': F.old, 'film': F.film, 'free': F.old}[lift]; glob = np.concatenate([glob] + ([F.film - F.old] if lift == 'free' else []) + ([] if lift == 'old' else [F.chi])); g = glob.reshape(len(glob), 5, *sh)
        if rdt: g = np.concatenate([g[:nm], np.stack([-ut[..., 0], -ut[..., 1]] + [0 * W] * 3)[None], g[nm:]]); nm += 1      # the old velocity as one more given function, amount 1
        ng = len(g); eg = np.moveaxis(g[:, 2:], (0, 1), (2, 3)); wd = W
        kp = kap / ((F.G.reshape(sh) / s.h)**2 + F.gG.reshape(sh)**2)**2 + kw * (s.h / F.G.reshape(sh))**kwp if kap else 0 * W
        Q = s.rows(rows, deg, sig, eps) if rows else None; T = None; S0 = np.zeros((ng, ng)); I, J, V, CI, CJ, CV, gi, gv = [[] for _ in range(8)]; Gg = None; ch = 400
        for a in range(0, s.np, ch):
            i = np.arange(a, min(a + ch, s.np)); val, e, nd, nt = s.lattice(lat, i); nf = nd.shape[1]; w = W[i][..., None, None]; E = np.concatenate([e, eg[i]], 2); dv = E[..., 0] + E[..., 1]
            M = np.concatenate([E * np.sqrt(w * D3), (np.sqrt(W[i] * kp[i])[..., None] * dv)[..., None]] + ([np.sqrt(w * rdt) * np.concatenate([val, np.moveaxis(g[:, :2][:, :, i], (0, 1), (2, 3))], 2)] if rdt else []), -1); M = np.moveaxis(M, 2, -1).reshape(len(i), -1, nf + ng); K = M.transpose(0, 2, 1) @ M
            I.append(np.repeat(nd, nf, 1).ravel()); J.append(np.tile(nd, (1, nf)).ravel()); V.append(K[:, :nf, :nf].ravel()); S0 += K[:, nf:, nf:].sum(0)
            if Gg is None: Gg = np.zeros((nt, ng)); RG = np.zeros((3 * s.nb, ng))
            np.add.at(Gg, nd.ravel(), K[:, :nf, nf:].reshape(-1, ng))
            if rows:
                c = np.einsum('pq,pqr,pqf->prf', W[i], Q[i], dv); rr = 3 * s.bit[i][:, None] + np.arange(3); CI.append(np.repeat(rr[:, :, None], nf, 2).ravel()); CJ.append(np.repeat(nd[:, None], 3, 1).ravel()); CV.append(c[:, :, :nf].ravel())
                np.add.at(RG, rr.ravel(), c[:, :, nf:].reshape(-1, ng))
        A = sp.coo_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(nt, nt)).tocsr(); dA = A.diagonal(); act = np.where(dA > 1e-26 * dA.max())[0]; A = A[act][:, act]; Gg = Gg[act]; n = len(act)
        if rows:
            C = sp.coo_matrix((np.concatenate(CV), (np.concatenate(CI), np.concatenate(CJ))), shape=(3 * s.nb, nt)).tocsr()[:, act]; keep = np.zeros(3 * s.nb, bool)
            q = np.abs(Q).max((1,)); bi = np.zeros((s.nb, 3)); np.maximum.at(bi, s.bit, q); keep = bi.ravel() > 0
            area = np.bincount(s.bit, W.sum(1))                          # one mean row a separate sea says nothing new: left out at its largest bit
            sb = np.zeros(s.nb, int); sb[s.bit] = s.sea
            if rows != 'weight':
                for z in np.unique(sb): j = np.where(sb == z)[0]; keep[3 * j[np.argmax(area[j])]] = False
            keep = np.where(keep)[0]; C = C[keep]; RG_ = RG[keep]; nr = len(keep)
        else: C = sp.csr_matrix((0, n)); RG_ = np.zeros((0, ng)); nr = 0
        # free global numbers go into the sparse system; motions are the right sides
        nfree = ng - nm; Gf, Gm = Gg[:, nm:], Gg[:, :nm]; dl = np.sqrt(np.maximum(np.diag(S0)[nm:], 1e-300))
        Gf = Gf / dl; Sff = S0[nm:, nm:] / dl / dl[:, None]; Sfm = S0[nm:, :nm] / dl[:, None]; Rf = RG_[:, nm:] / dl
        Kt = sp.bmat([[A, sp.csr_matrix(Gf), C.T], [sp.csr_matrix(Gf.T), sp.csr_matrix(Sff), sp.csr_matrix(Rf.T)], [C, sp.csr_matrix(Rf), sp.csr_matrix((nr, nr)) if nr else None]] if nr else [[A, sp.csr_matrix(Gf)], [sp.csr_matrix(Gf.T), sp.csr_matrix(Sff)]]).tocsr()
        dK = np.sqrt(np.maximum(Kt.diagonal(), 0)); b = -np.concatenate([Gm, Sfm, RG_[:, :nm]]); z, res = solver(Kt)(b)
        zu = np.concatenate([z[:n + nfree], np.eye(nm)]); KA = sp.bmat([[A, sp.csr_matrix(Gf), sp.csr_matrix(Gm)], [sp.csr_matrix(Gf.T), sp.csr_matrix(Sff), sp.csr_matrix(Sfm)], [sp.csr_matrix(Gm.T), sp.csr_matrix(Sfm.T), sp.csr_matrix(S0[:nm, :nm])]]).tocsr()
        R = zu.T @ (KA @ zu); s.res = res.max(); s.nunk = (n, nr, nfree); rr = C @ zu[:n] + Rf @ zu[n:n + nfree] + RG_[:, :nm]; s.rowres = np.abs(rr).max() if nr else 0.
        if info: s.sys = dict(A=A, Gf=Gf, C=C, Sff=Sff, Rf=Rf, b=b, z=z, act=act, dl=dl, keep=keep if rows else None, nm=nm, Gm=Gm, Sfm=Sfm, RG=RG_, S0=S0, lat=lat, lift=lift, nt=nt, n=n)
        return (R + R.T) / 2


def spread(R, Rr):
    e = sl.eigh(R, Rr, eigvals_only=True); return e[0] - 1, e[-1] - 1


ARMS = dict(U=dict(lift='old', rows='plain', kap=0), W=dict(lift='film', rows='weight', kap=0), D=dict(lift='free', rows='step', kap=1.), B=dict(lift='free', rows='plain', kap=1.), N=dict(lift='free', rows='step', kap=0), D10=dict(lift='free', rows='step', kap=10.), D01=dict(lift='free', rows='step', kap=.1), F=dict(lift='film', rows='step', kap=1.), D100=dict(lift='free', rows='step', kap=100.), R1=dict(lift='free', rows='step', kap=1., kw=1., kwp=1.), R=dict(lift='free', rows='step', kap=1., kw=1., kwp=1.5), S=dict(lat=2, lift='film', rows=None, kap=0), S3=dict(lat=3, lift='film', rows=None, kap=0))


def lines(L, h, s=0.):
    a = np.arange(-2 - 1e-9, np.ceil(L / h) + 3) + s; a = a[(a > -1) & (a < L / h + 1)] * h; return a


def graded(L, h, pts, q=1.5):
    """lines of size h at most, and at most (q - 1) x distance + the point's own size near each given point"""
    f = lambda x: min([h] + [z + (q - 1) * abs(x - c) for c, z in pts]); x = [-.37 * h]
    while x[-1] < L:
        d = f(x[-1]); 
        for _ in range(4): d = min(d, max(f(x[-1] + d), f(x[-1] + d / 2) if 0 else f(x[-1] + d)) * 1.0)
        x.append(x[-1] + d)
    x += [x[-1] + (x[-1] - x[-2])]; return np.array(x)
