"""A told ball gliding over (or towards) a wall in water with inertia: ten and more steps. The free tables ride with the ball, the room's stay. Each step: old flow carried (skew, two inner times, one or two passes),
then the friction solve. Books of the ordinary energy, the weak law apart. Units: ball 1, viscosity 1."""
import numpy as np, sys, time, json
from scipy.linalg import lu_factor, lu_solve
from at3 import J, I3, LC, h3, Body, Scene, told, Room
import chol
def full(H, G):
    """scalar in place k: speeds [n,m,3 places,3], slopes [n,m,3,3,3] (u_i,l)"""
    U = np.einsum('ijk,nmj->nmki', LC, G); D = np.einsum('ijk,nmjl->nmkil', LC, H); return U, D
class March(Scene):
    def place(s, sh): s.sh = np.array(sh, float)
    def ray(s, b, others, d, gx, gw, w, far):               # laid frame, room shifted the other way
        c0 = b.c; end = 1e9; pos = b.c + s.sh
        for i in range(3):
            if d[i] > 1e-14: end = min(end, (s.L - pos[i]) / d[i])
            if d[i] < -1e-14: end = min(end, ((0. if s.wall and i == 2 else -s.L) - pos[i]) / d[i])
        Ai = b.w.Ai.reshape(-1, 4, 4); A = Ai[:, :, :3] @ b.c + Ai[:, :, 3]; Bq = Ai[:, :, :3] @ d; fl = np.abs(Bq) < 1e-11; bad = (fl & (A < -1e-11)).any(1); Bq = np.where(fl, 0., Bq)
        with np.errstate(divide='ignore', invalid='ignore'): r = np.where(fl, 0., -A / Bq)
        lo = np.where(Bq > 0, r, -np.inf).max(1); hi = np.where(bad, -np.inf, np.where(Bq < 0, r, np.inf).min(1)); k = np.nonzero(np.minimum(hi, end) > np.maximum(lo, 1.) + 1e-12)[0]; lo, hi = lo[k], hi[k]
        br = [1., end, 1 + b.b[0], 1 + b.b[1]] + list(lo) + list(hi); x = 1.3
        while x < end: br.append(x); x *= far
        if end < 2.: br += list(1 + (end - 1) * np.array([1 / 3, 2 / 3]))
        br = np.unique(np.clip(br, 1., end)); br = br[np.concatenate([[True], np.diff(br) > 1e-11])]; p, q = br[:-1], br[1:]; mid = .5 * (p + q); y = (mid[:, None] + .5 * (q - p)[:, None] * gx).ravel(); ww = (.5 * (q - p)[:, None] * gw).ravel() * y * y * w
        tt = -np.ones((len(mid), 1), int)
        if len(k): M = np.maximum(lo - mid[:, None], mid[:, None] - hi); a = M.min(1) < 1e-7; tt[a, 0] = k[M.argmin(1)[a]]
        return pos + y[:, None] * d, ww, np.repeat(tt, len(gx), 0)
    def fields(s, x, tt, sh, V=None):
        """columns and speeds (and slopes) of every function at fixed places x with the ball at shift sh"""
        b = s.B[0]; xl = x - sh; n = len(x); D = b.dist(xl); one = J(np.ones(n), np.zeros((n, 3)), np.zeros((n, 3, 3))); t = (D + (-b.b[0])) * (1 / (b.b[1] - b.b[0])); ok = (t.v > 0) & (t.v < 1)
        from at3 import h5
        f = 1 - h5(J(np.clip(t.v, 0, 1), t.g * ok[:, None], t.h * ok[:, None, None])); z = J(x[:, 2], np.tile(I3[2], (n, 1)), np.zeros((n, 3, 3))); H0 = D + z; t = D / H0; w = f * (1 - h3(t)); g = f * D * D * (1 - t) * (1 - t) / H0; w0 = 1 - w; L = []
        mul = lambda al, N, G, H: (al.v[:, None, None] * G + al.g[:, None, :] * N[:, :, None], al.v[:, None, None, None] * H + (al.g[:, None, :, None] * G[:, :, None, :]) + (al.g[:, None, None, :] * G[:, :, :, None]) + al.h[:, None] * N[:, :, None, None])
        A, G, H = told(xl, b.c); S = np.zeros((n, 6, 3)); dS = np.zeros((n, 6, 3, 3))
        for k in range(3): g1, h1 = mul(w, A[:, :6, k], G[:, :6, k], H[:, :6, k]); U, dU = full(h1, g1); S += U[:, :, k]; dS += dU[:, :, k]
        L.append((np.arange(n), np.tile(s.N + np.arange(6), (n, 1)), S, dS)); m = np.nonzero(tt[:, 0] >= 0)[0]
        if len(m):
            q = tt[m, 0]; N, G, H = b.w.eval(q // 12, q % 12, xl[m]); id = b.w.dof[q // 12]; sub = lambda q: J(q.v[m], q.g[m], q.h[m]); g1, h1 = mul(sub(g), N, G, H); U, dU = full(h1, g1); L += [(m, k * b.nT + id, U[:, :, k], dU[:, :, k]) for k in range(3)]
            wi = sub(w); L.append((m, 3 * b.nT + id, np.einsum('ijk,nj,nmk->nmi', LC, wi.g, G, optimize=True), np.einsum('ijk,njl,nmk->nmil', LC, wi.h, G, optimize=True) + np.einsum('ijk,nj,nmkl->nmil', LC, wi.g, H, optimize=True)))
        m = np.nonzero((np.abs(w0.v) + np.abs(w0.g).sum(1)) > 0)[0]
        if len(m): N, G, H, id = s.R.eval(x[m], s.R.cell(x[m])); g1, h1 = mul(J(w0.v[m], w0.g[m], w0.h[m]), N, G, H); U, dU = full(h1, g1); L += [(m, s.or_ + k * s.R.ndof + id, U[:, :, k], dU[:, :, k]) for k in range(3)]
        if V is None: return L
        # rate at fixed places while the ball glides along the wall: everything of the ball's is a function of x - V t; the room's functions only through w0
        R = [(l[0], l[1], None, -np.einsum('nmil,l->nmi', l[3], V)) for l in L[:len(L) - (3 if len(m) else 0)]]
        if len(m): al = J(-(w0.g[m] @ V), -np.einsum('nab,b->na', w0.h[m], V), None); g1 = al.v[:, None, None] * G + al.g[:, None, :] * N[:, :, None]; Ud = np.einsum('ijk,nmj->nmki', LC, g1); R += [(m, s.or_ + k * s.R.ndof + id, None, Ud[:, :, k]) for k in range(3)]
        return L, R
    def setup(s, dq):
        b = s.B[0]; ok = np.zeros(s.N, bool); d = np.unique(b.w.dof)
        for k in range(4): ok[k * b.nT + d] = True
        for k in range(3): ok[s.or_ + k * s.R.ndof:s.or_ + (k + 1) * s.R.ndof] = s.R.free
        s.cols = np.nonzero(ok)[0]; s.new = -np.ones(s.N + 6, int); s.new[s.cols] = np.arange(len(s.cols)); s.nf = len(s.cols); s.new[s.N:] = s.nf + np.arange(6); s.n = s.nf + 6; s.dq = dq
    def sums(s, sh, V=None, amounts=None, want='MK', chunk=2500):
        """M, K, and N (needs the ball's speed V and the carrying amounts) with the ball at shift sh"""
        s.place(sh); key0 = tuple(np.round(sh, 13))
        if getattr(s, 'pkey', None) != key0: s.pts = s.points_f(*s.dq, axis=[0, 0, -1.], deg=s.deg, far=s.far); s.pkey = key0
        X, W, TT = s.pts; c = s.R.cell(X); blk = (c[:, 0] // 2) * 400 + (c[:, 1] // 2) * 20 + c[:, 2] // 2; key = np.lexsort([np.maximum(TT[:, 0], 0), blk]); X, W, TT, blk = X[key], W[key], TT[key], blk[key]; cuts = np.concatenate([[0], np.nonzero(np.diff(blk))[0] + 1, [len(X)]]); out = {a: np.zeros((s.n, s.n)) for a in want}; s.npt = len(X); ins = 0
        for p0, q0 in zip(cuts[:-1], cuts[1:]):
            k = max(1, int(np.ceil((q0 - p0) / chunk))); e = np.linspace(p0, q0, k + 1).astype(int)
            for p, q in zip(e[:-1], e[1:]):
                x, tt, r = X[p:q], TT[p:q], np.sqrt(W[p:q]); L = s.fields(x, tt, s.sh, V if 'N' in want and not s.fd else None); L, Rt = L if isinstance(L, tuple) else (L, None); cols = np.unique(np.concatenate([np.unique(l[1]) for l in L])); cols = cols[s.new[cols] >= 0]; loc = -np.ones(s.N + 6, int); loc[cols] = np.arange(len(cols)); j = s.new[cols]; nc = len(cols); ij = np.ix_(j, j)
                def put(k, comps, L=L):
                    B = np.zeros((len(comps), q - p, nc + 1))
                    for l in L:
                        for a, f in enumerate(comps): B[a][l[0][:, None], loc[l[1]]] = f(l) * r[l[0], None]
                    return B[:, :, :-1]
                BU = put(3, [lambda l, i=i: l[2][:, :, i] for i in range(3)]); BUr = BU.reshape(-1, nc)
                if 'M' in want: out['M'][ij] += BUr.T @ BUr * s.rho
                if 'K' in want:
                    BE = put(6, [lambda l, i=i: 2 ** .5 * l[3][:, :, i, i] for i in range(3)] + [lambda l, a=a, b=b: l[3][:, :, a, b] + l[3][:, :, b, a] for a, b in ((1, 2), (0, 2), (0, 1))]).reshape(-1, nc); out['K'][ij] += BE.T @ BE
                if 'N' in want:
                    cv = np.einsum('inm,m->ni', BU, amounts[j]) / r[:, None]; Bc = put(3, [lambda l, i=i: np.einsum('nml,nl->nm', l[3][:, :, i], cv[l[0]]) for i in range(3)])
                    if Rt is not None: BA = Bc + put(3, [lambda l, i=i: l[3][:, :, i] for i in range(3)], Rt); out['N'][ij] += BUr.T @ BA.reshape(-1, nc) * s.rho; continue
                    h = 1e-5; Lp, Lm = s.fields(x, tt, s.sh + h * V), s.fields(x, tt, s.sh - h * V)
                    BA = Bc + put(3, [lambda l, i=i: l[2][:, :, i] / (2 * h) for i in range(3)], Lp) - put(3, [lambda l, i=i: l[2][:, :, i] / (2 * h) for i in range(3)], Lm); out['N'][ij] += BUr.T @ BA.reshape(-1, nc) * s.rho
        return out
def run(p, save=None):
    t0 = time.time(); g = p['gap']; at = np.array(p.get('at', [0, 0]), float); b = Body([at[0], at[1], 1 + g], n=p.get('n', 2), layers=p.get('lay', [.05, .2]), b=tuple(p.get('b', (.15, .6))), turn=p.get('turn', 1))
    S = March([b], True, H=p.get('H', .6), L=p.get('L', 6.), gr=p.get('gr', 1.7), rb=[[-1.8, -1.8], [1.8, 1.8]]); S.gap = g; S.rho = p['rho']; S.deg = p.get('deg', 4); S.fd = p.get('fd', 0); S.far = p.get('far', 1.6); S.setup((p.get('hm', .6), .6, .5, p.get('nr', 3))); dt = p['dt']; ns = p['steps']; eps = p.get('eps', 1e-7); ax = p.get('ax', 0); passes = p.get('passes', 2)
    ramp = p.get('ramp', .25); spd = lambda t: p.get('speed', 1.) * (1. if t >= ramp else (3 * (t / ramp) ** 2 - 2 * (t / ramp) ** 3)); way = lambda t: np.interp(t, TT, WW); TT = np.linspace(0, dt * ns + 1, 200001); vv = np.array([spd(a) for a in TT]); WW = np.concatenate([[0], np.cumsum(.5 * (vv[1:] + vv[:-1]) * np.diff(TT))]); e = np.zeros(3); e[ax] = 1.
    n, nf = S.n, S.nf; A0 = S.sums(0 * e); M0, K0 = A0['M'], A0['K']; dM = np.diag(M0).copy(); dK = np.diag(K0).copy(); dM[nf:] = 0; dK[nf:] = 0; dead = dM < 1e-9 * np.median(dM[:nf]); dM[dead[:n]] = np.median(dM[:nf]) * 1e-3; dM[nf:] = 0; dK[:nf] = np.maximum(dK[:nf], 1e-3 * np.median(dK[:nf])); wM, wK = eps * dM, eps * dK; add = lambda A, d: (A.__setitem__((np.arange(n), np.arange(n)), A[np.arange(n), np.arange(n)] + d), A)[1]
    M0 = add(M0, wM); x0 = np.zeros(n); xm = None; res = []; print('unknowns', nf, 'points', S.npt, '%.0f s' % (time.time() - t0), flush=True); fr = np.arange(nf); tl = np.arange(nf, n); sq = (.5 - 12 ** -.5, .5 + 12 ** -.5)
    for k in range(ns):
        t = k * dt; Va, Vb = np.zeros(6), np.zeros(6); Va[ax] = spd(t); Vb[ax] = spd(t + dt); s0, s1 = way(t), way(t + dt); vg = (s1 - s0) / dt; r1 = np.zeros(6); st1 = 0.; a = b1 = x0
        if k and p.get('carry', 1):
            Mq = []; y0, y1 = x0, x0 if xm is None else 2 * x0 - xm
            for ps in range(passes):
                Sq = []
                for i, q in enumerate(sq):
                    c = y0 + q * (y1 - y0); c = c.copy(); c[tl] = 0; c[nf + ax] = vg; o = S.sums((s0 + q * (s1 - s0)) * e, V=vg * e, amounts=c, want='MN' if ps == 0 else 'N')
                    if ps == 0: Mq.append(add(o['M'], wM))
                    Sq.append(.5 * (o['N'] - o['N'].T) if p.get('fault') != 'skew' else o['N'])
                if ps == 0: A1 = S.sums(s1 * e); M1, K1 = add(A1['M'], wM), add(A1['K'], wK)
                # rows y_a, y_b ; columns a, b
                Aaa, Aab, Aba, Abb = .5 * M0, np.zeros((n, n)), np.zeros((n, n)), .5 * M1
                for q, M, Sk in zip(sq, Mq, Sq):
                    for (R, w1, sg) in ((0, 1 - q, -1), (1, q, 1)):          # y = w1 on this row, (y_b - y_a) = sg
                        Ca = .5 * (.5 * (-w1 * M - sg * (1 - q) * M) + dt * w1 * (1 - q) * Sk); Cb = .5 * (.5 * (w1 * M - sg * q * M) + dt * w1 * q * Sk)
                        if R == 0: Aaa = Aaa + Ca; Aab = Aab + Cb
                        else: Aba = Aba + Ca; Abb = Abb + Cb
                Z = np.block([[Aaa, Aab], [Aba, Abb]]); rh = np.concatenate([M0 @ x0, np.zeros(n)]); fi = np.concatenate([fr, n + fr]); ti = np.concatenate([tl, n + tl]); xx = np.zeros(2 * n); xx[tl] = Va; xx[n + tl] = Va; sc = 1 / np.sqrt(np.abs(np.concatenate([np.diag(M0)[fr], np.diag(M1)[fr]])) + 1e-300)
                Zf = Z[np.ix_(fi, fi)] * sc[:, None] * sc; bb = (rh[fi] - Z[np.ix_(fi, ti)] @ xx[ti]) * sc; xx[fi] = sc * lu_solve(lu_factor(Zf, overwrite_a=True, check_finite=False), bb); lf = Z @ xx - rh; r1 = lf[tl] + lf[n + tl]; a, b1 = xx[:n], xx[n:]; y0, y1 = a, b1; del Z, Zf
            st1 = .5 * (a - x0) @ M0 @ (a - x0)
        else: A1 = S.sums(s1 * e); M1, K1 = add(A1['M'], wM), add(A1['K'], wK)
        C = M1 + dt * K1; x1 = np.zeros(n); x1[tl] = Vb; bb = M1[fr] @ b1 - C[np.ix_(fr, tl)] @ Vb; sc = 1 / np.sqrt(np.diag(C)[fr]); Cf = np.asfortranarray(C[np.ix_(fr, fr)] * sc[:, None] * sc); chol.factor(Cf); x1[fr] = sc * chol.solve(Cf, bb * sc); r2 = (C @ x1 - M1 @ b1)[tl]
        F = (r1 + r2) / dt; loss = dt * x1 @ K1 @ x1; E0, E1 = .5 * x0 @ M0 @ x0, .5 * x1 @ M1 @ x1; st2 = .5 * (x1 - b1) @ M1 @ (x1 - b1); work = r1 @ Va + r2 @ Vb; weak = .5 * wM @ (x1 * x1); hold = (K1 @ x1)[tl]; hand = .5 * b1 @ M1 @ b1 - E0
        o = dict(t=t + dt, F=F.tolist(), F1=(r1 / dt).tolist(), E=E1 - weak, Eweak=weak, loss=loss, step_loss=st1 + st2, work=work, shut=E1 - E0 + loss + st1 + st2 - work, false=E1 - E0 + loss - work, carried=hand, way=s1); res.append(o); print(json.dumps({a: (np.round(b, 6).tolist() if isinstance(b, list) else float('%.6g' % b)) for a, b in o.items()}), '%.0f s' % (time.time() - t0), flush=True)
        xm, x0, M0 = x0, x1, M1; assert np.isfinite(E1)
        if save: json.dump(dict(p, scene='march', unk=nf, rows=res), open(save, 'w'))
if __name__ == '__main__': run(json.loads(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else None)
