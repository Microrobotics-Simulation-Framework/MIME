"""form3.py: the element of form.py on the leaves of lat3.py (shapes that vary along all three directions). Quadratic functions times 1 / (1 + h0 phi), a leaf's own functions on its own box, four rows a leaf by faces."""
import numpy as np, scipy.sparse as sp, scipy.linalg as sla
from core import gauss
from form import Mesh, shapes
import cut3, graded

def rigid(centre, scale):
    """three translations, three spins about the centre at unit speed at distance `scale`: v = V0 + M x"""
    V0, M = np.zeros((3, 6)), np.zeros((3, 3, 6)); V0[:, :3] = np.eye(3)
    for k in range(3): a, b = (k + 1) % 3, (k + 2) % 3; M[b, a, 3 + k] = 1 / scale; M[a, b, 3 + k] = -1 / scale; V0[:, 3 + k] = -M[:, :, 3 + k] @ centre
    return V0, M

class Form3:
    r = 100.
    def __init__(s, S, V0, dv, lk, lift='whole', ng=4, nq=6, log=print, layer=0.):
        s.S = S; sol = S.sol; s.M = M = Mesh(S, S.L); nl = M.nc; assert nl == S.nl; nm = V0.shape[1]; at = M.of_leaf; leaf_of = np.empty(nl, int); leaf_of[at] = np.arange(nl); s.leaf_of = leaf_of; g, w_ = gauss(ng); gf, wf = gauss(nq); g2, w2 = gauss(2); s.points = 0
        def field(X):
            P = np.zeros((len(X), 2)); D = np.zeros((len(X), 2, 3)); cut3.phi(X, sol.W, sol.nheld, sol.fp, P, D); s.points += len(X); ph = P.sum(1); gr = D.sum(1); w = 1 / (1 + lk * ph); s.phimin = min(getattr(s, 'phimin', 1.), float(P.min() * lk)); b, db = P[:, 1], D[:, 1]
            if lift == 'whole': th = lk * b * w; dt = lk * (db * w[:, None] - (lk * b * w**2)[:, None] * gr)              # with w it adds up to 1 where the body is alone
            else: th = b / ph; dt = (db - th[:, None] * gr) / ph[:, None]
            return w, -lk * w[:, None]**2 * gr, th, dt
        geo = (sol.lo, sol.up, sol.tl, sol.tu); s.graded = 0
        def vol(e, c):
            P, N, A, Bp, T = S.P[e]; cube = lambda: (c.x0 + c.h * G3, W3 * c.h**3)
            if not layer: return cube() if S.full[e] else cut3.pts_solid(P, N, A, Bp, g, w_)
            if S.full[e] and graded.quiet(T, *geo, P, N, c.x0[2], c.x0[2] + c.h, 0): return cube()
            s.graded += 1; return graded.volume(P, N, A, Bp, T, *geo, layer, g, w_)
        def flat(d, cc, P, n, T, full):
            if not layer or (full and d < 2 and graded.quiet(*face_xy(T, d, cc, full), full[1], full[1] + full[2], 0)):
                if full: return np.column_stack([full[0] + full[2] * gx, full[1] + full[2] * gy]), wy * full[2]**2
                Q, Y = cut3.pts_flat(P, n, gf, wf); return Q, Y[:, 2]
            if d < 2: return graded.upright(P, n, T, *geo, d, cc, layer, gf, wf)
            Q, m = graded.strips(P, n, T, *geo, cc, layer, S.h0)
            if full and len(m) == len(n): return np.column_stack([full[0] + full[2] * gx, full[1] + full[2] * gy]), wy * full[2]**2
            Q, Y = cut3.pts_flat(Q, m, gf, wf); return Q, Y[:, 2]
        def face_xy(T, d, cc, full): e = np.array([[full[0], 0], [full[0] + full[2], 0]]); e[:, 1] = cc; e = e if d else e[:, ::-1].copy(); return T, *geo, np.repeat(e[None], len(T), 0), np.full(len(T), 2)
        vel = lambda X: V0[None] + np.einsum('pgn,qg->qpn', dv, X); s.D0 = np.zeros((nm, nm)); Re = np.zeros((nl, 81, 81)); B = np.zeros((nl, 4, 27, 3)); gV = np.zeros((nl, 4, nm)); fe = np.empty((nl, 81, nm)); M0 = np.empty((nl, 4, 4)); s.mt = np.empty((nl, 3)); iu = np.arange(27); G3 = np.stack([a.ravel() for a in np.meshgrid(g, g, g, indexing='ij')], 1); W3 = np.einsum('i,j,k->ijk', w_, w_, w_).ravel()
        for i in range(nl):
            e = leaf_of[i]; c = M.cells[i]; X, W = vol(e, c); w, dw, th, dt = field(X); m = len(W); sw = np.sqrt(W); y = (X - c.a) / c.l; mt = W @ y / W.sum(); s.mt[i] = mt; q = np.column_stack([np.ones(m), y - mt]); N, G = shapes(c, X); x = (sw[:, None, None] * (N[:, :, None] * dw[:, None] + w[:, None, None] * G)); v = vel(X)
            LL = np.einsum('qpn,qg->qpgn', v, dt) + dv[None] * th[:, None, None, None]; EE = sw[:, None, None, None] * (LL + LL.transpose(0, 2, 1, 3)); s.D0 += .5 * np.einsum('qpgn,qpgm->nm', EE, EE, optimize=True); fe[i] = -np.einsum('qag,qpgn->apn', x, EE, optimize=True).reshape(81, nm)
            Y = x.reshape(m, 81); Y = np.linalg.qr(Y, mode='r') if m > 81 else Y; Y = Y.reshape(-1, 27, 3); k = len(Y); XX = Y.transpose(0, 2, 1); Z = np.zeros((k, 3, 3, 27, 3))                        # rows (d_g u_p + d_p u_g) / sqrt 2
            for p in range(3): Z[:, p, :, :, p] += XX; Z[:, :, p, :, p] += XX
            R = np.linalg.qr(Z.reshape(9 * k, 81) / np.sqrt(2), mode='r'); Re[i, :len(R)] = R
            for k in range(3): B[i, 1 + k, :, k] -= (W * w) @ N / c.l[k]; gV[i, 1 + k] -= np.einsum('q,qn,q->n', W, v[:, k], th) / c.l[k]
            M0[i] = np.linalg.inv(np.linalg.qr(sw[:, None] * q, mode='r')).T
            if i % 2000 == 0: log('leaf', i, 'of', nl, 'points', s.points)
        gy, gx = [a.ravel() for a in np.meshgrid(gf, gf)]; wy = np.outer(wf, wf).ravel()
        for d, cc, a, b, sg, sh, P, n, T, ar, full in S.face:
            Q2, Y = flat(d, cc, P, n, T, full)
            Q = np.empty((len(Q2), 3)); Q[:, d] = cc; Q[:, [o for o in range(3) if o != d]] = Q2; w, _, th, _ = field(Q); fl = vel(Q)[:, d] * th[:, None]
            for e, sn, z in ((a, sg, 0.), (b, -sg, sh)):
                i = at[e]; c = M.cells[i]; Qe = Q + np.array([0, 0, z]); N, _ = shapes(c, Qe); N[:, c.own] = 0; q = np.column_stack([np.ones(len(Q)), (Qe - c.a) / c.l - s.mt[i]]); B[i, :, :, d] += sn * (q * (Y * w)[:, None]).T @ N; gV[i] += sn * (q * Y[:, None]).T @ fl
        for e, _, Q, Y, tag in S.wallpts(g2, w2):
            if tag: i = at[e]; c = M.cells[i]; q = np.column_stack([np.ones(len(Q)), (Q - c.a) / c.l - s.mt[i]]); gV[i] += q.T @ np.einsum('qp,qpn->qn', Y, vel(Q))
        Be = B.reshape(nl, 4, 81); ge = -gV; log('points', s.points); s.net = float(abs(ge[:, 0].sum(0)).max() / max(abs(ge[:, 0]).sum(0).max(), 1e-300))
        s.assemble(Re, Be, fe, ge, M0, nm); log('assembled')
    def assemble(s, Re, Be, fe, ge, M0, nm):
        S, M = s.S, s.M; nl = M.nc; Gm = sp.kron(M.G, sp.identity(3)).tocsr(); ju, iu = np.triu_indices(81); rl = np.arange(81, 0, -1); K = sp.csr_matrix((Re[:, ju, iu].ravel(), (81 * np.arange(nl)[:, None] + iu).ravel(), np.concatenate([[0], np.cumsum(np.tile(rl, nl))])), (81 * nl, 81 * nl)); K = (K @ Gm).tocsc(); K.eliminate_zeros(); kd = np.asarray(K.multiply(K).sum(0)).ravel(); act = np.flatnonzero(kd > 0); pos = np.full(3 * M.npt, -1); pos[act] = np.arange(len(act)); s.act, s.n = act, len(act); K = K[:, act]; kd = kd[act]; s.kdiag = kd
        bs = lambda A: (sp.bsr_matrix((A, np.arange(nl), np.arange(nl + 1)), shape=(4 * nl, 81 * nl)) @ Gm).tocsr()[:, act]; Br = bs(Be); s.ownu = []; Mm = M0.copy(); m0 = Br[::4]; s.netB = float((abs(np.asarray(m0.sum(0))) / np.maximum(np.asarray(abs(m0).sum(0)), 1e-300)).max()); s.netBabs = float(abs(np.asarray(m0.sum(0))).max() / abs(m0).max())
        for i in range(nl):
            o = M.cells[i].own; u = pos[(3 * M.own(i)[:, None] + np.arange(3)).ravel()]; s.ownu.append(u); r_ = (3 * o[:, None] + np.arange(3)).ravel(); Bi = Br[4 * i:4 * i + 4]; J = np.unique(Bi.indices); Wt = Bi[:, J].toarray().T / np.sqrt(kd[J])[:, None]
            Ro = Re[i][:, r_]; sc = np.linalg.norm(Ro, axis=0); U, sv, Vt = np.linalg.svd(Ro / sc, full_matrices=False); Wt = np.vstack([Vt @ (Be[i][:, r_] / sc).T / sv[:, None], Wt[~np.isin(J, u)]]); cs = np.linalg.norm(Wt, axis=0); Mm[i] = sla.solve_triangular(np.linalg.qr(Wt / cs, mode='r'), np.diag(1 / cs), trans='T')
        s.Mm = Mm; one = np.linalg.solve(Mm.transpose(0, 2, 1), np.tile(np.eye(4)[:, :1], (nl, 1, 1)))[:, :, 0].ravel(); S.one = one / np.linalg.norm(one); s.B = bs(np.einsum('cij,cjk->cik', Mm, Be)); s.B.eliminate_zeros(); s.Bt = s.B.T.tocsr(); s.Dk = K.tocsr(); s.nk = 81 * nl; s.F = (Gm.T @ fe.reshape(-1, nm))[act]; s.G = np.einsum('cij,cjn->cin', Mm, ge).reshape(-1, nm); s.sets = S.set[s.leaf_of]; e = np.sort(M.of_leaf[S.edge], 1); s.edge = np.unique(e[e[:, 0] != e[:, 1]], axis=0)
