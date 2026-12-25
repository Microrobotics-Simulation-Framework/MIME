"""step.py: one implicit step (fluid, moving solid, old field) in one block of columns: six unit motions and the old field's load; the solid's speed then from a 6 x 6 system.
Loops: tree = the unchanged one; zg = graph start or a given start, each correction put back by the graph map, z - T(B z)."""
import numpy as np, scipy.sparse as sp, scipy.linalg as sla, time
import mg, bx, lf, light, mot, gs, mass
nr = np.linalg.norm; mg.KCUT = 1e-10; mg.PARTS = True; mg.KEEP = False

class Rig:
    def __init__(s, ends, R, mid, h, L, m, beta, old=None, seg=True, d=(0., 0., 1.)):
        """ends: rows body end, cavity centre, (body's other end); beta = density / time step; old: the Rig of the step before (with .X its seven columns)"""
        t0 = time.time(); s.beta, s.R, s.h, s.L = beta, np.asarray(R, float), h, L; d = np.asarray(d, float)
        S = s.S = light.Light(R[0], R[1], 0., np.zeros(3), d, h, [(mid, m * h / 2**k) for k in range(1, L + 1)], [h] * (L + 1), 100., ends=ends)
        s.st = S.hook = mass.Step(beta, dict(S=old.S, arg=old.arg, c=old.local(old.X).reshape(-1, 27, 3, 7)) if old is not None else None)
        Lf = s.Lf = bx.BLeaf(S, d, lf.Leaf(S, d), 'box', 'parts', 'block'); Lf.Braw = Lf.rawB = None; s.arg = Lf.arg; s.n = Lf.n; s.Ga = Lf.Gact.tocsr(); s.Gat = s.Ga.T.tocsr()
        F, s.G, D0, _ = mot.six(S, Lf); s.F = np.zeros((s.n, 7)); s.F[:, :6] = F; s.D0 = D0; q = lambda A: A.reshape(-1, A.shape[-1]); s.G = np.column_stack([s.G, np.zeros(len(s.G))])
        if beta: s.F[:, :6] -= beta * (s.Gat @ q(s.st.fm)); s.D0 = D0 + beta * s.st.LL; s.F[:, 6] = beta * (s.Gat @ q(s.st.fo)[:, 6])       # load of the seventh column is set by the speed below
        s.fo = s.Gat @ q(s.st.fo); s.t_asm = time.time() - t0
        M = s.M = mg.MG(S, Lf, tol=1e-10, patch='star', null='drop')
        for l in M.lev: l.E = []; l.Y = []; l.pack = l.pack[:7] + (None, l.pack[8])
        s.D = M.lev[0].D; Lf.D = Lf.Dt = None; s.B, s.Bt = Lf.B, Lf.Bt; s.one = S.one; s.aB = abs(s.B); s.kd = Lf.kdiag
        s.g = gs.Graph(Lf, S, s.D, M.perm, M.rowd, mg.wet(S)); assert s.g.F is not None and not s.g.F.bad, 'graph'; s.nset = s.g.nset; s.t = time.time() - t0
        lv = np.array([k for k, x in S.leaf]); s.least = float((S.piv[:, 0] / (S.h0 / 2.**lv)**3).min()); s.leaves = len(lv)
    def local(s, U): return s.Ga @ U
    def Dk(s, x): return s.D @ x[s.M.perm]
    def Dkt(s, y): z = s.D.T @ y; u = np.empty_like(z); u[s.M.perm] = z; return u
    def K(s, x): return s.Dkt(s.Dk(x))
    def pj(s, p): return p - np.outer(s.one, s.one @ p)
    def tree(s, g): return s.M.tree(g, y=False)[0]
    def load(s, w):
        """the seventh column's load, for old field = columns times w (six speeds and 1); the elimination keeps the six unit columns free of it"""
        s.w = np.asarray(w, float); s.F[:, 6] = s.beta * (s.fo @ s.w); s.G[:, 6] = 0
    def solve(s, kind, U=None, stop=1e-10, cap=45, split=False, first=None):
        """first: another field (the old velocity, carried over), used as the first search direction after the graph start; so the start is never farther than the graph's own, whatever that field is"""
        F, G = s.F, s.G; f = F + 100. * (s.Bt @ G); zero = nr(f, axis=0) == 0; fn = np.where(zero, 1., np.sqrt((f**2).sum(0) + (G**2).sum(0))); gn = np.maximum(nr(G, axis=0), 1e-300); gn[6] = max(nr(G[:, :6], axis=0).max(), 1e-300) if not split else gn[6]
        read = s.M.treeT if kind == 'tree' else s.g.read; back = None if kind == 'tree' else s.g.T
        if U is None:
            if kind == 'tree': U = s.tree(G); U = U + s.tree(G - s.pj(s.B @ U))
            else: U = s.g.start(G)
        W = np.zeros_like(U); U0 = U; r0 = F - s.K(U0) if split else None; g0 = s.pj(s.B @ U0) - G; H = []; Q = None; rows0 = float((nr(g0[:, :6], axis=0) / gn[:6]).max())
        if first is not None:
            Z = first - U; Z = Z - back(s.pj(s.B @ Z)); rr = F - s.K(U); rr = rr - s.Bt @ s.pj(read(rr)); c = nr(s.Dk(Z), axis=0); ok = c > 0; Z = Z[:, ok] / c[ok]; R = np.linalg.qr(s.Dk(Z), mode='r'); Q = sla.solve_triangular(R, Z.T, trans='T').T; U = U + Q @ (Q.T @ rr)
        for k in range(cap + 1):
            if split: KU = s.K(W); rr = r0 - KU; b = g0 + s.pj(s.B @ W); V = U0 + W
            else: V = U; rr = F - s.K(U); b = s.pj(s.B @ U) - G
            p = s.pj(read(rr)); rr = rr - s.Bt @ p; q = rr - 100. * (s.Bt @ b); w = np.sqrt((q**2).sum(0) + (b**2).sum(0)) / fn; w[zero] = 0
            H.append([float(w.max()), float((nr(b[:, :6], axis=0) / gn[:6]).max()), float(abs(V).max()), float((nr(s.aB @ abs(V[:, :6]), axis=0) / gn[:6]).max() * 2.**-53), float((nr(b0_(s, split, U0, W, G), axis=0)[:6] / gn[:6]).max()) if split else 0.])
            if w.max() < stop or k == cap or not np.isfinite(w.max()): break
            Z = mg.cyclec(s.M, rr)
            if back: Z = Z - back(s.pj(s.B @ Z))
            if Q is not None: Z = Z - Q @ (Q.T @ s.K(Z)); Z = Z - Q @ (Q.T @ s.K(Z))
            c = nr(s.Dk(Z), axis=0); ok = c > 0; Z = Z[:, ok] / c[ok]; R = np.linalg.qr(s.Dk(Z), mode='r'); Q = sla.solve_triangular(R, Z.T, trans='T').T; dU = Q @ (Q.T @ rr)
            if split: W = W + dU
            else: U = U + dU
        s.p = p; f_ = lambda t: next((i for i, h in enumerate(H) if h[0] < t), None)
        return V, dict(k8=f_(1e-8), k9=f_(1e-9), k10=f_(1e-10), last=H[-1][0], floor=min(h[0] for h in H), rows=H[-1][1], start_rows=rows0, start=H[0][0], biggest=[H[0][2], H[-1][2]], rounding=H[-1][3], rows_whole=H[-1][4], hist=[h[0] for h in H])
    def E(s, U): V = s.Dk(U); x = s.F[:, :6].T @ U; return s.D0 - x - x.T + V.T @ V
    # the step before, carried over as a start
    def nodes(s):
        S, pts = s.S, s.Lf.pts; lev = np.searchsorted(S.sz // 3, pts, side='right') - 1; A = np.empty((len(pts), 3), np.int64)
        for k in range(S.L + 1):
            q = np.flatnonzero(lev == k)
            if len(q): A[q] = (np.array(np.unravel_index(pts[q] - S.sz[k] // 3, S.sh[k])).T - 1 + 2 * S.o[k]) * 2**(S.L - k)
        a = s.Lf.act; N = 1 << 14; A = A[a // 3]; own = np.zeros(s.n, bool)
        for u in s.Lf.ownu: own[u] = True
        return (((A[:, 0] * N + A[:, 1]) * N + A[:, 2]) * 3 + a % 3), own
    def carry(s, old):
        """shared nodes: copied where the node was shared before, else 0; each leaf's own functions: nearest to the old field in the step's own mass. A start only: nothing in the answer depends on it"""
        k, own = s.nodes(); ko, oo = old.nodes(); j = np.flatnonzero(~oo); o = j[np.argsort(ko[j])]; t = np.minimum(np.searchsorted(ko[o], k), len(o) - 1); hit = (ko[o][t] == k) & ~own; U = np.zeros((s.n, 7)); U[hit] = old.X[o[t[hit]]]
        c = s.local(U).reshape(-1, 27, 3, 7); b = s.st.fo.copy(); b[..., :6] -= s.st.fm
        for i, u in enumerate(s.Lf.ownu):
            if len(u):
                w = s.Lf.cell[i].own; A = s.st.Rm[i].T @ s.st.Rm[i]; r = b[i] - np.einsum('ab,bcd->acd', A, c[i]); A = A[np.ix_(w, w)]; d = 1 / np.sqrt(np.maximum(np.diag(A), 1e-300)); x = d[:, None] * np.linalg.lstsq(A * d * d[:, None], (d[:, None, None] * r[w]).reshape(len(w), -1), rcond=1e-8)[0]; U[u] += x.reshape(-1, 7)
        return U
    def relax(s, U):
        """the shared part kept; each leaf's own functions set by the step's own energy and load, leaf by leaf"""
        n = s.n; ip = np.empty(n, np.int64); ip[s.M.perm] = np.arange(n); at = np.empty(len(s.M.rowd), np.int64); at[s.M.rowd] = np.arange(len(s.M.rowd)); V = U.copy(); V[s.g.own] = 0; y = s.Dk(V); D = s.D.tocsc()
        for i, u in enumerate(s.Lf.ownu):
            if len(u):
                a0 = at[81 * i]; A = np.zeros((81, len(u)))
                for t, q in enumerate(ip[u]): z = slice(D.indptr[q], D.indptr[q + 1]); A[D.indices[z] - a0, t] = D.data[z]
                c = 1 / nr(A, axis=0); Q, R = np.linalg.qr(A * c); b = sla.solve_triangular(R, c[:, None] * s.F[u], trans='T') - Q.T @ y[a0:a0 + 81]; V[u] = c[:, None] * sla.solve_triangular(R, b)
        return V

def b0_(s, split, U0, W, G): return s.pj(s.B @ (U0 + W)) - G

class Solid:
    """a ball or a capsule: places, volume, second moments"""
    def __init__(s, c, u, half, r): s.c, s.u, s.half, s.r = np.array(c, float), np.array(u, float) / nr(u), half, r
    def ends(s, cav): return np.array([s.c - s.half * s.u, cav, s.c + s.half * s.u])
    def vol(s): return np.pi * s.r**2 * (4 / 3 * s.r + 2 * s.half)
    def second(s):
        r, l = s.r, 2 * s.half; Vs, Vc = 4 / 3 * np.pi * r**3, np.pi * r * r * l; a, b = Vs * r * r / 5 + Vc * r * r / 4, Vs * (r * r / 5 + l * l / 4 + 3 * r * l / 8) + Vc * l * l / 12; return a * np.eye(3) + (b - a) * np.outer(s.u, s.u)
    def own(s): S = s.second(); M = np.zeros((6, 6)); M[:3, :3] = s.vol() * np.eye(3); M[3:, 3:] = (np.trace(S) * np.eye(3) - S) / s.r**2; return M
    def moved(s, q, dt):
        w = q[3:] / s.r * dt; t = nr(w); k = w / t if t > 0 else np.array([0, 0, 1.]); X = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); Q = np.eye(3) + np.sin(t) * X + (1 - np.cos(t)) * X @ X; n = Solid(s.c + dt * q[:3], Q @ s.u, s.half, s.r); n.Q = Q; return n
    def cross(s, n, q): C = s.second() @ n.Q.T; return np.concatenate([s.vol() * q[:3], (np.trace(C) * np.eye(3) - C) @ q[3:] / s.r**2])
    def gap(s, cav, R):
        e = [s.c - s.half * s.u, s.c + s.half * s.u]; v = max(e, key=lambda x: nr(x - cav)) - cav; g = R - nr(v) - s.r; return g, cav + v / nr(v) * (R - g / 2)
