"""2-D lattice form with a weight that may be a matrix.
wt='s': velocity = weight (scalar, goes to zero like the distance) x Q2.
wt='m': weight matrix (1 + sum_j h/d_j) I + sum_j (h/d_j)^2 n_j n_j^T, inverted: along a wall like d, normal to it like d^2.
Geometry, cutting, quadrature: from bo.py, unchanged. Assembly for coupled components and the solve: here."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
import bo
from bo import Form, Body, box, ngon, plate, q2, FORMS

def dist(b, x):
    """distance, unit direction, curvature (1/d round a corner, else 0); inside: d <= 0"""
    k = x @ b.n.T - b.o; i = np.argmax(k, 1); r = np.arange(len(x)); d = k[r, i].copy(); g = b.n[i].copy(); cu = np.zeros(len(x))
    out = d > 0; tt = x @ b.t.T - np.sum(b.t * b.V, 1); best = np.full(len(x), np.inf); G = g.copy()
    for a in range(len(b.V)):
        on = (tt[:, a] >= 0) & (tt[:, a] <= b.l[a]) & (k[:, a] > 0)
        dd = np.where(on, k[:, a], np.inf); m = dd < best; best[m] = dd[m]; G[m] = b.n[a]; cu[m] = 0
        y = x - b.V[a]; rr = np.hypot(y[:, 0], y[:, 1]); c = (a - 1) % len(b.V)
        m = (tt[:, a] <= 0) & (tt[:, c] >= b.l[c]) & out & (rr < best); best[m] = rr[m]; G[m] = y[m] / np.maximum(rr[m, None], 1e-300); cu[m] = 1 / np.maximum(rr[m], 1e-300)
    lost = out & np.isinf(best); d[lost] = 0; out &= ~lost            # a point on a corner to rounding, seen by neither side nor corner
    d[out] = best[out]; g[out] = G[out]; cu[~out] = 0
    return d, g, cu
I2 = np.eye(2)
def _ser(a, d):
    """g = atan(d/a)/d and its first and second derivative in d; series where d/a is small (rounding only)"""
    z = d / a; m = np.abs(z) < .3; z2 = np.where(m, z * z, 0); g = 0 * a; g1 = 0 * a; g2 = 0 * a
    for k in range(17, -1, -1):
        c = (-1.)**k / (2 * k + 1); g = g * z2 + c
        if k: g1 = g1 * z2 + 2 * k * c; g2 = g2 * z2 + 2 * k * (2 * k - 1) * c
    dd = np.where(m, 1., d); at = np.arctan(z); R = a * a + d * d
    return (np.where(m, g / a, at / dd), np.where(m, g1 * z / a**2, -at / dd**2 + a / (dd * R)), np.where(m, g2 / a**3, 2 * at / dd**3 - 2 * a / (dd**2 * R) - 2 * a / R**2))
def smooth(b, x):
    """I = (1/pi) integral over the outline of 1/r^2 (= 1/distance at a flat side), its gradient over itself, and the gradient of that"""
    J = 0.; g = 0.; H = 0.
    for k in range(len(b.V)):
        y = x - b.V[k]; t = y @ b.t[k]; d = y @ b.n[k]; e1, e2 = -t, b.l[k] - t; tiny = 1e-150
        out = e1 * e2 > 0; d0 = np.where(np.abs(d) > tiny, d, tiny)
        A = np.where(out, e1, 1.); B = np.where(out, e2, 1.); u, v = _ser(A, d0), _ser(B, d0); j = [p - q for p, q in zip(u, v)]
        f = []
        for a in (e1, e2):
            at = np.arctan2(a, np.abs(d0)) * np.sign(d0); R = a * a + d0 * d0; f.append((at / d0, -at / d0**2 - a / (d0 * R), 2 * at / d0**3 + 2 * a / (d0**2 * R) + 2 * a / R**2))
        j = [np.where(out, p, r - q) for p, q, r in zip(j, *f)]
        R1, R2 = e1 * e1 + d * d, e2 * e2 + d * d
        jt = -(1 / R2 - 1 / R1); jtt = -2 * e2 / R2**2 + 2 * e1 / R1**2; jtd = 2 * d / R2**2 - 2 * d / R1**2
        T, n = b.t[k], b.n[k]; J = J + j[0]; g = g + jt[:, None] * T + j[1][:, None] * n
        H = H + jtt[:, None, None] * np.outer(T, T) + j[2][:, None, None] * np.outer(n, n) + jtd[:, None, None] * (np.outer(T, n) + np.outer(n, T))
    v = g / J[:, None]
    return J / np.pi, v, H / J[:, None, None] - v[:, :, None] * v[:, None]
class SForm(Form):
    def __init__(s, N, M, bodies, wt='s', tie=0., share=0, **k):
        s.share = share; s.wt, s.tie = wt, tie
        if wt in 'qi':                  # the angle dependence at a corner now reaches into the side regions: quadrature only
            for b in bodies:
                if hasattr(b, 'half'): continue
                reg = []; b.half = 1
                for r_, (hp, c) in enumerate(b.reg):
                    if c is not None: reg.append((hp, c)); continue
                    a = r_ // 2; m = b.t[a] @ (b.V[a] + b.V[(a + 1) % len(b.V)]) / 2; reg += [(hp + [(-b.t[a], -m)], b.V[a]), (hp + [(b.t[a], m)], b.V[(a + 1) % len(b.V)])]
                b.reg = reg
        super().__init__(N, M, bodies, **k)
    def lines(s, i, j):
        G = super().lines(i, j)
        if s.share == 3:
            for b in s.box:
                if b['lo'][0] < i + 1 and b['hi'][0] > i and b['lo'][1] < j + 1 and b['hi'][1] > j:
                    G += [((1., 0.) if k == 0 else (0., 1.), v) for k, m in ((0, i), (1, j)) for v in (b['c'][k] - b['a'][k], b['c'][k] + b['a'][k]) if m < v < m + 1]
        return G
    def walls(s, x):
        n = len(x); D = []; ins = np.zeros(n, bool); own = np.full(n, -1)
        for b, B in enumerate(s.B):
            d, g, c = dist(B, x); m = d <= 1e-14; ins |= m; own[m] = b; d = np.where(m, 1., np.maximum(d, 1e-30))
            if s.wt in 'qi':
                z = np.where(m[:, None], B.V[0] + 3 * (B.V[0] - B.c), x); I, v, gv = smooth(B, z); D.append((1 / I, v, gv)); continue
            v = -g / d[:, None]; D.append((d, v, (-c / d)[:, None, None] * (I2 - g[:, :, None] * g[:, None]) + v[:, :, None] * v[:, None]))
        for q, g in ((x[:, 0], (1, 0)), (s.N - x[:, 0], (-1, 0)), (x[:, 1], (0, 1)), (s.M - x[:, 1], (0, -1))):
            q = np.maximum(q, 1e-30); v = -np.array(g, float) / q[:, None]; D.append((q, v, v[:, :, None] * v[:, None]))
        return D, ins, own
    def part(s, w, h):
        """one wall's share of T: h/d I + h^2 v v^T, v = gradient of log(1/d); and its gradient (last index: derivative)"""
        d, v, gv = w; a = h / d; m = s.wt in 'mq'; ga = a[:, None] * v
        P = a[:, None, None] * I2; gP = np.einsum('pk,ij->pijk', ga, I2)
        if m: P = P + h * h * v[:, :, None] * v[:, None]; z = np.einsum('pik,pj->pijk', gv, v); gP = gP + h * h * (z + z.transpose(0, 2, 1, 3))
        return P, gP, a
    def inv(s, D, h, one=1.):
        """W = (one I + sum of shares)^-1 and its gradient, without cancellation for tiny distances"""
        n = len(D[0][0]); al = np.full(n, float(one)); A = np.zeros((n, 2, 2)); gT = 0.; L = []
        for w in D:
            P, gP, a = s.part(w, h); L.append((P, gP)); al += a; gT = gT + gP
            if s.wt in 'mq': t = h * np.stack([-w[1][:, 1], w[1][:, 0]], 1); A += t[:, :, None] * t[:, None]
        tr = A[:, 0, 0] + A[:, 1, 1]; dS = 0.
        if s.wt in 'mq':
            for i in range(len(D)):
                for j in range(i):
                    u, v = D[i][1], D[j][1]; dS = dS + h**4 * (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])**2
        det = al * al + al * tr + dS
        W = (al[:, None, None] * I2 + A) / det[:, None, None]
        return W, -np.einsum('pij,pjlk,plm->pimk', W, gT, W), L
    def vbasis(s, i, j, x):
        """ids; values (p, f, comp); gradients (p, f, comp, k); lifts first: 3 a body (two translations, spin)"""
        D, ins, own = s.walls(x); W, gW, L = s.inv(D, 1.)
        ids, V, G = [], [], []
        for b, B in enumerate(s.B):
            P, gP = L[b]
            near = D[b][0] <= np.min([d[0] for d in D], 0)
            Q, gQ = np.broadcast_to(I2, P.shape).copy(), 0 * gP
            for k, (p, gp) in enumerate(L):
                if k != b: Q += p; gQ += gp
            La = np.where(near[:, None, None], I2 - W @ Q, W @ P)
            gL = np.where(near[:, None, None, None], -np.einsum('pilk,plj->pijk', gW, Q) - np.einsum('pil,pljk->pijk', W, gQ), np.einsum('pilk,plj->pijk', gW, P) + np.einsum('pil,pljk->pijk', W, gP))
            y = x - B.c; r = np.stack([-y[:, 1], y[:, 0]], 1); gr = np.array([[0, -1.], [1, 0]])
            V += [La[:, :, 0], La[:, :, 1], np.einsum('pij,pj->pi', La, r)]
            G += [gL[:, :, 0], gL[:, :, 1], np.einsum('pijk,pj->pik', gL, r) + La @ gr]; ids += [('L', b, m) for m in range(3)]
        a, da = q2(x[:, 0] - i); b, db = q2(x[:, 1] - j); n = len(x)
        P = (a[:, :, None] * b[:, None]).reshape(n, 9); Px = (da[:, :, None] * b[:, None]).reshape(n, 9); Py = (a[:, :, None] * db[:, None]).reshape(n, 9)
        def add(P, Px, Py, W, gW, nm):
            gP = np.stack([Px, Py], 2)
            v = np.einsum('pf,pci->pfic', P, W); g = np.einsum('pfk,pci->pfick', gP, W) + np.einsum('pf,pcik->pfick', P, gW)
            for f in range(P.shape[1]):
                for c in (0, 1): V.append(v[:, f, c]); G.append(g[:, f, c]); ids.append(nm[f] + (c,))
        add(P, Px, Py, W, gW, [('n', 2 * i + p, 2 * j + q) for p in range(3) for q in range(3)])
        for bx in s.box:
            if not (bx['lo'][0] < i + 1 and bx['hi'][0] > i and bx['lo'][1] < j + 1 and bx['hi'][1] > j): continue
            z = (x - bx['c']) / bx['a']; f = np.maximum(1 - z * z / 4, 0); df = np.where(f > 0, -z / 2, 0) / bx['a']
            if s.share == 3: y = np.abs(z); f = np.clip(2 - y, 0, 1); df = np.where((y > 1) & (y < 2), -np.sign(z), 0) / bx['a']   # flat over the piece, kink at its edge
            B = f[:, 0] * f[:, 1]; Bx = df[:, 0] * f[:, 1]; By = f[:, 0] * df[:, 1]
            q = np.stack([B, B * z[:, 0], B * z[:, 1]], 1)
            qx = np.stack([Bx, Bx * z[:, 0] + B / bx['a'][0], Bx * z[:, 1]], 1); qy = np.stack([By, By * z[:, 0], By * z[:, 1] + B / bx['a'][1]], 1)
            Wo, gWo, _ = s.inv(D, bx['sw'], 1 + bx['sw'])
            add(q, qx, qy, Wo, gWo, [('o', bx['k'], bx['kind'], m) for m in range(3)])
        return ids, np.stack(V, 1), np.stack(G, 1), ins, own
    def drow(s):
        """the mean row left out: an uncut cell far from the bodies (they depend on each other)"""
        un = [k for k, t in s.T.items() if t['dry'] == 0]
        return max(un, key=lambda k: (min(np.hypot(*(np.array(k) + .5 - b.c)) for b in s.B), -k[0] - .01 * k[1]))
    def assemble(s, re=0., old=None, conv=0., nu=1.):
        ix = {}; I, J, KV, RI, RJ, RV = [], [], [], [], [], []; ld = []; rows = {}; s.D_ = []
        nl = 3 * len(s.B); [ix.setdefault(('L', b, m), len(ix)) for b in range(len(s.B)) for m in range(3)]; s.npt = 0
        vd = {}
        for (i, j), t in s.T.items():
            x, w = s.points(i, j, old[0] if old else None)
            if len(w) == 0: continue
            s.npt += len(w); ids, V, G, ins, own = s.vbasis(i, j, x); g = np.array([ix.setdefault(q, len(ix)) for q in ids]); n = len(g); sw = np.sqrt(w)
            Gs = (G * sw[:, None, None, None]).transpose(0, 2, 3, 1).reshape(-1, n); Vs = (V * sw[:, None, None]).transpose(0, 2, 1).reshape(-1, n)
            A = nu * Gs.T @ Gs; vd.setdefault('g', []).append(g); vd.setdefault('v', []).append(np.diag(A).copy())
            if re: A = A + re * Vs.T @ Vs
            I.append(np.repeat(g, n)); J.append(np.tile(g, n)); KV.append(A.ravel())
            if 'skip' not in t:
                q = s.pf(i, j, t, x); dv = G[:, :, 0, 0] + G[:, :, 1, 1]
                r = [rows.setdefault((i, j, m), len(rows)) for m in range(3)]
                RI.append(np.repeat(r, n)); RJ.append(np.tile(g, 3)); RV.append(((q * w[:, None]).T @ dv).ravel())
            if old:
                uo, gu = old[0].fieldv(old[1], i, j, x); f = re * uo
                if conv: f = f - .5 * conv * np.einsum('pck,pk->pc', gu, uo)
                l = np.einsum('pfc,pc,p->f', V, f, w)
                if conv: l += .5 * conv * np.einsum('pfck,pk,pc,p->f', G, uo, uo, w)
                ld.append((g, l))
        n, nr = len(ix), len(rows); s.ix, s.rw = ix, rows; cc = np.concatenate
        K = sp.csr_matrix((cc(KV), (cc(I), cc(J))), (n, n)); B = sp.csr_matrix((cc(RV), (cc(RI), cc(RJ))), (nr, n)); F = np.zeros(n)
        for g, l in ld: np.add.at(F, g, l)
        ph = {(b['k'], b['kind']): b['phi'] for b in s.box}; v = np.zeros(n); np.add.at(v, cc(vd['g']), cc(vd['v'])); ex = np.zeros(n); dead = np.zeros(n, bool); dK = K.diagonal()
        for q, k in ix.items():
            if q[0] == 'o':
                if dK[k] > 1e-40: ex[k] = (1 / ph[q[1], q[2]] - 1) * v[k]
                else: dead[k] = True
            elif q[0] == 'n' and not dK[k] > 1e-300: dead[k] = True
        s.K, s.Bm, s.F, s.ex, s.dead, s.nl = K, B, F, ex, dead, nl
        s.C = s.ties(re, nu) if s.tie else None
        return s
    def pf(s, i, j, t, x):
        """1, x, y about the wet part's middle, in its half widths"""
        c = .5 * (t['lo'] + t['hi']); a = .5 * (t['hi'] - t['lo']); z = (x - c) / a; return np.stack([np.ones(len(x)), z[:, 0], z[:, 1]], 1)
    def ties(s, re, nu):
        """pressure tie across the wet part of every lattice face with a cut cell on a side: tie x length / (nu + re length^2) x integral of [p][q]"""
        I, J, V = [], [], []; X, Wt = bo.GX, bo.GW
        for (i, j), t in s.T.items():
            for di, dj in ((1, 0), (0, 1)):
                k = (i + di, j + dj)
                if k not in s.T or not (t['dry'] > 0 or s.T[k]['dry'] > 0): continue
                iv = []
                for P in t['P']:
                    for a in range(len(P)):
                        p, q = P[a], P[(a + 1) % len(P)]; ax, v = (0, i + 1) if di else (1, j + 1)
                        if abs(p[ax] - v) < 1e-13 and abs(q[ax] - v) < 1e-13 and abs(p[1 - ax] - q[1 - ax]) > 1e-13: iv.append(sorted((p[1 - ax], q[1 - ax])))
                l = sum(b - a for a, b in iv)
                if not l > 0: continue
                be = s.tie * l / (nu + re * l * l) * (min(1., t['dry'] / (t['ar'] + t['dry']) + s.T[k]['dry'] / (s.T[k]['ar'] + s.T[k]['dry'])) if s.share else 1.)
                if s.share == 2:            # difference of the two linear pressures, mean square over the wet parts of both cells
                    M3 = np.zeros((3, 3)); o = np.array([i + .5, j + .5]); A = 0.
                    for P in t['P'] + s.T[k]['P']:
                        for m in range(1, len(P) - 1):
                            v = P[[0, m, m + 1]] - o; w = .5 * abs((v[1, 0] - v[0, 0]) * (v[2, 1] - v[0, 1]) - (v[1, 1] - v[0, 1]) * (v[2, 0] - v[0, 0])); z = .5 * (v + v[[1, 2, 0]]); q = np.stack([np.ones(3), z[:, 0], z[:, 1]], 1); M3 += w / 3 * q.T @ q; A += w
                    q0 = np.array([o, o + [1, 0], o + [0, 1]]); D = np.array([[1, 0, 0], [-1, 1, 0], [-1, 0, 1.]])      # coefficients of the rows' functions about o
                    q = np.concatenate([D @ s.pf(i, j, t, q0), -(D @ s.pf(*k, s.T[k], q0))], 1); r = [s.rw.get((i, j, m), -1) for m in range(3)] + [s.rw.get((*k, m), -1) for m in range(3)]
                    if min(r) >= 0: I.append(np.repeat(r, 6)); J.append(np.tile(r, 6)); V.append((be * l * q.T @ (M3 / A) @ q).ravel())
                    continue
                for a, b in iv:
                    y = a + (b - a) * X; x = np.stack([np.full(len(y), i + 1.), y] if di else [y, np.full(len(y), j + 1.)], 1)
                    q = np.concatenate([s.pf(i, j, t, x), -s.pf(*k, s.T[k], x)], 1); r = [s.rw.get((i, j, m), -1) for m in range(3)] + [s.rw.get((*k, m), -1) for m in range(3)]
                    if min(r) < 0: continue
                    M = be * (b - a) * (q * Wt[:, None]).T @ q; I.append(np.repeat(r, 6)); J.append(np.tile(r, 6)); V.append(M.ravel())
        nr = len(s.rw)
        return sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (nr, nr)) if V else None
    def lin(s, U, F, g=None):
        """solve the step's system: lifts given (U), load F, rows = g. Returns u, multipliers, forces"""
        n = len(s.ix); nl = s.nl; fr = np.flatnonzero(~s.dead); fr = fr[fr >= nl]; dr = s.rw[(*s.drow(), 0)]
        ro = np.array([k for q, k in s.rw.items() if k != dr]); Ke = s.K + sp.diags(s.ex)
        u = np.zeros(n); u[:nl] = U; r = (F - Ke @ u)[fr]; h = -(s.Bm @ u)[ro] + (g[ro] if g is not None else 0)
        if not hasattr(s, 'lu'):
            A = Ke[fr][:, fr]; B = s.Bm[ro][:, fr]; d = 1 / np.sqrt(A.diagonal()); B = B @ sp.diags(d); e = 1 / np.sqrt(np.maximum(np.asarray(B.multiply(B).sum(1)).ravel(), 1e-300)); B = sp.diags(e) @ B
            C = -sp.diags(e) @ s.C[ro][:, ro] @ sp.diags(e) if s.C is not None else None
            s.M_ = sp.bmat([[sp.diags(d) @ A @ sp.diags(d), B.T], [B, C]], format='csc'); s.d_, s.e_ = d, e; s.lu = sl.splu(s.M_, diag_pivot_thresh=1.)
        b = np.concatenate([r * s.d_, h * s.e_]); z = s.lu.solve(b)
        for _ in range(2): z += s.lu.solve(b - s.M_ @ z)
        s.res = np.abs(b - s.M_ @ z).max() / max(np.abs(b).max(), 1e-300)
        u[fr] = z[:len(fr)] * s.d_; lam = np.zeros(len(s.rw)); lam[ro] = z[len(fr):] * s.e_
        return u, lam, (Ke @ u + s.Bm.T @ lam - F)[:nl]
    def solve(s):
        U = np.concatenate([b.U for b in s.B]); s.u, s.lam, f = s.lin(U, s.F); s.force = f.reshape(-1, 3); return s
    def fieldv(s, u, i, j, x):
        ids, V, G, ins, own = s.vbasis(i, j, x); c = np.array([u[s.ix[q]] if q in s.ix else 0. for q in ids])
        v = np.einsum('pfc,f->pc', V, c); g = np.einsum('pfck,f->pck', G, c)
        for b, B in enumerate(s.B):
            m = own == b
            if m.any(): y = x[m] - B.c; v[m] = np.stack([B.U[0] - B.U[2] * y[:, 1], B.U[1] + B.U[2] * y[:, 0]], 1); g[m] = [[0, -B.U[2]], [B.U[2], 0]]
        return v, g
KIND = dict(P=dict(), Po=dict(own=True), T=dict(tie=.01), M=dict(wt='m'), Mo=dict(wt='m', own=True), MT=dict(wt='m', tie=.01), Q=dict(wt='q'), Qo=dict(wt='q', own=True), QT=dict(wt='q', tie=.01), QS=dict(wt='q', tie=.01, share=1), Qk=dict(wt='q', own=True, share=3), QV=dict(wt='q', tie=.01, share=2), TV=dict(tie=.01, share=2), TS=dict(tie=.01, share=1), I=dict(wt='i'), Io=dict(wt='i', own=True))
def make(N, bodies, form): return SForm(N, N, bodies, **KIND[form])
