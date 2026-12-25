"""Slab with in-plane change of level: leaves 2 x 2 or 1 x 1 fine cells in the plane, same rows in z.  Leaf space = Q2 with
hanging nodes, obtained exactly from the uniform fine slab.  Two solver levels, star patches and chains on both."""
import numpy as np, scipy.linalg as sla, scipy.sparse as sp, sys, time
from lay3 import Slab
from lay import lag
np.set_printoptions(linewidth=220, precision=3)
def null_count(B, rk):
    U, s, Vt = np.linalg.svd(B); return Vt[rk:].T, s[rk - 1] / s[0], (s[rk] / s[0] if len(s) > rk else 0.0)
class Graded:
    def __init__(g, mask, lens, big=True, emin=False, own_all=False):
        g.mask = mask; g.nc = nc = mask.shape[0]; g.R = R = len(lens); g.m = m = 4 * nc; g.nz = 2 * R + 1; q = g.nz * 3; g.q = q
        s = Slab.__new__(Slab); s.n = 2 * nc; s.lens = list(lens); s.R = R; s.m = m; s.nz = g.nz; s.N = m * m * q
        s.d0 = [sum(lens[:r]) for r in range(R)]; s.d1 = [sum(lens[r + 1:]) for r in range(R)]
        I, J, V = [], [], []; BI, BJ, BV = [], [], []; k = 0; fr = {}
        for r in range(R):
            Ke, Be = s.elem(r)
            for i in range(s.n):
                for j in range(s.n):
                    d = s.dofs(r, i, j); I.append(np.repeat(d, 81)); J.append(np.tile(d, 81)); V.append(Ke.ravel())
                    BI.append(np.repeat(np.arange(k, k + 4), 81)); BJ.append(np.tile(d, 4)); BV.append(Be.ravel()); fr[(r, i, j)] = k; k += 4
        K = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (s.N, s.N)); B = sp.csr_matrix((np.concatenate(BV), (np.concatenate(BI), np.concatenate(BJ))), (k, s.N))
        # coarse in-plane space on the fine nodes, and the graded one
        T1 = np.zeros((m, 2 * nc))
        for c in range(nc):
            for a in range(4 + 1): T1[(4 * c + a) % m, [(2 * c) % (2 * nc), 2 * c + 1, (2 * c + 2) % (2 * nc)]] = lag(a / 4)[0]
        Tc = np.kron(T1, T1); g.cnode = [(2 * a, 2 * b) for a in range(2 * nc) for b in range(2 * nc)]
        near = lambda x, y: {((x + a) // 4 % nc, (y + b) // 4 % nc) for a in (-1, 0) for b in (-1, 0)}
        fine_ok = lambda x, y: all(mask[c] for c in near(x, y))
        cols = []; g.node = []
        for x in range(m):
            for y in range(m):
                on = x % 2 == 0 and y % 2 == 0
                if fine_ok(x, y): v = np.zeros(m * m); v[x * m + y] = 1; cols.append(v); g.node.append((x, y))
                elif on: cols.append(None); g.node.append((x, y))
        # graded function at a coarse node outside: the coarse function minus fine nodes' own functions (nodal basis)
        fi = [k for k, v in enumerate(cols) if v is not None]; fn = [g.node[k][0] * m + g.node[k][1] for k in fi]
        cid = {p: k for k, p in enumerate(g.cnode)}
        for k, v in enumerate(cols):
            if v is None: v = Tc[:, cid[g.node[k]]].copy(); v[fn] = 0; cols[k] = v
        T = np.array(cols).T; g.nid = {p: k for k, p in enumerate(g.node)}
        P0 = sp.kron(sp.csr_matrix(T), sp.eye(q)).tocsr(); K = (P0.T @ K @ P0).toarray(); B = B @ P0
        E = np.array([Tc[x * m + y] for x, y in g.node]); assert abs(T @ E - Tc).max() < 1e-12
        # leaves and rows
        g.leaves = []; rows = []; ro = []
        for r in range(R):
            for i in range(nc):
                for j in range(nc):
                    if mask[i, j]:
                        for a in (0, 1):
                            for b in (0, 1): ro.append(len(g.leaves)); k = fr[(r, 2 * i + a, 2 * j + b)]; g.leaves.append((r, 'f', 2 * i + a, 2 * j + b)); rows.append(B[k:k + 4].toarray())
                    else:
                        A = 0
                        for a in (0, 1):
                            for b in (0, 1):
                                k = fr[(r, 2 * i + a, 2 * j + b)]; b4 = B[k:k + 4].toarray(); A = A + np.array([b4[0], b4[1] + (a - .5) * b4[0], b4[2] + (b - .5) * b4[0], b4[3]])
                        g.leaves.append((r, 'c', i, j)); rows.append(A)
        B = np.vstack(rows); S = 1 / np.sqrt(np.diag(K)); g.K = K * S[:, None] * S; B = B * S; g.rho = 1 / np.linalg.norm(B, axis=1); g.B = B * g.rho[:, None]; g.S = S
        g.N = len(S); g.Ks = sp.csr_matrix(g.K)
        A = np.abs(g.B).reshape(len(g.leaves), 4, -1).max(1) > 1e-13
        # supports by geometry: leaf touches function if its node patch does
        g.sup = g.supports([(x, y) for x, y in g.node], T, g.leaves)
        L0 = dict(Phi=None, G=g.B, rc=np.repeat(np.arange(len(g.leaves)), 4), sup=g.sup, cells=g.leaves, nodes=g.nid, four=[True] * len(g.leaves)); g.L0 = L0
        # coarse level
        groups = [[0, 1]] + [[r] for r in range(2, R)] if big else [[r] for r in range(R)]
        if big == 'two': groups = [[0, 1]] + [[r] for r in range(2, R - 2)] + [[R - 2, R - 1]]
        Phi = np.kron(E, np.eye(q)) / S[:, None]
        cells = []; Gr = []; rc = []; four = []; merged = {}; lid = {c: k for k, c in enumerate(g.leaves)}; g.weak = 1e9
        for i in range(nc):
            for j in range(nc):
                if not mask[i, j]:
                    for r in range(R): k = lid[(r, 'c', i, j)]; Gr.append((4 * k, None)); rc += [len(cells)] * 4; cells.append((r, 'c', i, j)); four.append(True)
                    continue
                for grp in groups:
                    ls = [lid[(r, 'f', 2 * i + a, 2 * j + b)] for r in grp for a in (0, 1) for b in (0, 1)]; sl = set(ls)
                    C = np.array([f for f in range(g.N) if g.sup[f] <= sl]); Rw = np.array([4 * l + a for l in ls for a in range(4)])
                    t = np.zeros(len(Rw)); t[0::4] = 1 / g.rho[Rw[0::4]]; t /= np.linalg.norm(t); Qm = np.linalg.svd(t[None])[2][1:]
                    Lk = np.linalg.cholesky(g.K[np.ix_(C, C)]); Mr = sla.solve_triangular(Lk, (Qm @ g.B[np.ix_(Rw, C)]).T, lower=True).T
                    U, sm, Vm = np.linalg.svd(Mr, full_matrices=False); g.weak = min(g.weak, sm[-1])
                    Phi[C] -= sla.solve_triangular(Lk.T, Vm.T / sm, lower=False) @ (U.T @ (Qm @ (g.B[Rw] @ Phi)))
                    if emin:
                        Y, _, _ = null_count(g.B[np.ix_(Rw, C)], len(Rw) - 1); L = np.linalg.cholesky(Y.T @ g.K[np.ix_(C, C)] @ Y); Y = sla.solve_triangular(L, Y.T, lower=True).T
                        Phi[C] -= Y @ (Y.T @ (g.K[C] @ Phi))
                    for r in grp: merged[(r, i, j)] = len(cells)
                    Gr.append((Rw, t)); rc.append(len(cells)); cells.append((grp[0], 'b', i, j)); four.append(False)
        cl = [(r, 'c', i, j) for r in range(R) for i in range(nc) for j in range(nc)]; sc = g.supports(g.cnode, Tc, cl)
        cc = {(c[0], c[2], c[3]): k for k, c in enumerate(cells) if c[1] == 'c'}; mp = lambda k: (lambda c: merged[(c[0], c[2], c[3])] if mask[c[2], c[3]] else cc[(c[0], c[2], c[3])])(cl[k])
        sc = [frozenset(mp(k) for k in s_) for s_ in sc]
        keep = np.array([not (len(s_) == 1 and not four[next(iter(s_))]) for s_ in sc]); nrm = np.sqrt(np.maximum(np.einsum('ij,ij->j', Phi, g.Ks @ Phi), 1e-300))
        Phi = Phi / nrm; Phi[:, ~keep] = 0; Phi[abs(Phi) < 1e-15] = 0; g.cnrm = nrm
        G = np.vstack([(g.B[a:a + 4] @ Phi) if t is None else (t @ (g.B[a] @ Phi))[None] for a, t in Gr])
        g.L1 = dict(Phi=Phi, G=G, rc=np.array(rc), sup=[s_ if k else None for s_, k in zip(sc, keep)], cells=cells, nodes=cid, four=four, nrm=nrm)
        g.L0['nrm'] = 1 / S
    def supports(g, nodes, T, leaves):
        """leaves (of the given list) on which the in-plane function is not zero, times the rows of the z function"""
        m = g.m; W = [T[:, k].reshape(m, m) != 0 for k in range(T.shape[1])]; out = []; pos = {c: k for k, c in enumerate(leaves)}
        shapes = {(c[1], c[2], c[3]) for c in leaves}; ps = []
        for w in W:
            f = set()
            for (a, i, j) in shapes:
                h = 4 if a == 'c' else 2; ix = [(h * i + t) % m for t in range(h + 1)]; iy = [(h * j + t) % m for t in range(h + 1)]
                if w[np.ix_(ix, iy)].any(): f.add((a, i, j))
            ps.append(f)
        for f in ps:
            for gz in range(g.nz):
                rs = [r for r in ((gz // 2,) if gz % 2 else (gz // 2 - 1, gz // 2)) if 0 <= r < g.R]
                s = frozenset(pos[(r,) + c] for r in rs for c in f); out += [s] * 3
        return out
    def tolv(g, L, C, Y):
        if L['Phi'] is None: return C, Y
        V = L['Phi'][:, C] @ Y; I = np.nonzero(np.abs(V).max(1) > 1e-14)[0]; return I, V[I]
    def stars(g, L):
        S = {s for s in L['sup'] if s}; mx = [s for s in S if not any(s < t for t in S)]; out = []; g.gap = 1.0; g.over = 0
        Kl = g.K if L['Phi'] is None else L['Phi'].T @ (g.Ks @ L['Phi'])
        for s in mx:
            C = np.array([k for k, t in enumerate(L['sup']) if t and t <= s]); Rw = np.nonzero(np.isin(L['rc'], list(s)))[0]
            Y, a, b = null_count(L['G'][np.ix_(Rw, C)], len(Rw) - 1); g.gap = min(g.gap, a); g.over = max(g.over, b)
            H = Y.T @ Kl[np.ix_(C, C)] @ Y; w, q = np.linalg.eigh((H + H.T) / 2); ok = w > 1e-11 * w[-1]; out.append(g.tolv(L, C, Y @ (q[:, ok] / np.sqrt(w[ok]))))
        return out
    def station(g, L, H, terms, r):
        """coefficients of one station: terms = {(x, y): value} normal values on the plane under row r; then, a leaf with four rows: face centre so
        that the mean row of the leaf above is met (sides carry no flux), then the leaf's own functions for its three other rows"""
        q = g.q; n = len(L['sup']); v = np.zeros(n); f = lambda p, gz, c: L['nodes'][p] * q + 3 * gz + c
        m = g.m
        for (x, y), a in terms.items():
            p = (x % m, y % m)
            if p in L['nodes'] and L['sup'][f(p, 2 * r, 2)]: v[f(p, 2 * r, 2)] += a * L['nrm'][f(p, 2 * r, 2)]
        cs = sorted(set().union(*[L['sup'][k] for k in np.nonzero(v)[0]])) if v.any() else []
        for pas in (0, 1):
            for c in cs:
                if not L['four'][c]:                           # a merged block: only its mean row, where its lower face lies on the plane
                    rr, a, i, j = L['cells'][c]; k = f(((4 * i + 2) % m, (4 * j + 2) % m), 2 * r, 2); rw = np.nonzero(L['rc'] == c)[0]
                    if pas == 0 and rr == r and L['sup'][k]: v[k] -= (L['G'][rw[0]] @ v) / L['G'][rw[0], k]
                    continue
                rr, a, i, j = L['cells'][c]; h = 4 if a == 'c' else 2; ctr = (h * i + h // 2, h * j + h // 2); rw = np.nonzero(L['rc'] == c)[0]
                if pas == 0 and rr == r:
                    k = f(ctr, 2 * r, 2); v[k] -= (L['G'][rw[0]] @ v) / L['G'][rw[0], k]
                if pas == 1:
                    own = [f(ctr, z, d) for z in [2 * rr + 1] + ([0] if rr == 0 else []) + ([2 * g.R] if rr == g.R - 1 else []) for d in range(3)]
                    A = L['G'][np.ix_(rw[1:], own)]; Ko = H(own); X = np.linalg.solve(Ko, A.T); v[own] -= X @ np.linalg.solve(A @ X, L['G'][rw[1:]] @ v)
        return v
    def chains(g, L, kind, lev):
        """kind 'E': edge-middle stations; 'V': vertex stations. Chained along each in-plane axis on every plane between rows."""
        h = 2 if lev == 0 else 4; m = g.m; n = m // h; out = []; g.crow = 0.0
        Kl = (lambda o: g.K[np.ix_(o, o)]) if L['Phi'] is None else (lambda o: L['Phi'][:, o].T @ (g.Ks @ L['Phi'][:, o]))
        for r in range(1, g.R):
            for ax in (0, 1):
                for j in range(n):
                    st = []
                    for i in range(n):
                        P = (lambda a, c: (a, c)) if ax == 0 else (lambda a, c: (c, a))
                        if kind == 'E': t = {P(h * i, h * j + h // 2): 1.0}; key = P(h * i, h * j + h // 2)
                        else:
                            w = (-.25, 1, -.25); t = {P(h * i + (a - 1) * h // 2, h * j + (b - 1) * h // 2): w[a] * w[b] for a in range(3) for b in range(3)}; key = P(h * i, h * j)
                        key = (key[0] % m, key[1] % m)
                        if lev == 0:                               # a fine station only where all faces beside it are fine
                            if not all(g.mask[c] for c in {((key[0] + a) // 4 % g.nc, (key[1] + b) // 4 % g.nc) for a in (-1, 0) for b in (-1, 0)}): continue
                        v = g.station(L, Kl, t, r)
                        if v.any(): g.crow = max(g.crow, abs(L['G'] @ v).max() / np.linalg.norm(v)); st.append(v)
                    if st:
                        V = np.array(st).T; C = np.nonzero(np.abs(V).sum(1))[0]; V = V[C]; H = V.T @ Kl(C) @ V; w, q = np.linalg.eigh((H + H.T) / 2); ok = w > 1e-13 * w[-1]
                        out.append(g.tolv(L, C, V @ (q[:, ok] / np.sqrt(w[ok]))))
        return out
    def basis(g):
        Q, R_, p = sla.qr(g.B.T, pivoting=True); d = abs(np.diag(R_)); rk = g.B.shape[0] - 1; g.rgap = (d[rk - 1], d[rk]); Z = Q[:, rk:]
        L = np.linalg.cholesky(Z.T @ (g.Ks @ Z)); g.V = sla.solve_triangular(L, Z.T, lower=True).T; g.KV = g.Ks @ g.V
    def spectrum(g, pat):
        x = np.zeros_like(g.KV); r = g.KV.copy()                         # residual kept up to date
        for C, Y in pat + pat[::-1]:
            d = Y @ (Y.T @ r[C]); x[C] += d; r -= g.Ks[:, C] @ d
        M = g.KV.T @ x; ev, q = np.linalg.eigh((M + M.T) / 2); return ev, q
def trace_of(g, x):
    """normal values on the plane z = first line at coarse nodes, for a leaf vector x"""
    f = np.full((2 * g.nc, 2 * g.nc), np.nan); s = (x * g.S).reshape(len(g.node), g.nz, 3)[:, 2, 2]; s = s / abs(s).max()
    for (a, b), k in g.nid.items():
        if a % 2 == 0 and b % 2 == 0: f[a // 2, b // 2] = s[k]
    return f
MASK = dict(coarse=[], strip=[(i, j) for i in (1, 2) for j in range(4)], box=[(i, j) for i in (1, 2) for j in (1, 2)], L=[(1, 1), (1, 2), (2, 1)], one=[(1, 1)])
def mask(name):
    if name.startswith('box5'): M = np.zeros((5, 5), bool); M[1:4, 1:4] = True; return M
    if name == 'box6': M = np.zeros((6, 6), bool); M[1:5, 1:5] = True; return M
    if name == 'box66': M = np.zeros((6, 6), bool); M[2:4, 2:4] = True; return M
    if name.startswith('strip5'): M = np.zeros((5, 4), bool); raise ValueError
    M = np.zeros((4, 4), bool)
    for c in MASK[name]: M[c] = True
    return M
def report(name, es=(1e-3, 1e-5), big=True, emin=False, lens=lambda e: [e, 1.0, 0.63], show=False, sets=('S', 'SE', 'SEV')):
    res = {}
    for e in es:
        t0 = time.time(); g = Graded(mask(name), lens(e), big, emin); g.basis()
        s0 = g.stars(g.L0); ga = (g.gap, g.over); s1 = g.stars(g.L1); gb = (g.gap, g.over); e0 = g.chains(g.L0, 'E', 0); c0 = g.crow; e1 = g.chains(g.L1, 'E', 1); c1 = g.crow; v1 = g.chains(g.L1, 'V', 1); c2 = g.crow; v0 = g.chains(g.L0, 'V', 0)
        print('%s big %s emin %s e %.0e: unknowns %d kernel %d; stars %d + %d (rank gaps %.0e/%.0e, %.0e/%.0e) chains %d + %d + %d; rows of chain functions %.0e %.0e %.0e; restoring weakest %.1e; %.0f s' % (name, big, emin, e, g.N, g.V.shape[1], len(s0), len(s1), *ga, *gb, len(e0), len(e1), len(v1), c0, c1, c2, g.weak, time.time() - t0), flush=True)
        P = {'leaf stars': s0, 'S': s0 + s1, 'SE': s0 + e0 + s1 + e1, 'SE leaf only': s0 + e0 + s1, 'SEV': s0 + e0 + s1 + e1 + v1, 'SEVV': s0 + e0 + v0 + s1 + e1 + v1}
        for k in sets:
            ev, q = g.spectrum(P[k]); res[(k, e)] = ev; nz = ev[ev > 1e-9]
            print('   %-13s zeros %d, under 0.05: %d, under 0.15: %d, lowest %s' % (k, (ev < 1e-9).sum(), (nz < 0.05).sum(), (nz < 0.15).sum(), nz[:10]), flush=True)
            if show and e == es[-1] and k != 'S':
                for a in np.nonzero((ev > 1e-9) & (ev < 0.15))[0][:3]: print('     pattern of value %.2e, normal value at coarse nodes and middles (rows = x)\n%s' % (ev[a], trace_of(g, g.V @ q[:, a])), flush=True)
    return res
if __name__ == '__main__' and sys.argv[2] == 'long': report(sys.argv[1], es=(0.5, 1e-5)); sys.exit()
if __name__ == '__main__':
    for nm in sys.argv[1].split(','):
        for b in sys.argv[2].split(','): report(nm, big={'big': True, 'one': False, 'two': 'two'}[b], emin='emin' in sys.argv, show=True, es=(0.5, 1e-3, 1e-5), lens=(lambda e: [e, 1.0, 1.0, e]) if b == 'two' else (lambda e: [e, 1.0, 0.63]))
