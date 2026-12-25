"""Slab with a true 2 x 2 x 2 change of level over a thin layer (the thin row itself is halved in the plane only).  Leaf space inside the
uniform fine slab: fine functions inside the fine part + lattice functions with these taken out.  Two solver levels, stars and chains."""
import numpy as np, scipy.linalg as sla, scipy.sparse as sp, sys, time
from lay3 import Slab
from lay import lag, ber
from grad3 import null_count, Graded, mask
np.set_printoptions(linewidth=220, precision=3)
class G4:
    def __init__(g, M, e, top=False, zs=((1.0, 1.0), (0.65, 0.65)), fine_e=False):
        nc = M.shape[0]; m = 4 * nc; g.nc, g.m = nc, m; crow = [(e,)] + [tuple(z) for z in zs]; g.crow_ = crow; KZ = len(crow); g.KZ = KZ; lens = [x for c in crow for x in c]; R = len(lens); nz = 2 * R + 1; nZ = 2 * KZ + 1
        rk = [k for k, c in enumerate(crow) for _ in c]; g.rows_of = {k: [r for r in range(R) if rk[r] == k] for k in range(KZ)}
        s = Slab.__new__(Slab); s.n = 2 * nc; s.lens = lens; s.R = R; s.m = m; s.nz = nz; s.N = m * m * nz * 3; s.d0 = [sum(lens[:r]) for r in range(R)]; s.d1 = [sum(lens[r + 1:]) for r in range(R)]
        I, J, V, BI, BJ, BV = [], [], [], [], [], []; k = 0; fr = {}
        for r in range(R):
            Ke, Be = s.elem(r)
            for i in range(s.n):
                for j in range(s.n):
                    d = s.dofs(r, i, j); I.append(np.repeat(d, 81)); J.append(np.tile(d, 81)); V.append(Ke.ravel()); BI.append(np.repeat(np.arange(k, k + 4), 81)); BJ.append(np.tile(d, 4)); BV.append(Be.ravel()); fr[(r, i, j)] = k; k += 4
        cc = np.concatenate; K = sp.csr_matrix((cc(V), (cc(I), cc(J))), (s.N, s.N)); B = sp.csr_matrix((cc(BV), (cc(BI), cc(BJ))), (k, s.N))
        T1 = np.zeros((m, 2 * nc))
        for c in range(nc):
            for a in range(5): T1[(4 * c + a) % m, [2 * c, 2 * c + 1, (2 * c + 2) % (2 * nc)]] = lag(a / 4)[0]
        Ez = np.zeros((nz, nZ))
        for k in range(KZ):
            L = sum(crow[k]); off = 0.0
            for r in g.rows_of[k]:
                a, b = off / L, lens[r] / L; off += lens[r]; v0, vm, v1 = ber(a)[0], ber(a + b / 2)[0], ber(a + b)[0]
                Ez[2 * r, 2 * k:2 * k + 3] = v0; Ez[2 * r + 2, 2 * k:2 * k + 3] = v1; Ez[2 * r + 1, 2 * k:2 * k + 3] = 2 * vm - (v0 + v1) / 2
        T3 = np.kron(np.kron(T1, T1), Ez); ncf = T3.shape[1]
        fcells = [(r, i, j) for r in range(R) for i in range(2 * nc) for j in range(2 * nc)]; ccells = [(k, i, j) for k in range(KZ) for i in range(nc) for j in range(nc)]
        ref = {(k, i, j) for (k, i, j) in ccells if M[i, j] and (k < 2 or top)}
        def inc(cells, n2, nzz):
            A = np.zeros((len(cells), n2 * n2 * nzz), bool)
            for q, (r, i, j) in enumerate(cells):
                for a in range(3):
                    for b in range(3): p = ((2 * i + a) % n2 * n2 + (2 * j + b) % n2) * nzz; A[q, p + 2 * r:p + 2 * r + 3] = True
            return A
        Af = inc(fcells, m, nz); Ac = inc(ccells, 2 * nc, nZ); isref = np.array([(rk[r], i // 2, j // 2) in ref for r, i, j in fcells]); cref = np.array([c in ref for c in ccells])
        F = np.nonzero(~Af[~isref].any(0))[0]; keep = np.nonzero(Ac[~cref].any(0))[0]
        Tc = T3[:, keep].copy(); Tc[F] = 0; Pf = np.zeros((T3.shape[0], len(F))); Pf[F, range(len(F))] = 1; P1 = np.hstack([Pf, Tc]); nl = P1.shape[1]
        E1 = np.vstack([T3[F], (np.arange(ncf)[None, :] == keep[:, None]).astype(float)]); assert abs(P1 @ E1 - T3).max() < 1e-12
        P0 = sp.kron(sp.csr_matrix(P1), sp.eye(3)).tocsr(); K = (P0.T @ K @ P0).toarray(); B = (B @ P0)
        g.leaves = []; rows = []; parts = []
        for q, c in enumerate(fcells):
            if isref[q]: g.leaves.append(('f',) + c); rows.append(B[4 * q:4 * q + 4].toarray()); parts.append([q])
        for k, i, j in ccells:
            if (k, i, j) in ref: continue
            A = 0; L = sum(crow[k]); off = 0.0; pp = []
            for r in g.rows_of[k]:
                for a in (0, 1):
                    for b in (0, 1):
                        q = fr[(r, 2 * i + a, 2 * j + b)]; b4 = B[q:q + 4].toarray(); l = lens[r] / L; A = A + np.array([b4[0], b4[1] + (a - .5) * b4[0], b4[2] + (b - .5) * b4[0], l * b4[3] + (off + l / 2 - .5) * b4[0]]); pp.append(q // 4)
                off += lens[r] / L
            g.leaves.append(('c', k, i, j)); rows.append(A); parts.append(pp)
        B = np.vstack(rows); S = 1 / np.sqrt(np.diag(K)); g.K = K * S[:, None] * S; B = B * S; g.rho = 1 / np.linalg.norm(B, axis=1); g.B = B * g.rho[:, None]; g.S = S; g.N = len(S); g.Ks = sp.csr_matrix(g.K)
        nzP = P1 != 0; fin = (Af.astype(np.int32) @ nzP.astype(np.int32)) > 0; Lt = np.array([fin[p].any(0) for p in parts]); sup0 = [frozenset(np.nonzero(Lt[:, f])[0]) for f in range(nl) for _ in range(3)]
        fid = {f: q for q, f in enumerate(F)}; kid = {f: len(F) + q for q, f in enumerate(keep)}
        g.idf = lambda x, y, z: fid.get(((x % m) * m + y % m) * nz + z); g.idk = lambda x, y, z: kid.get(((x % (2 * nc)) * 2 * nc + y % (2 * nc)) * nZ + z); g.idc = lambda x, y, z: ((x % (2 * nc)) * 2 * nc + y % (2 * nc)) * nZ + z
        L0 = dict(Phi=None, G=g.B, rc=np.repeat(np.arange(len(g.leaves)), 4), sup=sup0, cells=g.leaves, four=[True] * len(g.leaves), nrm=1 / S); g.L0 = L0
        lid = {c: q for q, c in enumerate(g.leaves)}; Phi = np.kron(E1, np.eye(3)) / S[:, None]; cells = []; Gr = []; rc = []; four = []; cmap = {}; g.weak = 9.; inner = []
        for c in ccells:
            if c not in ref: q = lid[('c',) + c]; cmap[c] = len(cells); Gr.append((4 * q, None)); rc += [len(cells)] * 4; cells.append(('c',) + c); four.append(True)
        for (i, j) in sorted({(i, j) for _, i, j in ref}):
            for grp in [[0, 1]] + ([[k] for k in range(2, KZ)] if top else []):
                ls = [lid[('f', r, 2 * i + a, 2 * j + b)] for k in grp for r in g.rows_of[k] for a in (0, 1) for b in (0, 1)]; sl = set(ls)
                C = np.array([f for f in range(g.N) if sup0[f] <= sl]); Rw = np.array([4 * l + a for l in ls for a in range(4)]); t = np.zeros(len(Rw)); t[0::4] = 1 / g.rho[Rw[0::4]]; t /= np.linalg.norm(t); Q = np.linalg.svd(t[None])[2][1:]
                Lk = np.linalg.cholesky(g.K[np.ix_(C, C)]); Mr = sla.solve_triangular(Lk, (Q @ g.B[np.ix_(Rw, C)]).T, lower=True).T; U, sm, Vm = np.linalg.svd(Mr, full_matrices=False); g.weak = min(g.weak, sm[-1])
                Phi[C] -= sla.solve_triangular(Lk.T, Vm.T / sm, lower=False) @ (U.T @ (Q @ (g.B[Rw] @ Phi)))
                for k in grp: cmap[(k, i, j)] = len(cells)
                Gr.append((Rw, t)); rc.append(len(cells)); cells.append(('b', grp[0], i, j)); four.append(False)
        sc = [frozenset(cmap[ccells[q]] for q in np.nonzero(Ac[:, f])[0]) for f in range(ncf) for _ in range(3)]; ok = np.array([not (len(x) == 1 and not four[next(iter(x))]) for x in sc])
        nrm = np.sqrt(np.maximum(np.einsum('ij,ij->j', Phi, g.Ks @ Phi), 1e-300)); Phi = Phi / nrm; Phi[:, ~ok] = 0; Phi[abs(Phi) < 1e-15] = 0
        G = np.vstack([(g.B[a:a + 4] @ Phi) if t is None else (t @ (g.B[a] @ Phi))[None] for a, t in Gr])
        g.L1 = dict(Phi=Phi, G=G, rc=np.array(rc), sup=[x if k else None for x, k in zip(sc, ok)], cells=cells, four=four, nrm=nrm); g.M = M; g.ref = ref
    tolv = Graded.tolv; stars = Graded.stars; basis = Graded.basis; spectrum = Graded.spectrum
    def chains(g, kind, lev):
        """stations on the layer's plane; lev 0: fine edges inside the fine part; lev 1: lattice edges ('E') or vertices ('V')"""
        L = g.L1 if lev else g.L0; n = g.nc if lev else 2 * g.nc; idn = g.idc if lev else g.idf; out = []; g.crow = 0.0
        H = (lambda o: g.K[np.ix_(o, o)]) if lev == 0 else (lambda o: L['Phi'][:, o].T @ (g.Ks @ L['Phi'][:, o]))
        for ax in (0, 1):
            for j in range(n):
                st = []
                for i in range(n):
                    w = (-.25, 1, -.25); P = (lambda a, c: (a, c)) if ax == 0 else (lambda a, c: (c, a))
                    t = {P(2 * i, 2 * j + 1): 1.0} if kind == 'E' else {P(2 * i + a - 1, 2 * j + b - 1): w[a] * w[b] for a in range(3) for b in range(3)}
                    if lev == 0 and any(idn(x, y, 2) is None for x, y in t): continue
                    v = np.zeros(len(L['sup']))
                    for (x, y), a in t.items():
                        q = idn(x, y, 2) * 3 + 2
                        if L['sup'][q]: v[q] += a * L['nrm'][q]
                    cs = sorted(set().union(*[L['sup'][q] for q in np.nonzero(v)[0]]))
                    for pas in (0, 1):
                        for c in cs:
                            if not L['four'][c]: continue
                            ty, r, a, b = L['cells'][c]; rw = np.nonzero(L['rc'] == c)[0]
                            if (ty == 'c') != bool(lev): bad = True; continue
                            if pas == 0 and r == 1: q = idn(2 * a + 1, 2 * b + 1, 2) * 3 + 2; v[q] -= (L['G'][rw[0]] @ v) / L['G'][rw[0], q]
                            if pas == 1:
                                o = [idn(2 * a + 1, 2 * b + 1, z) * 3 + d for z in [2 * r + 1] + ([0] if r == 0 else []) for d in range(3)]
                                A = L['G'][np.ix_(rw[1:], o)]; X = np.linalg.solve(H(o), A.T); v[o] -= X @ np.linalg.solve(A @ X, L['G'][rw[1:]] @ v)
                    g.crow = max(g.crow, abs(L['G'] @ v).max() / np.linalg.norm(v)); st.append(v)
                if st: V = np.array(st).T; C = np.nonzero(abs(V).sum(1))[0]; V = V[C]; h = V.T @ H(C) @ V; w, q = np.linalg.eigh((h + h.T) / 2); ok = w > 1e-13 * w[-1]; out.append(g.tolv(L, C, V @ (q[:, ok] / np.sqrt(w[ok]))))
        return out
if __name__ == '__main__':
    for nm in sys.argv[1].split(','):
        for top in ((False, True) if 'top' in sys.argv else (False,)):
            for e in (0.5, 1e-3, 1e-5):
                t0 = time.time(); g = G4(mask(nm) if nm != 'coarse' else np.zeros((4, 4), bool), e, top); g.basis(); s0 = g.stars(g.L0); a = (g.gap, g.over); s1 = g.stars(g.L1); b = (g.gap, g.over); e0 = g.chains('E', 0); c0 = g.crow; e1 = g.chains('E', 1); c1 = g.crow; v1 = g.chains('V', 1); c2 = g.crow
                print('%s top %s e %.0e: unknowns %d kernel %d global gap %.0e/%.0e; stars %d + %d (gaps %.0e/%.0e %.0e/%.0e) chains %d + %d + %d rows %.0e %.0e %.0e' % (nm, top, e, g.N, g.V.shape[1], *g.rgap, len(s0), len(s1), *a, *b, len(e0), len(e1), len(v1), c0, c1, c2), flush=True)
                for k, P in (('S', s0 + s1), ('SE', s0 + e0 + s1 + e1), ('SEV', s0 + e0 + s1 + e1 + v1)):
                    ev, q = g.spectrum(P); nz = ev[ev > 1e-9]; print('   %-4s zeros %d under 0.05: %d under 0.15: %d lowest %s' % (k, (ev < 1e-9).sum(), (nz < .05).sum(), (nz < .15).sum(), nz[:10]), flush=True)
                print('   %.0f s' % (time.time() - t0), flush=True)
