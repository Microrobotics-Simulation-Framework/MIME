"""Steps of the conjugate gradient method for a weighted vector-potential set in a box room, 2-D or 3-D, for choices of coarse levels."""
import numpy as np, scipy.sparse as sp, itertools, sys, json, time, resource
import sm
from math import comb

class Fun:
    """function set. F: flat-topped weights x polynomials of total degree p. C: matched splines (degree p - 1 along the
    component, p across). E: splines of degree p for every component. in_=1: only splines that lie inside the room, no wall weight"""
    def __init__(s, d, kind, p, n, in_=0):
        s.d, s.kind, s.p, s.n, s.in_ = d, kind, p, n, in_; s.P = sm.polys(d, p) if kind == 'F' else [(0,) * d]; s.nb = d * len(s.P)
    def deg(s, k, j): return s.p - (s.kind == 'C' and k == j)
    def eval(s, X, c):
        """cells and per component arrays v (cell, poly, N), g (.., d), H (.., d, d)"""
        d, p, N = s.d, s.p, len(X)
        if s.kind == 'F':
            cs = [[i for i in range(int(np.floor(c[k] - .75)), int(np.ceil(c[k] + .75)) + 1) if abs(c[k] - i) < .75] for k in range(d)]
            tab = {}
            for k in range(d):
                for i in cs[k]:
                    t = X[:, k] - i; b = sm.bump(t)
                    for a in range(p + 1):
                        q0 = t**a; q1 = a * t**max(a - 1, 0); q2 = a * (a - 1) * t**max(a - 2, 0)
                        tab[k, i, a] = (b[0] * q0, b[1] * q0 + b[0] * q1, b[2] * q0 + 2 * b[1] * q1 + b[0] * q2)
            C = list(itertools.product(*cs)); T = [[tab[k, q[k], e[k]] for k in range(d)] for q in C for e in s.P]
            r = tens(T, N, d); r = [x.reshape((len(C), len(s.P)) + x.shape[1:]) for x in r]; return C, [r] * d
        lo = [int(np.floor(c[k])) - p for k in range(d)]; C = list(itertools.product(*[range(l, l + p + 1) for l in lo])); out = []
        for k in range(d):
            tab = {}
            for j in range(d):
                q = s.deg(k, j)
                for i in range(lo[j], lo[j] + p + 1):
                    ok = i + q + 1 > c[j] and (not s.in_ or (i >= 0 and i + q + 1 <= s.n))
                    b = sm.bsp(X[:, j] - i - (q + 1) / 2, q); tab[j, i] = b if ok else [0 * z for z in b]
            r = tens([[tab[j, q[j]] for j in range(d)] for q in C], N, d); out.append([x[:, None] for x in r])
        return C, out

def tens(T, N, d):
    a = np.array(T)  # nf, d, 3, N
    v = np.prod(a[:, :, 0], 1); g = np.empty(v.shape + (d,)); H = np.empty(v.shape + (d, d))
    for i in range(d):
        g[..., i] = np.prod([a[:, k, int(k == i)] for k in range(d)], 0)
        for j in range(i, d): H[..., i, j] = H[..., j, i] = np.prod([a[:, k, int(k == i) + int(k == j)] for k in range(d)], 0)
    return v, g, H

def assemble(R, F, m, film=False, fac=None):
    d, nb = R.d, F.nb; ix = {}; bl = {}; rhs = []; Fl = sm.loads(d, R.n, R.o); npol = len(F.P); one = np.ones
    for X, w, c in sm.boxes(R, 'F' if F.kind == 'F' else 'K', m):
        N = len(X); sw = np.sqrt(w); C, E = F.eval(X, c); W = R.W(X); W2 = sm.jmul(W, W); nr = 2 if d == 2 else 3
        Z = np.zeros((len(C), nb, N, nr)); Ux = np.zeros((len(C), nb, N, 1 if d == 2 else 3))
        for k in range(d):
            v, g, H = E[k]
            x = np.einsum('cpni,nj->cpnij', g, W2[1]); f2 = H * W2[0][:, None, None] + x + x.swapaxes(-1, -2) + v[..., None, None] * W2[2]
            f1 = g * W2[0][:, None] + v[..., None] * W2[1]; sl = slice(k * npol, (k + 1) * npol)
            if d == 2: q = 1 - k; s = -1. if k == 0 else 1.; Z[:, sl] = s * f2[..., q, :]; Ux[:, sl, :, 0] = s * f1[..., q]
            else:
                r = f2[..., k, :].copy(); r[..., k] -= np.trace(f2, axis1=-2, axis2=-1); Z[:, sl] = r
                a, b = (k + 1) % 3, (k + 2) % 3; Ux[:, sl, :, a] = f1[..., b]; Ux[:, sl, :, b] = -f1[..., a]
        C = [tuple(q) for q in C]
        if film:
            H = R.H(X); add = {}
            if F.kind == 'F': lst = [(q, sm.polys(d - 1, F.p + 1).index(e), T) for q, e, T in sm.scal(X[:, :d - 1], c[:d - 1], 'F', F.p + 1, d - 1)]
            else: lst = [(q, 0, [sm.bsp(X[:, k] - q[k] - (F.p + 1) / 2, F.p) for k in range(d - 1)]) for q in itertools.product(*[range(int(np.floor(c[k])) - F.p, int(np.floor(c[k])) + 1) for k in range(d - 1)])]
            for q, j, T in lst:
                b = sm.tens(T); g = np.zeros((N, d)); g[:, :-1] = b[1]; HH = np.zeros((N, d, d)); HH[:, :-1, :-1] = b[2]
                r, u = sm.grad_rows((b[0], g, HH), H, d); z = add.setdefault(('p',) + tuple(q), (np.zeros((nb, N, nr)), np.zeros((nb, N, Ux.shape[-1]))))
                z[0][j] = r; z[1][j] = u
            C += list(add); Z = np.concatenate([Z, [z[0] for z in add.values()]]); Ux = np.concatenate([Ux, [z[1] for z in add.values()]])
        Q = (Z * sw[:, None]).reshape(len(C) * nb, -1); K = Q @ Q.T; Qs = Q
        K = K.reshape(len(C), nb, len(C), nb)
        fl = np.stack([w[:, None] * f(X) for f in Fl]); L = np.einsum('cbnr,lnr->cbl', Ux, fl)
        if fac is not None: fac.append((list(C), np.linalg.qr(Qs.T, 'r') if Qs.shape[1] > Qs.shape[0] else Qs.T))
        for a, ca in enumerate(C):
            i = ix.setdefault(ca, len(ix))
            if i == len(rhs): rhs.append(np.zeros((nb, 5)))
            rhs[i] += L[a]
            for b, cb in enumerate(C):
                j = ix.setdefault(cb, len(ix))
                if j == len(rhs): rhs.append(np.zeros((nb, 5)))
                t = bl.get((i, j))
                if t is None: bl[i, j] = K[a, :, b].copy()
                else: t += K[a, :, b]
    n = len(ix); ks = sorted(bl); I = np.array([k[0] for k in ks]); Jc = np.array([k[1] for k in ks]); ptr = np.r_[0, np.cumsum(np.bincount(I, minlength=n))]
    dat = np.empty((len(ks), nb, nb))
    for q, k in enumerate(ks): dat[q] = bl.pop(k)
    return sp.bsr_matrix((dat, Jc, ptr), shape=(n * nb, n * nb)), np.concatenate(rhs), ix

# ---------- coarse levels ----------
GQ = np.polynomial.legendre.leggauss(12)
def T1F(H, p, cells):
    """best copies of coarse weight x powers in fine cells, one direction; rows (cell, power), columns (coarse cell, power)"""
    if H == 1: return sp.identity(len(cells) * (p + 1), format='csr'), list(cells)
    t = np.concatenate([(-.75 + .25 * j) + .125 + .125 * GQ[0] for j in range(6)]); w = np.tile(GQ[1], 6)
    P = np.stack([t**a for a in range(p + 1)]); Mi = np.linalg.inv((P * w) @ P.T)
    co = list(range(int(np.floor((cells[0] - .75) / H - .75)), int(np.ceil((cells[-1] + .75) / H + .75)) + 1)); M = np.zeros((len(cells) * (p + 1), len(co) * (p + 1)))
    for i, c in enumerate(cells):
        for j, I in enumerate(co):
            y = (t + c) / H - I; b = sm.bump(y)[0]
            if not b.any(): continue
            for a in range(p + 1): M[i * (p + 1):(i + 1) * (p + 1), j * (p + 1) + a] = Mi @ (P @ (w * b * y**a))
    return sp.csr_matrix(M), co
def T1S(H, q, cells):
    lo, hi = cells[0], cells[-1]; co = None; M = None; h = 1; cur = list(cells)
    while h < H:
        new = list(range(int(np.floor((cur[0] - q - 1) / 2)), cur[-1] // 2 + 1)); m = np.zeros((len(cur), len(new)))
        for b, I in enumerate(new):
            for j in range(q + 2):
                if cur[0] <= 2 * I + j <= cur[-1]: m[2 * I + j - cur[0], b] = 2.**-q * comb(q + 1, j)
        M = m if M is None else M @ m; cur = new; h *= 2
    return (sp.identity(len(cells), format='csr') if M is None else sp.csr_matrix(M)), cur

def transfer(F, ix, Hs, Hp=None):
    """coarse functions with cell size Hs[k] in direction k; film scalar coarsened by Hp"""
    d, nb = F.d, F.nb; cl = [c for c in ix if c[0] != 'p']; n = len(ix) * nb; ax = [sorted({c[k] for c in cl}) for k in range(d)]; ax = [list(range(a[0], a[-1] + 1)) for a in ax]
    ci = {}; cols = []; blocks = []; npol = len(F.P); q = F.p + 1 if F.kind == 'F' else 1
    for k in range(d):
        T = [(T1F(Hs[j], F.p, ax[j]) if F.kind == 'F' else T1S(Hs[j], F.deg(k, j), ax[j])) for j in range(d)]; M = T[0][0]
        for t in T[1:]: M = sp.kron(M, t[0], 'csr')
        M = M.tocsr(); sf = [len(a) * q for a in ax]; sc = [len(t[1]) * q for t in T]
        def num(c, e, base, sh):
            r = 0
            for j in range(d): r = r * sh[j] + (c[j] - base[j]) * q + e[j]
            return r
        fr = []; to = []
        for c in cl:
            for a, e in enumerate(F.P): fr.append(num(c, e, [x[0] for x in ax], sf)); to.append(ix[c] * nb + k * npol + a)
        M = M[fr].tocsc(); keep = []
        for C in itertools.product(*[t[1] for t in T]):
            for a, e in enumerate(F.P):
                j = num(C, e, [t[1][0] for t in T], sc)
                if M.indptr[j + 1] > M.indptr[j]:
                    if F.in_ and any(C[r] < 0 or Hs[r] * (C[r] + F.deg(k, r) + 1) > F.n for r in range(d)): continue
                    keep.append(j); cols.append(C)
        M = M[:, keep].tocoo(); blocks.append(sp.csr_matrix((M.data, (np.array(to)[M.row], M.col)), shape=(n, len(keep))))
    pc = [c for c in ix if c[0] == 'p']
    if pc and Hp:
        ax = [sorted({c[k + 1] for c in pc}) for k in range(d - 1)]; ax = [list(range(a[0], a[-1] + 1)) for a in ax]; fl = F.kind == 'F'; PP = sm.polys(d - 1, F.p + 1) if fl else [(0,) * (d - 1)]; q = F.p + 2 if fl else 1
        T = [T1F(Hp, F.p + 1, a) if fl else T1S(Hp, F.p, a) for a in ax]; M = T[0][0]
        for t in T[1:]: M = sp.kron(M, t[0], 'csr')
        M = M.tocsr(); fr = []; to = []; sf = [len(a) * q for a in ax]; sc = [len(t[1]) * q for t in T]
        def num2(c, e, base, sh):
            r = 0
            for j in range(d - 1): r = r * sh[j] + (c[j] - base[j]) * q + e[j]
            return r
        for c in pc:
            for a, e in enumerate(PP): fr.append(num2(c[1:], e, [x[0] for x in ax], sf)); to.append(ix[c] * nb + a)
        M = M[fr].tocsc(); keep = []
        for C in itertools.product(*[t[1] for t in T]):
            for e in PP:
                j = num2(C, e, [t[1][0] for t in T], sc)
                if M.indptr[j + 1] > M.indptr[j]: keep.append(j); cols.append(('p',) + tuple(C))
        M = M[:, keep].tocoo(); blocks.append(sp.csr_matrix((M.data, (np.array(to)[M.row], M.col)), shape=(n, len(keep))))
    return sp.hstack(blocks, 'csr'), cols

class Level:
    """added solves on overlapping patches of w^d coarse cells (or on the whole level)"""
    def __init__(s, K, G, cols, whole=False, w=2, cut=1e-12, film=None, wt=1.):
        s.G = G; A = K if G is None else (G.T @ K @ G); A = A.tocsr(); n = A.shape[0]; s.n = n; dg = A.diagonal(); sc = np.where(dg > 0, 1 / np.sqrt(np.where(dg > 0, dg, 1)), 0)
        cell = {}
        for i, c in enumerate(cols): cell.setdefault(c, []).append(i)
        vc = [c for c in cell if c[0] != 'p']; d = len(vc[0]); s.nnz = A.nnz
        if whole: P = [np.arange(n)]
        else:
            P = []
            for o in sorted({tuple(np.subtract(c, a)) for c in vc for a in itertools.product(range(w), repeat=d)}):
                q = [i for a in itertools.product(range(w), repeat=d) for i in cell.get(tuple(np.add(o, a)), [])]
                if film is not None and film(o): q += [i for a in itertools.product(range(w), repeat=d - 1) for i in cell.get(('p',) + tuple(np.add(o[:-1], a)), [])]
                P.append(np.array(q))
            pc = [c[1:] for c in cell if c[0] == 'p']
            if film is None or film == 'own' :
                for o in sorted({tuple(np.subtract(c, a)) for c in pc for a in itertools.product(range(2), repeat=d - 1)}):
                    P.append(np.array([i for a in itertools.product(range(2), repeat=d - 1) for i in cell.get(('p',) + tuple(np.add(o, a)), [])]))
        P = [p[dg[p] > 0] for p in P]; P = [p for p in P if len(p)]; m = max(map(len, P)); s.idx = np.full((len(P), m), n); s.inv = np.zeros((len(P), m, m)); s.work = sum(len(p)**2 for p in P); s.big = m
        for j, p in enumerate(P):
            B = A[p][:, p].toarray() * sc[p][:, None] * sc[p]; e, V = np.linalg.eigh(B); r = e > cut * e[-1]; V = V[:, r] * sc[p][:, None]; q = len(p)
            s.idx[j, :q] = p; s.inv[j, :q, :q] = (V / e[r]) @ V.T * wt
        s.fl = s.idx.ravel()
    def __call__(s, r):
        g = np.r_[r if s.G is None else s.G.T @ r, 0.]; z = (s.inv @ g[s.idx][:, :, None])[:, :, 0]; z = np.bincount(s.fl, z.ravel(), s.n + 1)[:-1]
        return z if s.G is None else s.G @ z

def cg(K, f, L, tol=1e-8, mx=600):
    """steps until the energy of the error is tol of the answer's; the tail of the sum of energy drops is the error"""
    x = 0 * f; r = f.copy(); z = sum(l(r) for l in L); p = z.copy(); rz = r @ z; r0 = rz; dr = []; al = []; be = []; low = 0
    for it in range(mx):
        q = K @ p; a = rz / (p @ q); x += a * p; r -= a * q; z = sum(l(r) for l in L); rn = r @ z; dr.append(a * rz); b = rn / rz; al.append(a); be.append(b); p = z + b * p; rz = rn
        if dr[-1] < 1e-12 * sum(dr): low += 1
        else: low = 0
        if low > 3: break
    dr = np.array(dr); tail = np.r_[np.cumsum(dr[::-1])[::-1][1:], 0]; st = int(np.nonzero(tail <= tol * dr.sum())[0][0]) + 1
    al, be = np.array(al), np.array(be); D = 1 / al; D[1:] += be[:-1] / al[:-1]; E = np.sqrt(be[:-1]) / al[:-1]
    e = np.linalg.eigvalsh(np.diag(D) + np.diag(E, 1) + np.diag(E, -1)); return st, float(e[0]), float(e[-1]), len(al), float(dr.sum())

def levels(name, n, ratio=2):
    d = int(name[-1]); H = [1]
    while n / H[-1] > 2.01: H.append(H[-1] * ratio)
    if name.startswith('iso'): return [(h,) * d for h in H]
    if name.startswith('two'): return [(1,) * d, (2,) * d]
    if name.startswith('dir'): return list(itertools.product(H, repeat=d))      # every mix of cell sizes
    if name.startswith('lay'): return [t for t in itertools.product(H, repeat=d) if min(t) in (1, max(t)) and len(set(t)) <= 2]  # one size mixed with the finest
    if name.startswith('one'): return [(1,) * d]

def run(d=2, n=8, kind='F', p=2, m=0, o=.137, wall='harm', in_=0, arms='two,iso,dir', ratio=2, plate=None, film=0, cut=1e-12, w=2, whole=1500, nl=5, ang=0.):
    t = time.time(); m = m or (5 if kind == 'F' else 4)
    if in_: wall, o = 'none', 0.
    R = sm.Room(d, n, o, plate, wall, ang); F = Fun(d, kind, p, n, in_); K, f, ix = assemble(R, F, m, film); K = K.tocsr(); dg = K.diagonal(); out = []; cols0 = [c for c in ix for _ in range(F.nb)]
    base = dict(d=d, rule='top', ang=ang, n=n, kind=kind, p=p, o=o, wall=wall, in_=in_, ratio=ratio, plate=plate, film=film, w=w, dof=int((dg > 0).sum()), nnz=int((abs(K.data) > 0).sum()), ta=round(time.time() - t, 1)); made = {}
    ft = None
    if film == 2:  # film scalar also inside the patches that touch the thin film
        zl = R.plate[0][d - 1]; ft = lambda c, H=1.: (c[-1] - .75) * H < zl and (c[-1] + 1.75) * H > R.o[-1]
    for a in arms.split(','):
        sch = levels(a + str(d), n, ratio); L = []
        for Hs in sch:
            if Hs not in made:
                if set(Hs) != {1} and not transfer(F, ix, Hs)[1]: continue
                wh = len(sch) > 1 and Hs == sch[-1]
                if set(Hs) == {1}: made[Hs] = Level(K, None, cols0, w=w, cut=cut, film=ft)
                else:
                    hp = Hs[0] if film and len(set(Hs[:-1])) == 1 else None
                    G, co = transfer(F, ix, Hs, hp); made[Hs] = Level(K, G, co, whole=wh and G.shape[1] <= whole, w=w, cut=cut, film=(lambda c, H=Hs[-1]: ft(c, H)) if ft else None)
            L.append(made[Hs])
        r = [cg(K, f[:, j], L) for j in range(nl)]
        out.append(dict(base, arm=a, steps=max(x[0] for x in r), each=[x[0] for x in r], lo=min(x[1] for x in r), hi=max(x[2] for x in r), its=max(x[3] for x in r), E=r[-1][4], levels=len(L), store=round(sum(l.work + (l.G.nnz if l.G is not None else 0) for l in L) / base['nnz'], 2), t=round(time.time() - t, 1), gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)))
        print(json.dumps(out[-1]), flush=True); open('ml.jsonl', 'a').write(json.dumps(out[-1]) + '\n')
    return out

if __name__ == '__main__':
    a = dict(s.split('=') for s in sys.argv[1:]); ns = [int(v) for v in a.pop('n').split(',')]; kw = {}
    for k, v in a.items():
        try: kw[k] = json.loads(v)
        except Exception: kw[k] = v
    for n in ns: run(n=n, **kw)
