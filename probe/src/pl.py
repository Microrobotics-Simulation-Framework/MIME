"""python pl.py OUT SEED NAMES(a/b/c) key=val,.. : plane form of r7sin, one still step, and second answers with functions struck out of the same matrix"""
import sys, json, time, numpy as np, scipy.linalg as la, scipy.sparse as sp
from foot import *
pct = None
from strike import lines, between
def solve(K, F, reg):
    dg = np.diag(K); i = np.flatnonzero(dg > 1e-24 * dg.max()); d = 1 / np.sqrt(dg[i]); A = K[np.ix_(i, i)] * d[:, None] * d; b = d[:, None] * F[i]; L = la.cho_factor(A + reg * np.eye(len(i)), lower=True, check_finite=False); z = la.cho_solve(L, b)
    for _ in range(8): z += la.cho_solve(L, b - A @ z)
    return b.T @ z, len(i), float(abs(b - A @ z).max() / abs(b).max()), (i, d[:, None] * z)
def grid(ks, p, times):
    Q = []; 
    for k in ks:
        c = k
        for _ in range(times): c = lines2(c, p)
        Q.append(between(k, c, p))
    return sp.kron(Q[0], Q[1], format='csr')
def lines2(k, p):                                  # single lines, ends p+1 fold
    _, j = np.unique(np.round(k, 10), return_index=True); e = np.asarray(k)[j]; i = np.arange(len(e)); d = np.minimum(i, len(e) - 1 - i); e = e[(d % 2 == 0)]; return np.r_[[e[0]] * p, e, [e[-1]] * p]
def kinds(sc, own=0, room=0, fine=0, short=0, marks=0):
    """columns of the struck space: own grids and room's lattice thinned `own`, `room` times, `fine` smallest sizes, `short` shortest lengths, `marks` smallest marks left out"""
    n = sc.nroom; dead = sc.dead_; B = []; I = lambda m: sp.identity(m, format='csr'); O = lambda m: sp.csr_matrix((m, 0)); R = grid(sc.kr, sc.pr, room); q = R.shape[1]
    nn = [len(lines_(k, sc.pr, room)) - sc.pr - 1 for k in sc.kr]; a, b = np.divmod(np.arange(q), nn[1]); dd = (a < 2) | (a >= nn[0] - 2) | (b < 2) | (b >= nn[1] - 2)
    def rm(o): d = dead[o:o + n]; return R[:, ~dd] if d.any() and not d.all() else (O(n) if d.all() else R)
    B.append(rm(0)); nL = len(sc.Ls)
    for c in range(2 * sc.phi): B.append(rm(sc.oF + c * n))
    for k in range(len(sc.prt)):
        for l in range(nL): B.append(rm(sc.oZ + (k * nL + l) * n) if l < nL - short else O(n))
    for i, b in enumerate(sc.b):
        if b.nt:
            P = grid(b.ks, b.p, own); B.append(P); nf = len(b.fine)
            for l, (ks, idx) in enumerate(b.fine): m = int((idx >= 0).sum()); B.append(I(m) if l < nf - fine else O(m))
        if b.rigid: B.append(sp.csr_matrix(np.diag(~dead[sc.oQ[i]:sc.oQ[i] + 6] * 1.)))
        else: B.append(sp.kron(grid(b.kl, 2, own), I(6), format='csr'))
        if b.nx:
            z = np.ones(b.nx)
            for e in b.ext:
                if 1 <= e[0] <= len(b.fine) and e[0] > len(b.fine) - fine: z[e[6]] = 0
            B.append(sp.csr_matrix(np.diag(z))[:, np.flatnonzero(z)])
        for j, o in sc.oP[i].items():
            for l in range(len(sc.pose)): B.append(R if l >= short else O(n))
    for i, b in enumerate(sc.b):
        if not b.rigid: B += [R if l < len(sc.marks)-short else O(n) for l in range(len(sc.marks))]      # marks of this older form: room's lattice times one closeness each
    P = sp.block_diag(B, format='csr'); assert P.shape[0] == sc.N, (P.shape, sc.N); return P
def lines_(k, p, t):
    for _ in range(t): k = lines2(k, p)
    return k
KIND = dict(none={}, own=dict(own=1, fine=1, marks=1), grid=dict(own=1), fine=dict(fine=1), short=dict(short=1), room=dict(room=1), all=dict(own=1, fine=1, marks=1, short=1, room=1), all2=dict(own=2, fine=2, marks=2, short=2, room=2), own2=dict(own=2, fine=2, marks=2))
def struck(sc, reg=1e-12, kin=KIND, base=None, want=None):
    out = {}; K = sc.K; P0 = base
    for k, v in kin.items():
        P = kinds(sc, **v); A = P.T @ (P.T @ K).T; A = (A + A.T) / 2; C, m, res, (i, z) = solve(A, P.T @ sc.F, reg); out[k] = (C, m)
        if want is not None: c = np.zeros((P.shape[1], z.shape[1])); c[i] = z; want[k] = P @ c
    return out
def sg(P, Q, nb):
    P, Q = (P + P.T) / 2, (Q + Q.T) / 2; e, a, z = pct(P[:nb, :nb], Q[:nb, :nb]); r = dict(one=e.round(2).tolist(), mix=[round(float(a), 2), round(float(z), 2)])
    if len(P) > nb: e, a, z = pct(P, Q); r.update(pmix=[round(float(a), 2), round(float(z), 2)])
    return r
if __name__ == '__main__':
    out, seed, names, o = sys.argv[1], int(sys.argv[2]), sys.argv[3].split('/'), dict(v.split('=') for v in sys.argv[4].split(',')) if len(sys.argv) > 4 else {}
    for name in names:
        for f in [float(v) for v in o.get('f', '1').split('/')]:
            try:
                t = time.time(); mk = int(o.get('marks', 2)); sc, d, pry = get(seed, name, f, rf=float(o.get('rf', 5)), marks=mk, ccut=int(o.get('ccut', 1)), fine=int(o.get('fine', 4))); W = [b.world() for b in sc.b]; L = ld(sc); nb = len(L)
                if pry: L = L + [(0, pry(sc.b[0]))]
                x, w, lab = pts(sc, W, int(o.get('ng', 5)), f); sc.assemble(x, w, lab, L); ta = time.time() - t; dead = sc.dead_.copy()
                for form in (('M1', 'M0') if mk else ('M0',)):
                    sc.dead_ = dead.copy()
                    if mk and form == 'M0':
                        for b, q in zip(sc.b, sc.oM): sc.dead_[q:q + b.nm] = True
                    reg = float(o.get('lift', 1e-12)); sc.solve(reg=reg); t = time.time(); S = struck(sc, reg); r = dict(name=name, form=form, cell=f, kind=d['kind'], set=','.join(k + '=' + v for k, v in o.items() if k != 'f'), n=sc.nlive, sec=[round(ta, 1), round(time.time() - t, 1)], **{k: dict(sg(C, sc.P, nb), n=m) for k, (C, m) in S.items()}); print(json.dumps(r), flush=True); open(out, 'a').write(json.dumps(r) + '\n')
            except Exception as ex: import traceback; traceback.print_exc(); r = dict(name=name, cell=f, set=str(o), failed=repr(ex)[:200]); print(json.dumps(r), flush=True)
