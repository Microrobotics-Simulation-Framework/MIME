"""The same for the ball over a floor (dense): k, k_load, shaken matrices, two orders, the weak law on all slopes."""
from ball import *; import wf
import sys, time, json, resource, numpy as np, scipy.linalg as sl, scipy.sparse as sp
T0 = time.time()
def out(*a): print(*a, flush=True)
def grams(q):
    x, w = gl(5); G = [np.zeros((q.n, q.n)) for _ in range(3)]
    for c in range(q.nc): o, i = q.read(q.b[c] + q.h[c] * x); m = np.ix_(i, i); [np.add.at(G[k], m, (o[k] * (w * q.h[c])[:, None]).T @ o[k]) for k in range(3)]
    return [sp.csr_matrix(g) for g in G]
def parts(s):
    M = s.B.M; nd = s.B.nd; lam, w = wf.tetrule(4); V = np.eye(4); R = np.zeros((4, M.nt, 28, 28))
    for a in range(0, M.nt, 20):
        k = slice(a, min(a + 20, M.nt)); n = k.stop - a; X, N, Gr, H = M.shape(k, lam); W = np.sqrt(M.svol[k][:, :, None] * w); sq = lambda Y: np.swapaxes(Y, 1, 2) @ Y
        R[0, k] = sq((N * W[..., None]).reshape(n, -1, 28)); R[1, k] = sq(np.moveaxis(Gr * W[..., None, None], -1, 3).reshape(n, -1, 28)); R[2, k] = sq(np.moveaxis(H * W[..., None, None, None], 3, -1).reshape(n, -1, 28))
        h = M.shape(k, V)[3]; D = np.einsum('nsafij,nsak->nsijkf', h, M.g[k], optimize=True) * np.sqrt(M.svol[k])[:, :, None, None, None, None]; R[3, k] = sq(D.reshape(n, -1, 28))
    I = np.repeat(s.B.ids, 28, 1).ravel(); J = np.tile(s.B.ids, (1, 28)).ravel(); R = [sp.csr_matrix((r.ravel(), (I, J)), shape=(nd, nd)) for r in R]
    x, z = grams(s.sx), grams(s.sz); k = lambda i, j, l: sp.kron(sp.kron(x[i], x[j]), z[l], 'csr'); room = k(1, 0, 0) + k(0, 1, 0) + k(0, 0, 1) + k(2, 0, 0) + k(0, 2, 0) + k(0, 0, 2) + 2 * (k(1, 1, 0) + k(1, 0, 1) + k(0, 1, 1))
    def P(key): r, g = s.red[key]; o = r >= 0; return sp.csr_matrix((g[o], (np.nonzero(o)[0], r[o])), shape=(len(r), s.N))
    p = dict(T1=0, T2=0, room=0); 
    for a in range(3): t = P(('T', a)); p['T1'] = p['T1'] + t.T @ R[1] @ t; p['T2'] = p['T2'] + t.T @ R[2] @ t; q = P(('R', a)); p['room'] = p['room'] + q.T @ room @ q
    if s.mat: 
        p['S'] = p['S3'] = 0                                    # S3: third slopes, counted with the matter's friction (nought for every rigid motion)
        for a in range(3): t = P(('S', a)); p['S'] = p['S'] + t.T @ (R[1] + R[2]) @ t; p['S3'] = p['S3'] + s.mat * (t.T @ R[3] @ t)
    if s.film == 'phi': f = P('F'); p['p0'], p['p2'], p['p3'] = [f.T @ R[i] @ f for i in (0, 2, 3)]
    n = s.M if s.mat else s.N; return {k: sp.block_diag([v, sp.csr_matrix((n - s.N, n - s.N))], 'csr') for k, v in p.items()}
class Prob:
    """K with the loads as columns; rigid: force = least of y' K y; soft: force = 1 / (load' K^-1 load)"""
    def __init__(s, f): s.f = f; s.soft = bool(f.mat); s.N = f.M if s.soft else f.N; s.nl = len(f.L); s.K = f.K; s.load = (np.vstack([f.load, np.diag(f.size)]) if f.rig else f.load) / f.size if s.soft else None; s.d = np.diag(s.K)[:s.N].copy(); med = np.median(s.d[s.d > 0]); s.live = np.nonzero(s.d > f.drop * med)[0]
    def mat(s, law=None, eps=0., keep=True):
        K = s.K
        if law is not None: K = K.copy(); c = law.tocoo(); K[c.row, c.col] += eps * c.data; d = np.diag(K)[:s.N]; ix = np.nonzero(d > 1e-22 * d.max())[0] if keep else s.live
        else: ix = s.live
        return K, ix
def rowsum(K, y, rows=2000): return sum((y[a:a + rows] ** 2) @ (K[a:a + rows] ** 2 @ y ** 2) for a in range(0, len(y), rows))
def go(p, K, ix, seed=None, spec=True, shake=0., sseed=0):
    """answers for every load: force, numbers, measures"""
    n = len(ix); o = np.arange(n) if seed is None else np.random.default_rng(seed).permutation(n); jx = ix[o]; A = K[np.ix_(jx, jx)]
    b = p.load[jx] if p.soft else -K[np.ix_(jx, np.arange(p.N, p.N + p.nl))]; KL = None if p.soft else K[p.N:p.N + p.nl, p.N:p.N + p.nl].copy()
    if shake:
        r = np.random.default_rng(sseed)
        for a in range(0, n, 1000): A[a:a + 1000] *= 1 + shake * r.uniform(-1, 1, (min(1000, n - a), n))
        A = np.triu(A); A = A + np.triu(A, 1).T
        if not p.soft: b = b * (1 + shake * r.uniform(-1, 1, b.shape)); KL = KL * (1 + shake * r.uniform(-1, 1, KL.shape))
    d = 1 / np.sqrt(np.diag(A)); S = A * d; S *= d[:, None]; pos = True
    try: c = sl.cho_factor(S, lower=False, check_finite=False); sv = lambda v: sl.cho_solve(c, v, check_finite=False)
    except np.linalg.LinAlgError: pos = False; c = sl.lu_factor(S, check_finite=False); sv = lambda v: sl.lu_solve(c, v, check_finite=False)
    B = b * d[:, None]; z = sv(B); z = z + sv(B - S @ z); r = dict(positive=pos, F=[], x=[], kl=[], kr=[]); top = 1.
    if spec:
        g = np.random.default_rng(0); v = g.normal(size=n)
        for _ in range(40): v = S @ v; top = np.linalg.norm(v); v /= top
        V = np.linalg.qr(g.normal(size=(n, 5)))[0]
        for _ in range(12): V = np.linalg.qr(sv(V))[0]
        r['lo'] = np.linalg.eigvalsh(V.T @ (S @ V)); r['top'] = top
    for i in range(p.nl):
        x = z[:, i] * d; full = np.zeros(p.N); full[jx] = x; r['x'].append(full); Ax = A @ x; q = x @ Ax
        if p.soft: E = q; F = 1 / (b[:, i] @ x); own = (np.diag(A) * x * x).sum(); kr = rowsum(A, x) if spec else 0
        else: E = KL[i, i] - 2 * b[:, i] @ x + q; F = E; own = (np.diag(A) * x * x).sum() + KL[i, i]; kr = rowsum(A, x) + 2 * ((b[:, i] * x) ** 2).sum() * 2 if spec else 0
        r['F'].append(F); r['kl'].append(top * own / E); r['kr'].append((2 * kr) ** .5 / E / 3 ** .5)
    return r
def single(p, K, ix, F, name):
    """single precision: elimination and reading; then the same factor used with double leftovers (steps to 1e-10 of the load)"""
    A = K[np.ix_(ix, ix)]; b = p.load[ix] if p.soft else -K[np.ix_(ix, np.arange(p.N, p.N + p.nl))]; d = 1 / np.sqrt(np.diag(A)); A = A * d; A *= d[:, None]; B = b * d[:, None]; KL = None if p.soft else K[p.N:p.N + p.nl, p.N:p.N + p.nl]; f = np.float32
    try: c = sl.cho_factor(A.astype(f), check_finite=False)
    except np.linalg.LinAlgError: out(f'SINGLE {name} not positive'); return
    x = sl.cho_solve(c, B.astype(f)).astype(float); r = []; st = []
    for i in range(p.nl):
        rd = lambda y: 1 / (B[:, i] @ y) if p.soft else KL[i, i] - 2 * B[:, i] @ y + y @ (A @ y); r.append(rd(x[:, i]) / F[i] - 1); y = x[:, i].copy(); q = B[:, i] - A @ y; z = sl.cho_solve(c, q.astype(f)).astype(float); s = z.copy(); rz = q @ z; n = 0; n0 = np.linalg.norm(B[:, i])
        while np.linalg.norm(q) > 1e-10 * n0 and n < 200: As = A @ s; al = rz / (s @ As); y += al * s; q -= al * As; z = sl.cho_solve(c, q.astype(f)).astype(float); t = q @ z; s = z + t / rz * s; rz = t; n += 1
        st.append(f'{n} steps, force {rd(y) / F[i] - 1:+.1e}')
    out(f'SINGLE {name} force off {" ".join(f"{v:+.1e}" for v in r)} | single factor + double steps: {"; ".join(st)}')
def main(kw, cards, eps, laws):
    f = Form(**kw).build(); f.K = np.ascontiguousarray(f.K); p = Prob(f); nm = json.dumps(kw); W = parts(f); u = 1.1e-16; un = [(6 if l[0] == 'U' else 8) * PI for l in f.L]; ex = EX.get(f.gap, (1, 1, 1)); ex = [ex[{('U', 2): 0, ('U', 0): 1, ('O', 1): 2}[l]] for l in f.L]
    W['own'] = sp.diags(np.where(np.arange(p.N) < p.N, p.d, 0)); L = dict(design=[k for k in W if k not in ('own', 'S3')], matter3=[k for k in W if k != 'own'], scalar3=['p0', 'p2', 'p3'], own=['own'])
    out(f'BALL {nm} unknowns {len(p.live)} without water {p.N - len(p.live)} build {time.time() - T0:.0f} mem {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.2f}')
    K, ix = p.mat(); r0 = go(p, K, ix); show = lambda v: ' '.join(f'{q:.2e}' for q in v)
    out(f'KL no hold F {" ".join(f"{a / b:.8f}" for a, b in zip(r0["F"], un))} off exact, % {" ".join(f"{100 * (a / b / e - 1):+.4f}" for a, b, e in zip(r0["F"], un, ex))} positive {r0["positive"]} k {r0["top"] / abs(r0["lo"][0]):.2e} next {r0["top"] / abs(r0["lo"][1]):.2e} fifth {r0["top"] / abs(r0["lo"][-1]):.2e} k_load {show(r0["kl"])} k_rand {show(r0["kr"])} t {time.time() - T0:.0f}')
    sets = [('no hold', K, ix, r0)]
    if '4' in cards: w = sum(W[q] for q in L['design']); K4, i4 = p.mat(w, 1e-7); r4 = go(p, K4, i4); sets.append(('design 1e-7', K4, i4, r4)); out(f'KL design 1e-7 k {r4["top"] / r4["lo"][0]:.2e} k_load {show(r4["kl"])} k_rand {show(r4["kr"])}')
    if '1' in cards:
        for q, K1, i1, r in sets:
            single(p, K1, i1, r['F'], q)
            for sd in (1, 2): t = go(p, K1, i1, seed=sd, spec=False); out(f'ORDER {q} seed {sd} change {" ".join(f"{a / b - 1:+.2e}" for a, b in zip(t["F"], r["F"]))} forecast u*k_load {show([u * v for v in r["kl"]])} u*k_rand {show([u * v for v in r["kr"]])} positive {t["positive"]}')
            for eta in (1e-15, 1e-12, 1e-9, 6e-8, 1e-6):
                for sd in (1, 2): t = go(p, K1, i1, spec=False, shake=eta, sseed=sd); out(f'SHAKE {q} eta {eta:.0e} force {" ".join(f"{a / b - 1:+.1e}" for a, b in zip(t["F"], r["F"]))} forecast k_rand {show([eta * v for v in r["kr"]])} k_load {show([eta * v for v in r["kl"]])} positive {t["positive"]} t {time.time() - T0:.0f}')
    sets = K4 = None
    if '5' in cards:
        for q in ('design', 'own'):
            w = sum(W[k] for k in L[q] if k in W)
            for e in (1e-9, 1e-10, 1e-11, 1e-12, 1e-13, 1e-14):
                K2, i2 = p.mat(w, e); r = go(p, K2, i2); t = [go(p, K2, i2, seed=sd, spec=False) for sd in (1, 2)]; ch = [max(abs(a['F'][i] / r['F'][i] - 1) for a in t) for i in range(p.nl)]
                out(f'TINY {q} eps {e:.0e} k {r["top"] / abs(r["lo"][0]):.1e} k_load {show(r["kl"])} force moved, % {" ".join(f"{100 * (a / b - 1):+.5f}" for a, b in zip(r["F"], r0["F"]))} off exact, % {" ".join(f"{100 * (a / b / x - 1):+.4f}" for a, b, x in zip(r["F"], un, ex))} orders differ {show(ch)} forecast u*k_load {show([u * v for v in r["kl"]])} positive {[r["positive"]] + [a["positive"] for a in t]} t {time.time() - T0:.0f}')
    if '2' in cards:
        ref = r0['F']
        for q in laws:
            w = sum(W[k] for k in L[q] if k in W)
            for e in eps:
                K2, i2 = p.mat(w, e); r = go(p, K2, i2)
                if q in ('scalar3', 'matter3') and e in (1e-6, 1e-7): single(p, K2, i2, r['F'], f'{q} {e}')
                y = r['x']; pr = lambda i: ' '.join(f'{k} {100 * e * (y[i] @ (W[k] @ y[i])) / (y[i] @ (K2[:p.N, :p.N] @ y[i]) if p.soft else r["F"][i]):.4f}' for k in L[q] if k in W)
                out(f'WEAK {q} eps {e:.0e} k {r["top"] / r["lo"][0]:.2e} next {r["top"] / r["lo"][1]:.2e} fifth {r["top"] / r["lo"][-1]:.2e} k_load {show(r["kl"])} force moved, % {" ".join(f"{100 * (a / b - 1):+.4f}" for a, b in zip(r["F"], ref))} off exact, % {" ".join(f"{100 * (a / b / x - 1):+.4f}" for a, b, x in zip(r["F"], un, ex))} | parts, % ' + ' ; '.join(pr(i) for i in range(p.nl)) + f' | positive {r["positive"]} t {time.time() - T0:.0f}')
        K2, i2 = p.mat(sum(W[k] for k in L['design']), 1e-7, keep=False); r = go(p, K2, i2, spec=False); out(f'DROPPED design 1e-7, numbers without water left out: force moved, % {" ".join(f"{100 * (a / b - 1):+.4f}" for a, b in zip(r["F"], ref))}')
    out(f'DONE mem {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.2f} t {time.time() - T0:.0f}')
if __name__ == '__main__':
    for a in sys.argv[1:]: k = json.loads(a); c = k.pop('cards', '124'); e = k.pop('eps', [1e-5, 1e-6, 1e-7, 1e-8, 1e-9]); l = k.pop('laws', ['design', 'matter3', 'own'] if k.get('mat') else ['design', 'scalar3', 'own']); main(k, c, e, l)
