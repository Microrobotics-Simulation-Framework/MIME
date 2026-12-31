"""Condition k against k_load, shaken matrices, a planted far origin, a weak law on all slopes, solver steps. Cube over a floor."""
import sys, time, json, resource, numpy as np, scipy.sparse as sp, pypardiso
from fadex import *; from run import scene
import helper as hp
T0 = time.time()
def out(*a): print(*a, flush=True)
def gram_axis(a):
    """1-D sums of products of values, slopes, second slopes of the room's splines"""
    x, w = np.polynomial.legendre.leggauss(5); x = (x + 1) / 2; w = w / 2; G = [np.zeros((a.n, a.n)) for _ in range(3)]
    for c in range(a.nc):
        e = a.ev(np.array([c]), (a.l[c] + a.h[c] * x)[None]); i = np.arange(c, c + 4)
        for q in range(3): G[q][np.ix_(i, i)] += (e[q][0] * (w * a.h[c])[:, None]).T @ e[q][0]
    return [sp.csr_matrix(g) for g in G]
def weak_room(ax, L=1.):
    g = [gram_axis(a) for a in ax]; k = lambda i, j, l: sp.kron(sp.kron(g[0][i], g[1][j]), g[2][l], 'csr')
    return (k(1, 0, 0) + k(0, 1, 0) + k(0, 0, 1)) / L ** 2 + k(2, 0, 0) + k(0, 2, 0) + k(0, 0, 2) + 2 * (k(1, 1, 0) + k(1, 0, 1) + k(0, 1, 1))
def weak_coat(m):
    """cell sums of value, slope, second, third slope squared, on the whole table"""
    lam, wq = conical(4); nt = m.nt; R = np.zeros((4, nt, 28, 28)); two = np.sqrt(np.array([1, 1, 1, 2, 2, 2.]))
    for a in range(0, nt, 40):
        b = min(nt, a + 40); t = np.repeat(np.arange(a, b), 12); sub = np.tile(np.arange(12), b - a); SV = m.SV[t, sub]; x = np.einsum('qa,pak->pqk', lam, SV); ww = np.sqrt(m.vol[t, sub][:, None] * wq); v, g, H = m.table(t, sub, x)
        s = lambda X: (lambda Y: (np.swapaxes(Y, 1, 2) @ Y).reshape(b - a, 12, 28, 28).sum(1))(X.reshape(len(t), -1, 28))
        R[0, a:b] = s(v * ww[..., None]); R[1, a:b] = s((g * ww[..., None, None]).transpose(0, 1, 3, 2)); R[2, a:b] = s((H * ww[..., None, None] * two).transpose(0, 1, 3, 2))
        h3 = m.table(t, sub, SV)[2]; D = np.einsum('pafh,pak->pfhk', h3, m.GL[t, sub]) * two[:, None] * np.sqrt(m.vol[t, sub])[:, None, None, None]; R[3, a:b] = s(D.transpose(0, 2, 3, 1))
    return R
def weak(s):
    """parts of the law, each on the full numbering"""
    m = s.m; R = weak_coat(m); I = np.repeat(m.ld, 28, 1).ravel(); J = np.tile(m.ld, (1, 28)).ravel(); f = lambda X, d: sp.block_diag([sp.kron(sp.csr_matrix((X.ravel(), (I, J)), shape=(m.nd, m.nd)), sp.diags(d)), sp.csr_matrix((s.nR, s.nR))], 'csr'); v, p = [1., 1, 1, 0], [0., 0, 0, 1]
    return dict(T1=f(R[1], v), T2=f(R[2], v), p0=f(R[0], p), p1=f(R[1], p), p2=f(R[2], p), p3=f(R[3], p), room=sp.block_diag([sp.csr_matrix((s.nC, s.nC)), sp.kron(weak_room(s.ax), sp.identity(3))], 'csr'))
LAWS = dict(design=('T1', 'T2', 'p0', 'p2', 'p3', 'room'), no3=('T1', 'T2', 'p0', 'p2', 'room'), first=('T1', 'p0', 'p1', 'room'), value=('p0',), bend=('p2',), scalar=('p0', 'p2'), scalar3=('p0', 'p2', 'p3'), own=('own',))
def who(sc, sv, S, n, nm, m=4, it=14, top=6):
    """where the weakest combinations live"""
    V = np.linalg.qr(np.random.default_rng(0).normal(size=(S.shape[0], m)))[0]
    for _ in range(it): V = np.linalg.qr(np.stack([sv(V[:, i]) for i in range(m)], 1))[0]
    l, Q = np.linalg.eigh(V.T @ (S @ V)); V = V @ Q; own = np.asarray(abs(sc.T.tocsc()).argmax(0)).ravel()[:n]; M = sc.m; part = np.where(own < sc.nC, own % 4, 4); d = own // 4; P = np.where((d < 4 * M.nv)[:, None], M.X[np.minimum(d // 4, M.nv - 1)], M.emid[np.clip((d - 4 * M.nv) // 2, 0, M.ne - 1)])
    for i in range(m):
        w = V[:, i] ** 2; o = np.argsort(-w)[:top]; out(f'WHO {nm} least {l[i]:.1e} coat x y z {w[part == 0].sum():.2f} {w[part == 1].sum():.2f} {w[part == 2].sum():.2f} scalar {w[part == 3].sum():.2f} room {w[part == 4].sum():.2f} | numbers holding 90 %: {(np.cumsum(np.sort(w)[::-1]) < .9 * w.sum()).sum() + 1}; greatest ' + ' '.join(f'[{V[o_, i]:+.2f} part {part[o_]} {"corner" if d[o_] < 4 * M.nv else "side"} {d[o_] % 4 if d[o_] < 4 * M.nv else d[o_] % 2} at {np.round(P[o_], 2) if part[o_] < 4 else ""}]' for o_ in o))
# numbers without any water (weight nought) are kept in Sys: only the law holds them
class Sys:
    """the reduced matrix with the told motions as its last columns: numbers y = (x, told)"""
    def __init__(s, sc, cols, pin=False):
        if pin:                                                     # the scalar's idle constant: its value at the corner farthest up is held at nought
            m = sc.m; own = np.asarray(abs(sc.T.tocsc()).argmax(0)).ravel(); i = np.where((own < sc.nC) & (own % 4 == 3) & (own // 4 < 4 * m.nv) & (own // 4 % 4 == 0))[0]; j = i[np.argmax(m.X[own[i] // 16, 2])]; keep = np.delete(np.arange(sc.T.shape[1]), j); sc.T = sc.T[:, keep]; sc.nco -= 1
        s.live = sc.T.shape[1]; T = sp.hstack([sc.T, sc.Tdead, sp.csr_matrix(np.stack(cols, 1))], 'csr'); s.n = T.shape[1] - len(cols); s.K = (T.T @ (sc.K @ T)).tocsr(); s.K = ((s.K + s.K.T) / 2).tocsr(); s.P = {}
        for q, w in weak(sc).items(): w = (T.T @ (w @ T)).tocsr(); s.P[q] = ((w + w.T) / 2).tocsr()
        dg = s.K.diagonal(); dg[s.n:] = 0; s.P['own'] = sp.diags(dg, format='csr')                                # each number's own water energy
    def law(s, nm): return sum(s.P[q] for q in LAWS[nm][1:]) + s.P[LAWS[nm][0]] if len(LAWS[nm]) > 1 else s.P[LAWS[nm][0]]
def factor(A, mts=(2, -2), seed=None):
    n = A.shape[0]; dg = A.diagonal(); d = 1 / np.sqrt(np.where(dg > 0, dg, 1)); S = (sp.diags(d) @ A @ sp.diags(d)).tocsr(); p = np.arange(n) if seed is None else np.random.default_rng(seed).permutation(n); Sp = S[p][:, p] if seed is not None else S; U = sp.triu(Sp, format='csr'); U.sort_indices(); q = np.empty(n, int); q[p] = np.arange(n)
    for mt in mts:
        ps = pypardiso.PyPardisoSolver(mtype=mt)
        try: ps.factorize(U)
        except Exception: ps.free_memory(everything=True); continue
        return (lambda r: ps.solve(U, np.asfortranarray(r[p]))[q]), S, d, mt, ps
    return None, S, d, 0, None
def solve(M, n, load, seed=None, keep=False):
    """least of y' M y with y[n:] = load; numbers that cost nothing at all are left at nought"""
    dg = M.diagonal()[:n]; f = np.where(dg > 1e-22 * dg.max())[0]; full = len(f) == n
    A = M[:n][:, :n] if full else M[f][:, f]; b = -(M[:n][:, n:] @ load)[f]; sv, S, d, mt, ps = factor(A, seed=seed); x = sv(d * b); x = x + sv(d * b - S @ x); y = np.zeros(n + len(load)); y[f] = d * x; y[n:] = load
    if keep: return y, mt, (sv, S, ps)
    ps.free_memory(everything=True); return y, mt
def spectrum(sv, S, m=6, it=14):
    rng = np.random.default_rng(0); v = rng.normal(size=S.shape[0])
    for _ in range(40): v = S @ v; top = np.linalg.norm(v); v /= top
    V = np.linalg.qr(rng.normal(size=(S.shape[0], m)))[0]
    for _ in range(it): V = np.linalg.qr(np.stack([sv(V[:, i]) for i in range(m)], 1))[0]
    return top, np.linalg.eigvalsh(V.T @ (S @ V))
def loads(M, y, top=None):
    """k_load (greatest stiffness 1 a number), k_abs (bound entry by entry), k_rand (average shake)"""
    E = y @ (M @ y); C = M.tocoo(); z = C.data * y[C.row] * y[C.col]; own = (M.diagonal() * y * y).sum()
    return E, (top or 1.) * own / E, np.abs(z).sum() / E, np.sqrt(2 * (z ** 2).sum() - (z[C.row == C.col] ** 2).sum()) / E / 3 ** .5
def shake(M, eta, seed):
    U = sp.triu(M, format='csr'); U.data = U.data * (1 + eta * np.random.default_rng(seed).uniform(-1, 1, len(U.data))); return (U + sp.triu(U, 1).T).tocsr()
def report(nm, M, n, load, F=None):
    y, mt, (sv, S, ps) = solve(M, n, load, keep=True); top, lo = spectrum(sv, S); ps.free_memory(everything=True); E, kl, ka, kr = loads(M, y, top)
    out(f'KL {nm} F {4 * E:.10g} positive {mt == 2} k {top / abs(lo[0]):.2e} next {top / abs(lo[1]):.2e} {top / abs(lo[2]):.2e} sixth {top / abs(lo[-1]):.2e} k_load {kl:.2e} k_abs {ka:.2e} k_rand {kr:.2e}' + (f' change {E * 4 / F - 1:+.3e}' if F else '') + f' greatest number {np.abs(y[:n]).max():.1e} t {time.time() - T0:.0f}'); return y, E, kl, ka, kr, top / abs(lo[0]), top / abs(lo[1])
def card1(nm, M, n, load, plant=None):
    y, E, kl, ka, kr, k, k2 = report(nm + ' base', M, n, load); u = 1.1e-16
    for sd in (1, 2, 3): z, mt = solve(M, n, load, seed=sd); e = z @ (M @ z); out(f'ORDER {nm} seed {sd} change {e / E - 1:+.2e} forecast u*k_load {u * kl:.1e} u*k_rand {u * kr:.1e} positive {mt == 2}')
    for eta in (1e-15, 1e-13, 1e-11, 1e-9, 1e-8, 6e-8, 1e-6, 1e-5):
        r = []; q = []; pos = []
        for sd in (1, 2, 3):
            N = shake(M, eta, sd)
            try: z, mt = solve(N, n, load)
            except Exception as ex: r.append(np.nan); q.append(np.nan); pos.append('fail'); continue
            r.append(z @ (N @ z) / E - 1); q.append((z - y) @ (M @ (z - y)) / E); pos.append(mt == 2)
        out(f'SHAKE {nm} eta {eta:.0e} force {" ".join(f"{v:+.1e}" for v in r)} | forecast k_rand {eta * kr:.1e} k_load {eta * kl:.1e} | flow^2 {" ".join(f"{v:.1e}" for v in q)} bound {eta ** 2 * k * kl:.1e} without idle {eta ** 2 * k2 * kl:.1e} | positive {pos} t {time.time() - T0:.0f}')
    if plant is not None:
        for m in (1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7):
            l = load + m * plant; z, E2, kl2, ka2, kr2, k_, k2_ = report(nm + f' PLANT origin {m:.0e}', M, n, l, 4 * E); w, _ = solve(M, n, l, seed=1); N = shake(M, 1e-12, 1); v, _ = solve(N, n, l)
            out(f'PLANT {nm} origin {m:.0e} force off {E2 / E - 1:+.1e} other order {w @ (M @ w) / E - 1:+.1e} shaken 1e-12 {v @ (N @ v) / E - 1:+.1e} | forecast u*k_load {u * kl2 * E2 / E:.1e} u*k_rand {u * kr2 * E2 / E:.1e} shaken {1e-12 * kr2 * E2 / E:.1e} | k {k_:.1e} next {k2_:.1e}')
def card2(nm, S, n, load, E, eps=(1e-2, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10), plant=None, laws=('design',)):
    for th in laws:
        W = S.law(th)
        for e in eps if th == 'design' else [q for q in eps if 1e-9 <= q <= 1e-5]:
            M = (S.K + e * W).tocsr(); y, mt, (sv, Sc, ps) = solve(M, n, load, keep=True); top, lo = spectrum(sv, Sc, 3, 12); ps.free_memory(everything=True); q, qk = y @ (M @ y), y @ (S.K @ y); _, kl, ka, kr = loads(M, y, top)
            out(f'WEAK {nm} {th} eps {e:.0e} k {top / lo[0]:.2e} next {top / lo[1]:.2e} k_load {kl:.1e} force {100 * (q / E - 1):+.4f} % water only {100 * (qk / E - 1):+.5f} % | parts, % ' + ' '.join(f'{p} {100 * e * (y @ (S.P[p] @ y)) / q:.4f}' for p in LAWS[th]) + f' | positive {mt == 2} t {time.time() - T0:.0f}')
            if plant is not None and th == 'design' and e == 1e-7:
                for m in (1., 10., 100.): z, _ = solve(M, n, load + m * plant); out(f'WEAKPLANT {nm} eps {e:.0e} origin {m:.0f} force {100 * (z @ (M @ z) / E - 1):+.4f} %')
        if th == 'design': M = (S.K - 1e-6 * W).tocsr(); y, mt = solve(M, n, load); out(f'WEAK {nm} eps -1e-06 positive {mt == 2} (the stop must fire)')
def card5(nm, S, n, load, E):
    for q in ('design', 'own', 'scalar3'):
        W = S.law(q)
        for e in (1e-9, 1e-10, 1e-11, 1e-12, 1e-13, 1e-14):
            M = (S.K + e * W).tocsr(); y, mt, (sv, Sc, ps) = solve(M, n, load, keep=True); top, lo = spectrum(sv, Sc, 3, 12); ps.free_memory(everything=True); F, kl, ka, kr = loads(M, y, top); r, pos = [], [mt == 2]
            for sd in (1, 2): z, mt = solve(M, n, load, seed=sd); r.append(abs(z @ (M @ z) / F - 1)); pos.append(mt == 2)
            out(f'TINY {nm} {q} eps {e:.0e} k {top / abs(lo[0]):.1e} k_load {kl:.2e} force moved, % {100 * (F / E - 1):+.5f} orders differ {max(r):.1e} forecast u*k_load {1.1e-16 * kl:.1e} positive {pos} greatest number {abs(y[:n]).max():.1e} t {time.time() - T0:.0f}')
def card3(nm, sc, S, n, load, eps, law='design', slow=True):
    from helper2 import more
    i = np.r_[np.arange(S.live), np.arange(n, S.K.shape[0])]; n = S.live; cutdown = lambda M: M[i][:, i].tocsr()
    L, _ = hp.patches(sc); C2, C1 = hp.coarse(sc, 2), hp.coarse(sc, 1); M2, M1 = more(sc, 2), more(sc, 1); nc = sc.nco; F = {}
    for e in eps:
        M = cutdown(S.K + e * S.law(law) if e else S.K); A = M[:n][:, :n].tocsr(); b = -(M[:n][:, n:] @ load); y, mt = solve(M, n, load); xs = y[:n]; d = A.diagonal(); t = time.time()
        say = lambda q, P, most=3000: out(f'STEPS {nm} eps {e:.0e} {q:48s} {hp.cg(A, b, P, xs, most)} t {time.time() - T0:.0f}')
        fac = lambda Q: (lambda f: (lambda r: f[2] * f[0](f[2] * r)))(factor(Q.tocsr()))
        say('diagonal', lambda r: r / d); f, g = fac(A[:nc][:, :nc]), fac(A[nc:][:, nc:]); say('body block and room block, exact', lambda r: np.concatenate([f(r[:nc]), g(r[nc:])])); say('body block exact, room diagonal', lambda r: np.concatenate([f(r[:nc]), r[nc:] / d[nc:]]))
        if slow: say('corner blocks + coarse', hp.Sweep(A, L, C1), 1500); say('corner blocks + coarse with near copies', hp.Sweep(A, L, sp.hstack([C1, M1], 'csr')), 1500); say('corner blocks + every 2nd line with near copies', hp.Sweep(A, L, sp.hstack([C2, M2], 'csr')), 1500)
if __name__ == '__main__':
    for a in sys.argv[1:]:
        k = json.loads(a); cards = k.pop('cards', '12'); eps3 = k.pop('eps3', [0, 1e-6]); laws = k.pop('laws', ['design', 'no3', 'first', 'scalar', 'scalar3', 'bend', 'own']); e2 = k.pop('eps', None); pin = k.pop('pin', False); hold = k.pop('hold', None); tilt = 'th' in k; nm = json.dumps({**k, 'pin': pin, 'hold': hold})
        if tilt:
            from tilt import Tilt
            sc = Tilt(**k); cols = [sc.G[:, 0], sc.G[:, 1]]; todo = [('towards', np.array([1., 0]), None), ('along', np.array([0., 1]), None)]
        else:
            sc = scene(**k); cols = [sc.gv]; todo = [(k['way'], np.array([1., 0]) if k['way'] == 'x' else np.array([1.]), np.array([0., 1]) if k['way'] == 'x' else None)]
            if k['way'] == 'x': c1 = np.zeros((sc.m.nd, 4)); c1[:4 * sc.m.nv:4, 1] = 1; c1[:, :3] *= sc.told()[1]; cols.append(np.concatenate([c1.ravel(), np.zeros(sc.nR)]))
        S = Sys(sc, cols, pin); S.K = (S.K + hold[1] * S.law(hold[0])).tocsr() if hold else S.K; n = S.n; sc.K = sc.A = None; out(f'SCENE {nm} unknowns {S.live} without water {n - S.live} entries {S.K.nnz} build {time.time() - T0:.0f} mem {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.2f}')
        for w, l, p in todo:
            if 'w' in cards: y, mt, (sv, Sc, ps) = solve(S.K, n, l, keep=True); who(sc, sv, Sc, n, w); ps.free_memory(everything=True)
            if '1' in cards: card1(w, S.K, n, l, p)
            if '4' in cards: card1(w + ' HELD design 1e-7', (S.K + 1e-7 * S.law('design')).tocsr(), n, l, p)
            if '2' in cards: y, mt = solve(S.K, n, l); card2(w, S, n, l, y @ (S.K @ y), plant=p, laws=laws, **({'eps': e2} if e2 else {}))
            if '5' in cards: y, mt = solve(S.K, n, l); card5(w, S, n, l, y @ (S.K @ y))
            if '3' in cards: card3(w, sc, S, n, l, eps3)
        out(f'DONE {nm} mem {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.2f} t {time.time() - T0:.0f}')
