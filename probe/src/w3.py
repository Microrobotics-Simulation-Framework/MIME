"""The race's two new steps in 3-D, on m3.py's sums: 'rad' (friction inside the carrying stage, two passes), 'new' (three parts 7/16, 7/16, 1/8), and 'plain' (m3's own, for the price).
Told balls whose gaps don't change only ('along', 'along03'): there the film parts of both readings are nothing but grid noise."""
import sys, json, os, time, resource
import numpy as np, scipy.sparse as sp, m3
from m3 import March, Direct, Chol, V, W
SQ = (.5 - 12 ** -.5, .5 + 12 ** -.5)
def full(P, nf): return (P.U[:nf, :nf] + P.sg * P.Ut.tocsr()[:nf, :nf] + sp.diags(P.d[:nf], format='csr')).tocsr()
def film(g):
    """closed film law: a ball of radius 1 told towards a plane at gap g, viscosity 1 (exact series in a half space)"""
    a = np.arccosh(1 + g); s = 0.; n = 1
    while True:
        k = (n + .5) * a
        if k > 350: break
        q = n * (n + 1) / ((2 * n - 1) * (2 * n + 3)) * ((2 * np.sinh(2 * k) + (2 * n + 1) * np.sinh(2 * a)) / (4 * np.sinh(k) ** 2 - (2 * n + 1) ** 2 * np.sinh(a) ** 2) - 1); s += q; n += 1
        if q < 1e-15 * s: break
    return 6 * np.pi * 4 / 3 * np.sinh(a) * s
class Pair:
    """the line-in-time stage: ends M0, M1; inner masses Mq; terms (matrix, place of the test line, place of the flow)"""
    def __init__(s, M0, M1, Mq, T, dt, n, nf): s.M0, s.M1, s.Mq, s.T, s.dt, s.n, s.nf = M0, M1, Mq, T, dt, n, nf
    def __call__(s, a, b):
        A, B = .5 * (s.M0 @ a), .5 * (s.M1 @ b); e = b - a
        for q, M in zip(SQ, s.Mq): u = M @ e; w = M @ (a + q * e); A += .25 * ((1 - q) * u + w); B += .25 * (q * u - w)
        for P, y, x in s.T: z = .5 * s.dt * (P @ (a + x * e)); A += (1 - y) * z; B += y * z
        return A, B
    def flat(s, v): a, b = np.zeros(s.n), np.zeros(s.n); a[:s.nf] = v[:s.nf]; b[:s.nf] = v[s.nf:]; A, B = s(a, b); return np.concatenate([A[:s.nf], B[:s.nf]])
    def matrix(s):
        nf = s.nf; Q = .25 * (full(s.Mq[0], nf) + full(s.Mq[1], nf)); Z = [[.5 * full(s.M0, nf), Q], [-Q, .5 * full(s.M1, nf)]]; del Q
        for P, y, x in s.T:
            F = .5 * s.dt * full(P, nf)
            for i, u in enumerate((1 - y, y)):
                for j, w in enumerate((1 - x, x)):
                    if u * w: Z[i][j] = Z[i][j] + u * w * F
        return even(sp.bmat(Z, format='csr'))
def even(Z):
    """the elimination needs an even pattern; where two entries of rounding size cancel exactly on one side, a nought is put back"""
    Z.sort_indices(); U = abs(Z); U = (U + U.T.tocsr()).tocsr(); U.sort_indices()
    if U.nnz == Z.nnz: return Z
    N = Z.shape[0]; key = lambda A: np.repeat(np.arange(N, dtype=np.int64), np.diff(A.indptr)) * N + A.indices; d = np.zeros(U.nnz); d[np.searchsorted(key(U), key(Z))] = Z.data; print('pattern evened: %d of %d' % (U.nnz - Z.nnz, U.nnz), flush=True); U.data = d; return U
ITER = [0]
def inner(G, ra, rb, a, b, log, guess):
    """no unsymmetric elimination: GMRES, helped by ONE symmetric factor (mass + .408 x step x friction)"""
    nf = G.nf; A0, B0 = G(a, b); bb = np.concatenate([(ra - A0)[:nf], (rb - B0)[:nf]]); t0 = time.time(); C = Chol([(.5, G.Mq[0]), (.5, G.Mq[1])] + [(.5 * .408 * G.dt, P) for P, y, x in G.T if P.sg > 0], nf)
    def sym(x): u = C(np.stack([x[:nf] - x[nf:], x[:nf] + x[nf:]], 1)); return np.concatenate([u[:, 0], u[:, 1]])
    v, it, rs = m3.gmres(G.flat, sym, bb, np.zeros(2 * nf) if guess is None else guess, tol=ITER[0], m=300); r = np.concatenate([C.r, C.r]); left = np.linalg.norm(r * (bb - G.flat(v))) / (np.linalg.norm(r * bb) or 1.)
    log.append(dict(size=2 * nf, entries=0, factor=int(C.nnz), gb=0, sec=time.time() - t0, left=left, refine=it)); C.free()
    if rs > ITER[0]: print('ALARM: inner solve stopped at %.1e' % rs, flush=True)
    a, b = a.copy(), b.copy(); a[:nf] += v[:nf]; b[:nf] += v[nf:]; return a, b
def solve(G, ra, rb, a, b, log, kry=None, guess=None):
    """direct, refined; a and b hold the told rows"""
    if ITER[0]: return inner(G, ra, rb, a, b, log, guess)
    nf = G.nf; A0, B0 = G(a, b); bb = np.concatenate([(ra - A0)[:nf], (rb - B0)[:nf]]); t0 = time.time(); Z = G.matrix(); dg = Z.diagonal(); r = 1 / np.sqrt(dg); nz = Z.nnz
    if kry: two = (dg[:nf], Z[:nf, nf:].diagonal(), Z[nf:, :nf].diagonal(), dg[nf:])
    Z.data *= np.repeat(r, np.diff(Z.indptr)) * r[Z.indices]
    D = Direct(Z, 1); f = lambda v: r * D(r * v); v = f(bb); it = 0; nb = np.linalg.norm(r * bb) or 1.
    while it < 5:
        res = bb - G.flat(v); left = np.linalg.norm(r * res) / nb
        if left < 1e-12: break
        v = v + f(res); it += 1
    log.append(dict(size=2 * nf, entries=nz, factor=int(D.nnz), gb=D.gb, sec=time.time() - t0, left=left, refine=it)); D.free(); del D, Z
    if left > 1e-9: print('ALARM: stage solved only to %.1e' % left, flush=True)
    if kry: krylov(G, bb, v, r, two, guess, kry, log[-1])
    a, b = a.copy(), b.copy(); a[:nf] += v[:nf]; b[:nf] += v[nf:]; return a, b
def krylov(G, bb, v, r, two, guess, kry, log):
    """the same stage by GMRES with simple helpers; error against the direct answer"""
    nf = G.nf; d00, d01, d10, d11 = two; det = d00 * d11 - d01 * d10
    def jac(x): a, b = x[:nf], x[nf:]; return np.concatenate([(d11 * a - d01 * b) / det, (d00 * b - d10 * a) / det])
    H = {'none (diagonal)': (lambda x: r * r * x, 0), 'pair blocks': (jac, 0)}
    for th in kry:
        t0 = time.time(); C = Chol([(.5, G.Mq[0]), (.5, G.Mq[1])] + [(.5 * th * G.dt, P) for P, y, x in G.T if P.sg > 0], nf); tc = time.time() - t0
        def sym(x, C=C): u = C(np.stack([x[:nf] - x[nf:], x[:nf] + x[nf:]], 1)); return np.concatenate([u[:, 0], u[:, 1]])
        H['one symmetric factor, %g' % th] = (sym, tc)
    log['krylov'] = {}
    for k, (P, tc) in H.items():
        for tol in (1e-6, 1e-10) + ((-1e-6, -1e-9) if 'factor' in k else ()):                # minus: started from nought, not from the line at hand
            t0 = time.time(); x, it, rs = m3.gmres(G.flat, P, bb, np.zeros(2 * nf) if guess is None or tol < 0 else guess, tol=abs(tol), m=200); e = np.linalg.norm((x - v) / r) / np.linalg.norm(v / r)
            log['krylov']['%s, %g' % (k, tol)] = dict(steps=it, left=rs, error=e, sec=time.time() - t0, factor_sec=tc)
            if it >= 200 and tol > 0 and 'factor' not in k: break
def run(p, save=None, state=None):
    t0 = time.time(); ITER[0] = p.get('iter', 0); S = March(p); assert p['scene'].startswith('along') or p.get('price') or p['step'] == 'rad'; dt = p['dt']; n, nf = S.n, S.nf; tl = np.arange(nf, n); eps = 1e-7; kind = p['step']; nu = p.get('mu', 1.)
    A = S.sums(0., 'MK'); dM, dK = A['M'].d.copy(), A['K'].d.copy(); med = np.median(dM[:nf]); dM[dM < 1e-9 * med] = med * 1e-3; dM[nf:] = 0; dK[:nf] = np.maximum(dK[:nf], 1e-3 * np.median(dK[:nf])); dK[nf:] = 0; wM, wK = eps * p.get('wm', 1.) * dM, eps * dK                # wm: test only, strength of the weak law's mass part
    told = lambda v: np.concatenate([np.concatenate([d * v, np.zeros(3)]) for d in S.d]); dot = lambda M, x: x @ (M @ x)
    def sums(t, want, c=None):
        S.cnt.setdefault(want, 0); o = S.sums(t, want, c)
        if 'M' in want: o['M'].d += wM
        if 'K' in want: K = o['K']; K.d = (K.d + wK) * nu; K.U = K.U * nu; K.Ut = K.U.T
        return o
    def sym(parts, rhs, held, log, more=None):
        """symmetric positive solve with held told rows; returns the flow and what the told rows leave over"""
        ts = time.time(); C = Chol(parts, nf); ap = lambda x: sum(f * (P @ x) for f, P in parts); x = np.zeros(n); x[tl] = held
        for _ in range(2): x[:nf] += C((rhs - ap(x))[:nf])
        r = (ap(x) - rhs)[tl]; y = None
        if more is not None:
            y = np.zeros(n)
            for _ in range(2): y[:nf] += C((more - ap(y))[:nf])
        log.append(dict(size=nf, factor=int(C.nnz), sec=time.time() - ts)); C.free(); return x, r, y
    M0 = A['M']; K0 = A['K']; M0.d += wM; K0.d = (K0.d + wK) * nu; K0.U = K0.U * nu; K0.Ut = K0.U.T; x0 = np.zeros(n); al = bl = x0; rate = np.zeros(n); k0 = 0; res = []
    if state:
        z = np.load(state); x0, k0 = z['x0'], int(z['k']); xm = z['xm']
        if 'al' in z: al, bl, rate = z['al'], z['bl'], z['rate']
        else: al, bl, rate = xm, x0, (x0 - xm) / dt
        o = sums(k0 * dt, 'MK'); M0, K0 = o['M'], o['K']
    print(json.dumps(dict(step=kind, unknowns=nf, points=S.npt, knots=S.nknots, sec=round(time.time() - t0, 1))), flush=True); R0 = None
    def resist(K, v, log): x, r, _ = sym([(1., K)], np.zeros(n), told(v), log); return r
    for k in range(k0, p['steps']):
        ts = time.time(); t = k * dt; cnt = dict(S.cnt); vis = S.visits; S.t_ray = S.t_sum = 0.; U, C = [], []; kry = (p.get('kry') or {}).get(str(k)); Va, Vb = V(t), V(t + dt); E0 = .5 * dot(M0, x0); lost = loss = work = 0.; note = {}
        if kind == 'rad':
            av = 2 * (W(t + dt) - W(t)) / dt - Vb; bv = Vb; M1 = sums(t + dt, 'M')['M']; Mq, Kq = [None] * 2, [None] * 2; ya, yb = 2 * bl - al, 0; line = (bl, 2 * bl - al); a = b = None; change = 0.; rh = M0 @ x0
            for ps in range(p.get('passes', 2)):
                T = []
                for i, q in enumerate(SQ):
                    S.vg = av + q * (bv - av); S.slide = W(t) + dt * (q * av + q * q * (bv - av) / 2) - W(t + q * dt)
                    c = line[0] + q * (line[1] - line[0]); c[tl] = told(S.vg)
                    if ps == 0: o = sums(t + q * dt, 'MK'); Mq[i], Kq[i] = o['M'], o['K']
                    T += [(S.sums(t + q * dt, 'N', c)['S'], q, q), (Kq[i], q, 0. if p.get('fault') == 'place' else q)]
                S.vg = None; S.slide = 0.; G = Pair(M0, M1, Mq, T, dt, n, nf); a_, b_ = np.zeros(n), np.zeros(n); a_[tl], b_[tl] = told(av), told(bv)
                a_, b_ = solve(G, rh, np.zeros(n), a_, b_, U, kry if ps else None, None if k == 0 and ps == 0 else np.concatenate([line[0][:nf], line[1][:nf]]))
                if ps: d = b_ - b; change = (dot(M1, d) / dot(M1, b_)) ** .5
                a, b = a_, b_; line = (a, b)
            A0, B0 = G(a, b); ra, rb = (A0 - rh)[tl], B0[tl]; Fm, Fe = (ra + rb) / dt, (4 * rb - 2 * ra) / dt
            if p['scene'] == 'to':             # the closing film in the end reading: its law at the end place less its own straight line from the two inner places
                g = lambda w: S.c0[0, 2] - w - 1; f = [film(g(W(t) + dt * (q * av + q * q * (bv - av) / 2))) * (av + q * (bv - av)) for q in SQ]; l = (1 - SQ[0]) / (SQ[1] - SQ[0]); add = film(g(W(t + dt))) * bv - (l * f[1] + (1 - l) * f[0]); note['film'] = float(add); Fe = Fe + told(1.) * add
            work = ra @ told(av) + rb @ told(bv); lost = .5 * dot(M0, a - x0); loss = .5 * dt * sum(dot(K, a + q * (b - a)) for q, K in zip(SQ, Kq)); al, bl = a, b; x1 = b; note.update(change=change, left=max(u['left'] for u in U)); del G, T, Mq, Kq
        elif kind == 'plain':
            o = sums(t + dt, 'MK'); M1, K1 = o['M'], o['K']; Mq = [None] * 2; line = (x0, 2 * bl - al); rh = M0 @ x0; change = 0.
            for ps in range(2):
                T = []
                for i, q in enumerate(SQ):
                    c = line[0] + q * (line[1] - line[0]); c[tl] = told(V(t + q * dt))
                    if ps == 0: Mq[i] = sums(t + q * dt, 'M')['M']
                    T.append((S.sums(t + q * dt, 'N', c)['S'], q, q))
                G = Pair(M0, M1, Mq, T, dt, n, nf); a, b_ = np.zeros(n), np.zeros(n); a[tl] = b_[tl] = told(Va); a, b_ = solve(G, rh, np.zeros(n), a, b_, U, kry if ps else None, np.concatenate([line[0][:nf], line[1][:nf]])); line = (a, b_)
            A0, B0 = G(a, b_); r1 = (A0 - rh + B0)[tl]; x1, r2, _ = sym([(1., M1), (dt, K1)], M1 @ b_, told(Vb), C); Fm = Fe = (r1 + r2) / dt; work = r1 @ told(Va) + r2 @ told(Vb); lost = .5 * dot(M0, a - x0) + .5 * dot(M1, x1 - b_); loss = dt * dot(K1, x1); al, bl = x0, x1; del G, T, Mq
        else:
            x, y, Mf, tf = x0, bl, M0, t; J = np.zeros(6); s = t
            for j, f in enumerate((7 / 16, 7 / 16, 1 / 8)):
                h = f * dt; e = s + h; last = j == 2; tm = e if last else s + h / 2; z1 = h if last else h / 2; v = told(V(s)); v0 = x[tl]
                dx, rk, _ = sym([(1., Mf)], np.zeros(n), v - v0, C); xk = x + dx; J = J + rk; work += rk @ (v + v0) / 2
                H = tm - tf; Mq, T, cs = [], [], []
                for q in SQ:
                    o = sums(tf + q * H, 'MK'); c, _, _ = sym([(1., o['M']), (q * H, o['K'])], o['M'] @ (y + q * H * rate), told(V(tf + q * H)), C); Mq.append(o['M']); cs.append(c)
                for q, c in zip(SQ, cs): T.append((S.sums(tf + q * H, 'N', c)['S'], q, q))
                o = sums(tm, 'MK'); Mm, Km = o['M'], o['K']; rh = Mf @ xk; G = Pair(Mf, Mm, Mq, T, H, n, nf); a, b = np.zeros(n), np.zeros(n); a[tl] = b[tl] = v; a, b = solve(G, rh, np.zeros(n), a, b, U, kry, np.concatenate([xk[:nf], xk[:nf]]))
                A0, B0 = G(a, b); rc = (A0 - rh + B0)[tl]; J = J + rc; work += rc @ v; lost += .5 * dot(Mf, a - xk); del G, T, Mq
                if p.get('fault') == 'place': Kx = sums(s, 'K')['K']; Kt, Km = Km, Kx
                vm = told(V(tm)); y, rf, ra = sym([(1., Mm), (z1, Km)], Mm @ b, vm, C, Mm @ (b - xk)); rate = ra / H; J = J + h / z1 * rf; work += h / z1 * rf @ vm; loss += h * dot(Kt if p.get('fault') == 'place' else Km, y)
                if last: lost += .5 * dot(Mm, y - b); x = y
                else: x = 2 * y - b
                if p.get('R'):
                    if R0 is None: R0 = resist(K0, 1., C)
                    Rm = resist(Km, 1., C); Rh = resist(sums(s + h / 2, 'K')['K'], 1., C) if last else Rm; Re = Rm if last else resist(sums(e, 'K')['K'], 1., C); d = h * ((R0 + 4 * Rh + Re) / 6 - Rm) * V(tm); J = J + d; note['way'] = note.get('way', 0) + float(np.abs(d).max() / dt); R0 = Re
                Mf, tf, s = Mm, tm, e
            M1, x1 = Mm, x; Fm, Fe = J / dt, rc / H + rf / z1; al, bl = x0, y; note['left'] = max(u['left'] for u in U)
        E1 = .5 * dot(M1, x1); o = dict(t=t + dt, Eweak=.5 * wM @ (x1 * x1), F=Fm.tolist(), F_end=Fe.tolist(), F_mean=Fm.tolist(), E=E1 - .5 * wM @ (x1 * x1), loss=loss, lost=lost, work=work, shut=E1 - E0 + loss + lost - work, gap=float(S.place(t + dt)[0, 2] - 1 if S.floor else np.linalg.norm(S.place(t + dt)[1] - S.place(t + dt)[0]) - 2), npt=S.npt, sec=time.time() - ts, s_ray=S.t_ray, s_sum=S.t_sum, s_uns=sum(u['sec'] for u in U), s_sym=sum(u['sec'] for u in C), sums={q: S.cnt[q] - cnt.get(q, 0) for q in S.cnt if S.cnt[q] - cnt.get(q, 0)}, visits=S.visits - vis, uns=U, sym=C, mem=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, **note)
        assert np.isfinite(E1); res.append(o); print(json.dumps({a: ([float('%.6g' % q) for q in b] if isinstance(b, list) and b and isinstance(b[0], float) else float('%.5g' % b) if isinstance(b, float) else b) for a, b in o.items() if a not in ('uns', 'sym', 'F')}), 'inner', [u['refine'] for u in U], 'unsymmetric %d x %.3g, symmetric %d x %.3g' % (len(U), U[-1]['factor'], len(C), C[-1]['factor'] if C else 0), flush=True)
        for u in U:
            for a, b in u.get('krylov', {}).items(): print('   ', a, {q: float('%.2g' % w) for q, w in b.items()}, flush=True)
        x0, M0 = x1, M1
        if save: json.dump(dict(p, unk=nf, rows=res, cnt=S.cnt, visits=S.visits), open(save, 'w'), default=float)
        if p.get('keep'): np.savez(p['keep'], x0=x0, xm=al, al=al, bl=bl, rate=rate, k=k + 1)
        if p.get('wall') and time.time() - t0 > p['wall']: print('STOP: time limit, state kept', flush=True); break
    return res
if __name__ == '__main__': run(json.loads(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else None, sys.argv[3] if len(sys.argv) > 3 and os.path.exists(sys.argv[3]) else None)
