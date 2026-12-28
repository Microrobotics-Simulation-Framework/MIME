"""mac.py OUT key=value: a level box in a box room, one implicit step from still fluid (k2 = density/step; 0 = slow flow), staggered boxes with graded spacing.
The body's centre lies on the middle planes x = 0 and y = 0: a quarter is solved. Motion along z or x. Each speed component has its own symmetric matrix; pressure by conjugate steps.
Power at unit speed = force (gradient form; equal to the stress form for a push)."""
import sys, json, time, itertools, resource
import numpy as np, scipy.sparse as sp


class Chol:
    def __init__(s, A):
        import pypardiso; s.p = pypardiso.PyPardisoSolver(mtype=2); s.U = sp.triu(A, format='csr'); s.U.sort_indices(); s.p.factorize(s.U)
    def __call__(s, b): return s.p.solve(s.U, b)
    def free(s): s.p.free_memory(everything=True); s.U = None


def seg(L, m, d0, ends):
    """m intervals on [0, L], widths growing by a fixed smooth map from about d0 at the marked ends (d0: width for m = 8 a half)"""
    if ends == 'both': x = seg(L / 2, m // 2, d0, 'lo'); return np.concatenate([x, (L - x[::-1])[1:]])
    lo, hi = 1e-6, 30.
    if d0 * 8 >= L: b = 1e-6
    else:
        for _ in range(100):
            b = (lo + hi) / 2
            if L * np.expm1(b / 8) / np.expm1(b) > d0: lo = b
            else: hi = b
    t = np.arange(m + 1) / m; x = L * np.expm1(b * t) / np.expm1(b); return x if ends == 'lo' else L - x[::-1]


def solve(half, room, gap, k2, axis, lev, d0, tol=1e-10, steps=1):
    """half: half sizes; room: (half width x, half width y, height z); gap: under the body; lev: intervals a half segment"""
    a, b, c = half; X, Y, Z = room; m = lev; j = lambda *q: np.concatenate([q[0]] + [p[1:] for p in q[1:]]); f = lambda L: min(d0, L / 8)
    g = [j(seg(a, m, f(a), 'hi'), a + seg(X - a, 2 * m, f((X - a) / 2), 'both')), j(seg(b, m, f(b), 'hi'), b + seg(Y - b, 2 * m, f((Y - b) / 2), 'both')), j(seg(gap, 2 * m, f(gap / 2), 'both'), gap + seg(2 * c, 2 * m, f(c), 'both'), gap + 2 * c + seg(Z - gap - 2 * c, 2 * m, f((Z - gap - 2 * c) / 2), 'both'))]
    d = [np.diff(q) for q in g]; n = tuple(len(q) for q in d); mid = [(q[1:] + q[:-1]) / 2 for q in g]; C = np.meshgrid(*mid, indexing='ij'); solid = (C[0] < a) & (C[1] < b) & (C[2] > gap) & (C[2] < gap + 2 * c); D = np.meshgrid(*d, indexing='ij'); vol = D[0] * D[1] * D[2]
    V = np.zeros(3); V[axis] = 1.; free_tan = lambda pl, k: (pl in (0, 1)) and not (pl == axis)       # plane x = 0 / y = 0: mirror (speeds along it free) unless the motion crosses it
    A, B, U0, Fr, Kfull = [], [], [], [], []; fl = ~solid; cid = -np.ones(n, int); cid[fl] = np.arange(fl.sum()); t0 = time.time()
    for q in range(3):
        shp = tuple(n[l] + (l == q) for l in range(3)); num = np.arange(np.prod(shp)).reshape(shp); N = num.size; lo = tuple(slice(0, n[l]) if l == q else slice(None) for l in range(3)); hi = tuple(slice(1, None) if l == q else slice(None) for l in range(3)); nl, nh = num[lo], num[hi]
        I, J, W = [], [], []; dia = np.zeros(N); mass = np.zeros(N); val = np.zeros(N); fix = np.zeros(N, bool)
        def link(p, r, w): I.append(p.ravel()); J.append(r.ravel()); W.append(w.ravel())
        w = np.where(fl, vol / D[q] ** 2, 0); link(nl[fl], nh[fl], w[fl])
        for h in (nl, nh): np.add.at(mass, h[fl], vol[fl] / 2); fix[h[solid]] = True; val[h[solid]] = V[q]
        for l in range(3):
            if l == q: continue
            s0 = tuple(slice(0, n[l] - 1) if p == l else slice(None) for p in range(3)); s1 = tuple(slice(1, None) if p == l else slice(None) for p in range(3)); both = fl[s0] & fl[s1]; one = fl[s0] ^ fl[s1]; ar = vol[s0] / D[l][s0] / 2; dd = np.where(both, (D[l][s0] + D[l][s1]) / 2, np.where(fl[s0], D[l][s0], D[l][s1]) / 2); k = both | one
            for h in (nl, nh): link(h[s0][k], h[s1][k], (ar / dd)[k])
            for e, z in ((0, 0), (n[l] - 1, 1)):
                if z == 0 and free_tan(l, q): continue
                s2 = tuple(slice(e, e + 1) if p == l else slice(None) for p in range(3)); k = fl[s2]
                for h in (nl, nh): np.add.at(dia, h[s2][k], (vol[s2] / D[l][s2] / 2 / (D[l][s2] / 2))[k])
        end = tuple(slice(-1, None) if l == q else slice(None) for l in range(3)); fix[num[end].ravel()] = True; st = tuple(slice(0, 1) if l == q else slice(None) for l in range(3))
        if not (q == axis and q < 2): fix[num[st].ravel()] = True
        I, J, W = map(np.concatenate, (I, J, W)); K = sp.coo_matrix((np.concatenate([W, W, -W, -W]), (np.concatenate([I, J, I, J]), np.concatenate([I, J, J, I]))), (N, N)).tocsr() + sp.diags(dia + k2 * mass); fr = np.flatnonzero(~fix & (mass > 0))
        ar = (vol / D[q])[fl]; Bq = sp.coo_matrix((np.concatenate([ar, -ar]), (np.concatenate([cid[fl]] * 2), np.concatenate([nh[fl], nl[fl]]))), (fl.sum(), N)).tocsr()
        Kfull.append(K); U0.append(val); Fr.append(fr); A.append(Chol(K[fr][:, fr].tocsr())); B.append((Bq, Bq[:, fr], mass[fr], mass))
    vf = vol[fl]; Lp = None
    if k2: P = sum(b_[1] @ sp.diags(1 / b_[2]) @ b_[1].T for b_ in B).tocsr(); P = P + sp.diags(1e-12 * P.diagonal()); Lp = Chol(P.tocsr())
    null = axis == 2; pr = lambda x: x - (x @ vf / vf.sum() if False else x.mean()) if null else x
    prec = lambda r: pr(r / vf + (k2 * Lp(r) if k2 else 0)); w0 = [np.zeros(len(u)) for u in U0]; Fs = []; tot = 0
    for _ in range(steps):                                          # the body keeps its place, its speed is 1 from the first step on
        f0 = [-(K @ u)[fr] + k2 * (b_[3] * o)[fr] for K, u, fr, b_, o in zip(Kfull, U0, Fr, B, w0)]; x0 = [s(f) for s, f in zip(A, f0)]; r = sum(b_[1] @ x for b_, x in zip(B, x0)) + sum(b_[0] @ u for b_, u in zip(B, U0)); r = pr(r)
        p = np.zeros(len(vf)); z = prec(r); s = z.copy(); rz = rz0 = r @ z; it = 0
        while rz > tol ** 2 * rz0 and it < 600: y = sum(b_[1] @ a_(b_[1].T @ s) for a_, b_ in zip(A, B)); al = rz / (s @ y); p += al * s; r = pr(r - al * y); z = prec(r); rn = r @ z; s = z + rn / rz * s; rz = rn; it += 1
        E = 0.; w1 = []
        for K, u, fr, x, a_, b_, o in zip(Kfull, U0, Fr, x0, A, B, w0): w = u.copy(); w[fr] = x - a_(b_[1].T @ p); E += w @ (K @ w) - k2 * w @ (b_[3] * o); w1.append(w)
        Fs.append(4 * float(E)); w0 = w1; tot += it
    for q in A + ([Lp] if Lp else []): q.free()
    return dict(F=Fs[0], Fs=Fs, cells=int(fl.sum()), it=tot, sec=time.time() - t0, peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)


if __name__ == '__main__':
    a = dict(half='.75,.6,.5', room='2.5,2,4', gaps='1', k2='0', axes='2', lev='6,8,12', d0='.01', steps='1'); a.update(q.split('=', 1) for q in sys.argv[2:]); v = lambda t: [float(x) for x in a[t].split(',')]; out = []
    for gap, k2, ax, m in itertools.product(v('gaps'), v('k2'), v('axes'), v('lev')):
        o = dict(half=v('half'), room=v('room'), gap=gap, k2=k2, axis=int(ax), lev=int(m), **solve(v('half'), v('room'), gap, k2, int(ax), int(m), float(a['d0']), steps=int(a['steps']))); out.append(o); json.dump(out, open(sys.argv[1], 'w')); print(o, flush=True)
