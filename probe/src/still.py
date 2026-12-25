"""statics: still.py KIND SEED N out.json   kinds: drag, film, slot, wedge, seal, solve, energy, turn"""
from mot import *
from scipy.linalg import eigh, lu_factor, lu_solve
def rowmin(F):
    """least singular number of the rows, velocity energy against the rows' own mass (constants out), squared"""
    ro = [k for q, k in F.rw.items()]; nl = 3 * len(F.B); n = len(F.ix); B1 = (F.BX * F.sc)[:, nl:n]; B2 = (F.BY * F.sc)[:, nl:n]
    from scipy.linalg import solve
    A = B1 @ solve(F.Kf, B1.T, assume_a='pos') + B2 @ solve(F.Kf, B2.T, assume_a='pos')
    G = gram(F); w = eigh(.5 * (A + A.T), G + 1e-14 * np.diag(np.diag(G)), eigvals_only=True); return w[:4].tolist()
def gram(F):
    n = len(F.rw); G = np.zeros((n, n))
    for (i, j), t in F.T.items():
        x, W = F.points(i, j); c = .5 * (t['lo'] + t['hi']); a = .5 * (t['hi'] - t['lo']); z = (x - c) / a
        q = [np.stack([np.ones(len(x)), z[:, 0], z[:, 1]], 1) / np.sqrt(t['ar'])]; id_ = [F.rw['T', i, j, m] for m in range(3)]
        if (i, j) in F.pair:
            p = F.pair[i, j]; pl = F.pl[0].plate; y = F.offs(p['dv'], x); beh = np.ones(len(x), bool)
            for n_, c_ in p['hp']: beh &= x @ n_ >= c_
            S = p['A']['ar'] + p['B']['ar']; al = p['A']['ar'] / S; Q = 0
            for bx, m, f in ((p['A'], beh & (y > 0), 1 - al), (p['B'], beh & (y < 0), -al)):
                c = .5 * (bx['lo'] + bx['hi']); a = .5 * (bx['hi'] - bx['lo']); z = (x - c) / a
                Q = Q + np.stack([np.ones(len(x)), z[:, 0], z[:, 1]], 1) * (m * f)[:, None]
            q.append(Q / np.sqrt(al * (1 - al) * S)); id_ += [F.rw['D', i, j, m] for m in range(3)]
        q = np.concatenate(q, 1); G[np.ix_(id_, id_)] += (q * W[:, None]).T @ q
    return G
def steps(F, tol=1e-8, seed=0):
    """GMRES steps with one sweep of patches (the rows of the 2 x 2 cells round a lattice point and every function they see); a measure of the form, not of a real solver"""
    nl = 3 * len(F.B); n = len(F.ix) - nl; m = len(F.rw); B1 = (F.BX * F.sc)[:, nl:]; B2 = (F.BY * F.sc)[:, nl:]
    A = np.zeros((2 * n + m, 2 * n + m)); A[:n, :n] = F.Kf; A[n:2 * n, n:2 * n] = F.Kf; A[2 * n:, :n] = B1; A[2 * n:, n:2 * n] = B2; A[:2 * n, 2 * n:] = A[2 * n:, :2 * n].T
    P = []
    for i in range(1, F.N):
        for j in range(1, F.M):
            r = np.array([k for q, k in F.rw.items() if i - 1 <= q[1] <= i and j - 1 <= q[2] <= j])
            if len(r) == 0: continue
            v = np.nonzero((np.abs(B1[r]) + np.abs(B2[r])).max(0) > 1e-14)[0]; d = np.concatenate([v, v + n, r + 2 * n])
            M = A[np.ix_(d, d)].copy(); M[np.arange(2 * len(v), len(d)), np.arange(2 * len(v), len(d))] -= 1e-12
            P.append((d, lu_factor(M)))
    def pre(b):
        x = np.zeros_like(b)
        for d, lu in P: x[d] += lu_solve(lu, b[d] - A[d] @ x)
        return x
    rng = np.random.default_rng(seed); x0 = rng.normal(size=len(A)); x0[2 * n:] = 0; b = A @ x0; Q = [pre(b)]; be = np.linalg.norm(Q[0]); Q[0] /= be; Hs = []
    for k in range(1, 200):
        w = pre(A @ Q[-1]); h = np.zeros(k + 1)
        for _ in range(2):
            c = np.array([q @ w for q in Q]); h[:k] += c; w = w - np.stack(Q, 1) @ c
        h[k] = np.linalg.norm(w); Hs.append(h); M = np.zeros((k + 1, k))
        for a, c in enumerate(Hs): M[:len(c), a] = c
        e = np.zeros(k + 1); e[0] = be; y = np.linalg.lstsq(M, e, rcond=None)[0]; r = np.linalg.norm(M @ y - e) / be
        if r < tol: return k
        Q.append(w / h[k])
    return 200
def pose(rng, thin):
    N = 8; U = (1, rng.uniform(-1, 1), 0)
    if thin: 
        N, f = scene('end', rng); return f(.5)
    k = rng.integers(3); c = rng.uniform(3, 5, 2); th = rng.uniform(0, 1.57)
    return [box(*c, *rng.uniform(.6, 1.4, 2), th, U)] if k else [ngon(*c, rng.uniform(.7, 1.4), 24, th, U)]
def big(B, m):
    r = []
    for b in B:
        r.append(Body(b.V * m, b.U) if b.plate is None else plate(b.plate['p'] * m, b.plate['q'] * m, b.plate['t'] * m, b.U))
    return r
if __name__ == '__main__':
    kind, seed, num, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; rng = np.random.default_rng([seed, sum(map(ord, kind))]); res = []; t0 = time.time()
    def put(r): res.append(r); json.dump(res, open(out, 'w')); print(json.dumps(r)[:400], round(time.time() - t0), flush=True)
    for k in range(num):
        if kind in ('drag', 'dragthin'):
            B = pose(rng, kind == 'dragthin'); fm = ('S', 'R') if kind == 'dragthin' else ('P', 'Po'); r = {}
            for m in (1, 2, 4):
                for g in fm:
                    F = run(8 * m, 8 * m, big(B, m), g); r[f'{g}{m}'] = F.force[0].tolist(); r[f'n{g}{m}'] = F.nf
            put(dict(kind=kind, F=r))
        if kind == 'film':            # two blocks, parallel faces, any angle to the lattice; one moves towards / along the other
            a = rng.uniform(0, 1.57) if k % 3 else 0.; L = rng.uniform(1.8, 2.6); c = np.array([4., 4.]) + rng.uniform(-.3, .3, 2); n = np.array([-np.sin(a), np.cos(a)]); t = np.array([np.cos(a), np.sin(a)])
            for g in (1., .3, .1, .03, .01, .003, .001):
                r = {}
                for nm, u in (('sq', -n), ('sl', t)):
                    B = [box(*(c + n * (.5 + g / 2)), L / 2, .5, a, (*u, 0)), box(*(c - n * (.5 + g / 2)), L / 2 + .3, .5, a)]
                    for fm in ('P', 'Po'):
                        F = run(8, 8, B, fm); r[nm + fm] = float(F.force[0][:2] @ u)
                        if nm == 'sq': r['eig' + fm] = float(np.linalg.eigvalsh(F.Kf)[0]); r['row' + fm] = rowmin(F); r['rr' + fm] = float(F.rowres)
                    if g > .2 and k < 4: r[nm + 'ref'] = float(run(32, 32, big(B, 4), 'P').force[0][:2] @ u)
                put(dict(kind=kind, a=a, g=g, L=L, law=dict(sq=L**3 / g**3, sl=L / g), F=r))
        if kind == 'slot': setng(16)
        if kind in ('slot', 'wedge'):   # a body fills the channel but for openings o at both walls and is pushed along
            for o in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
                r = {}; y = 4 + rng.uniform(-.5, .5) if o == 1e-1 else y; l = rng.uniform(.5, 1.) if o == 1e-1 else l
                B = [box(2., y, 2 - o, l, 0., (0, 1, 0))] if kind == 'slot' else [Body(np.array([[o, y], [2, y - 2 * l], [4 - o, y], [2, y + 2 * l]]), (0, 1, 0))]
                for fm in ('P', 'Po'):
                    try: F = run(4, 8, B, fm); r[fm] = F.force[0].tolist(); r['eig' + fm] = float(np.linalg.eigvalsh(F.Kf)[0]); r['row' + fm] = rowmin(F); r['rr' + fm] = float(F.rowres)
                    except Exception as e: r[fm] = repr(e)[:80]
                put(dict(kind=kind, o=o, l=l, law=12 * (2 - o)**2 * 2 * 2 * l / o**3, F=r))
        if kind == 'seal':            # a thin plate from the top comes down on the box's floor; a block is dragged on one side
            th = rng.uniform(-.7, .7) if k % 3 else 0.; t = float(10**rng.uniform(-2, -.7)); d = np.array([np.sin(th), -np.cos(th)]); n = np.array([-d[1], d[0]]); x0 = 4 + rng.uniform(-.5, .5)
            U = rng.normal(size=2); U /= np.hypot(*U); mv = box(*(np.array([x0, 1.2]) - 1.7 * d * 0 + np.array([-1.9 + 1.2 * np.tan(-th) * 0, 0]) + rng.uniform(-.1, .1, 2)), .5, .5, rng.uniform(0, 1.5), (*U, 0))
            def pl(g):
                q = np.array([x0, 0.]); lo = min((q + s * n * t / 2)[1] for s in (1, -1)); q = q + d * (lo - g) / np.cos(th); return plate(q - 12 * d, q, t)
            for fm in ('S', 'R0', 'R'):
                y = []
                for g in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, -1e-7, -1e-6, -1e-5):
                    F = Form(8, 8, [mv, pl(g)], **FORMS[fm]); F.assemble(); F.solve(rowridge=0. if fm == 'S' and g > 0 else 1e-13); y.append(F.force[0].tolist() + [float(F.rowres)])
                put(dict(kind=kind, th=th, t=t, form=fm, F=y))
        if kind == 'solve':
            r = {}
            for thin in (0, 1):
                B = pose(rng, thin)
                for fm in (('S', 'R') if thin else ('P', 'Po')): F = run(8, 8, B, fm); r[fm] = steps(F); r['row' + fm] = rowmin(F); r['eig' + fm] = float(np.linalg.eigvalsh(F.Kf)[0]); r['n' + fm] = [F.nf, F.nr]
            put(dict(kind=kind, F=r))
        if kind == 'energy':          # geometry moves, walls at rest: the kinetic energy may only fall
            for Re in (1, 1000):
                for fm in ('P', 'Po') if k % 2 == 0 else ('S', 'R'):
                    N, f = mscene('gen' if k % 2 == 0 else 'plate', np.random.default_rng([seed, k])); d = 1 / 64; e = []; old = None
                    for s in range(80):
                        B = f(s * d)
                        if s:
                            for b in B: b.U = np.zeros(3)
                        F = Form(N, N, B, **FORMS[fm])
                        if old is None: F.assemble()
                        else: F.assemble(re=Re / d, old=old); 
                        if old is not None: ea = F.ed / (Re / d)
                        F.solve(); M = 0.
                        for c in F.T:
                            x, W = F.points(*c); v, _ = F.field(F.u, *c, x); M += (W * (v**2).sum(1)).sum()
                        e.append((M, ea if old is not None else None)); old = (F, F.u)
                    put(dict(kind=kind, Re=Re, form=fm, e=e))
        if kind.startswith('turn'):   # one full turn: turnP, turnPo, turnS, turnR ; num = steps
            fm = kind[4:]; Re = 100.; n = num; old = None; y = []; w = 1.; t = 2 * np.pi / n
            for s in range(n + 1):
                a = .1 + s * t; c = np.array([4.03, 4.11]) + .4 * np.array([np.cos(a), np.sin(a)]); U = (-.4 * np.sin(a), .4 * np.cos(a), 1.)
                if fm in 'PPo': B = [box(*c, 1.4, .9, a, U)]
                else: e = np.array([np.cos(a), np.sin(a)]); B = [plate(c - 1.3 * e, c + 1.3 * e, .03, U)]
                F = Form(8, 8, B, **FORMS[fm])
                if old is None: F.assemble()
                else: F.assemble(re=Re / t, old=old, conv=Re)
                F.solve(); y.append(F.force[0].tolist() + [float(F.rowres), F.nf, F.nr, len(F.T), len(F.pair)]); old = (F, F.u)
                if s % 40 == 0: json.dump(dict(form=fm, n=n, F=y), open(out, 'w')); print(s, y[-1], round(time.time() - t0), flush=True)
            json.dump(dict(form=fm, n=n, F=y), open(out, 'w')); break
