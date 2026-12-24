import numpy as np, sys, time, json, fc, poses
from solve import cg
O3 = fc.O3

def say(f, *a):
    s = ' '.join((str(x) for x in a))
    print(s, flush=True)
    open(f, 'a').write(s + '\n')

def load(S, seed=5):
    nk = S.Dh.shape[0] - S.nrow
    xi = np.zeros(S.Dh.shape[0])
    xi[:nk] = np.random.default_rng(seed).standard_normal(nk)
    return S.Dht @ xi

def kap(S, br, maxit=40):
    try:
        x, it, k, hist = cg(S.H, S.cycle, br, maxit=maxit)
        return 'CG %d kappa %.2f last %.1e' % (it, k, hist[-1])
    except Exception as e:
        return 'CG failed ' + type(e).__name__

def sdist(S, X):
    return np.minimum(np.linalg.norm(X - S.C[0], axis=-1) - S.R[0], S.R[1] - np.linalg.norm(X - S.C[1], axis=-1))

def nodes(S):
    g = S.act
    lev = np.searchsorted(S.sz, g, 'right') - 1
    pos = np.empty((len(g), 3))
    for k in range(S.L + 1):
        q = lev == k
        nn = np.array(np.unravel_index((g[q] - S.sz[k]) // 3, S.sh[k])).T - 1
        pos[q] = S.org + S.h0 / 2 ** k * (S.o[k] + nn / 2)
    return (lev, pos, sdist(S, pos))

def twostars(S, k, pred):
    o = S.o[k] // 2 - S.o[k - 1]
    m = S.n[k] // 2
    v = np.argwhere(np.ones((m + 1,) * 3, bool))
    out = []
    for c in v:
        if not pred(S.org + S.h0 / 2 ** (k - 1) * (c + S.o[k] // 2), c, m):
            continue
        A_ = np.ravel_multi_index(tuple((2 * (c + o)[d] + O3[:, d] for d in range(3))), S.sh[k - 1])
        q = [(3 * A_[:, None] + np.arange(3)).ravel() + S.sz[k - 1]]
        cen = 4 * (c + S.o[k] // 2) - 2 * S.o[k]
        f = cen[None] + np.argwhere(np.ones((7,) * 3, bool)) - 3
        f = f[((f >= 0) & (f <= 2 * S.n[k])).all(1)]
        f = f[(f % 2).any(1)]
        if len(f):
            F_ = np.ravel_multi_index(tuple((f[:, d] + 1 for d in range(3))), S.sh[k])
            q.append((3 * F_[:, None] + np.arange(3)).ravel() + S.sz[k])
        q = S.inv[np.concatenate(q)]
        q = q[q >= 0]
        if len(q):
            out.append(q.astype(np.int64))
    return out

def mode(S, br, nit, f, cyc=None):
    cyc = cyc or S.cycle
    e = cyc(br)
    for i in range(nit):
        He = S.H(e)
        en = e @ He
        e /= np.sqrt(en)
        He /= np.sqrt(en)
        z = cyc(He)
        lam = He @ z
        e = e - z
        if i % 20 == 19 or i == nit - 1:
            say(f, '   power step', i + 1, 'Rayleigh quotient of M H %.3e' % lam)
    return e / np.sqrt(e @ S.H(e))

def anatomy(S, e, f):
    lev, pos, sd = nodes(S)
    h1 = S.h0 / 2
    y = S.Dh @ e
    tot = y @ y
    en = np.array([y[a:b] @ y[a:b] for a, b in S.rowof]) / tot
    lv = np.array([K for K, x in S.leaf])
    X = np.array([S.org + S.h0 / 2 ** K * (np.array(x) + 0.5) for K, x in S.leaf])
    hk = S.h0 / 2.0 ** lv
    cut = S.piv[:, 0] < (1 - 1e-09) * hk ** 3
    loc = np.array([np.array(x) - S.o[K] for K, x in S.leaf])
    nK = np.array([S.n[K] for K in lv])
    edge = (lv > 0) & (np.minimum(loc.min(1), (nK[:, None] - 1 - loc).min(1)) == 0)
    sdl = sdist(S, X)
    say(f, '   strain share %.4f; energy by leaf level' % en.sum(), [round(float(en[lv == k].sum()), 4) for k in range(S.L + 1)])
    for nm, q in (('level>0 edge cut', (lv > 0) & edge & cut), ('level>0 edge whole', (lv > 0) & edge & ~cut), ('level>0 inner cut', (lv > 0) & ~edge & cut), ('level>0 inner whole', (lv > 0) & ~edge & ~cut), ('level 0 cut', (lv == 0) & cut), ('level 0 whole', (lv == 0) & ~cut)):
        say(f, '   leaves %-20s n %5d energy %.4f' % (nm, q.sum(), en[q].sum()))
    for lo, hi in ((-9, 0.5), (0.5, 1), (1, 2), (2, 99)):
        q = (sdl / S.h0 >= lo) & (sdl / S.h0 < hi) & (lv > 0)
        say(f, '   refined leaves with centre %.1f to %.1f h0 from a surface: n %5d energy %.4f' % (lo, hi, q.sum(), en[q].sum()))
    c2 = e ** 2 * S.diag
    c2 /= c2.sum()
    say(f, '   coefficient share (scaled by diag) by level', [round(float(c2[lev == k].sum()), 4) for k in range(S.L + 1)])
    for nm, q in (('solid deeper than h1', sd < -h1), ('solid within h1', (sd >= -h1) & (sd < 0)), ('fluid within h1', (sd >= 0) & (sd < h1)), ('fluid h1 to h0', (sd >= h1) & (sd < 2 * h1)), ('fluid beyond h0', sd >= 2 * h1)):
        say(f, '   level-0 nodes %-22s n %5d coefficient share %.4f' % (nm, (q & (lev == 0)).sum() // 3, c2[q & (lev == 0)].sum()))

def angles(S, f):
    n0 = S.n0act
    lev, pos, sd = nodes(S)
    h1 = S.h0 / 2
    D1 = S.Dh[:, n0:].tocsr()
    rs = np.flatnonzero(np.diff(D1.indptr) > 0)
    A1 = D1[rs].toarray()
    A1 /= np.linalg.norm(A1, axis=0)
    t = time.time()
    Q, R = np.linalg.qr(A1)
    say(f, '   QR %d x %d, %.0f s, least |R_ii| %.1e' % (*A1.shape, time.time() - t, np.abs(np.diag(R)).min()))
    D0 = S.Dh[:, :n0].tocsc()
    c2 = ((Q.T @ D0[rs].toarray()) ** 2).sum(0) / S.diag[:n0]
    sd0 = sd[:n0]
    touch = np.asarray(abs(D0[rs]).sum(0)).ravel() > 0
    for nm, q in (('solid deeper than h1', sd0 < -h1), ('solid within h1', (sd0 >= -h1) & (sd0 < 0)), ('fluid within h1', (sd0 >= 0) & (sd0 < h1)), ('fluid h1 to h0', (sd0 >= h1) & (sd0 < 2 * h1)), ('fluid beyond h0', sd0 >= 2 * h1)):
        v = c2[q & touch]
        if len(v):
            say(f, '   level-0 unknowns touching refined leaves, %-22s n %5d  cos^2: median %.5f  max %.7f  above 0.99: %d  above 0.999: %d' % (nm, len(v), np.median(v), v.max(), (v > 0.99).sum(), (v > 0.999).sum()))
    return c2

def rig(kind, L=1, m=2.0, r=100.0, gen=0, lkm='form', h=2.0, pose=3, ecc=3.9, log=None):
    lk = [h / 2 ** k for k in range(L + 1)] if lkm == 'form' else [h] * (L + 1)
    t = time.time()
    if kind == 'body':
        O, Dd = poses.poses()
        off, d = (O[pose], Dd[pose])
        mid = off + (ecc + 3 + (4 - ecc) / 2) * d
        S = fc.Rig(3, 7, ecc, off, d, h, [(mid, m * h / 2 ** k) for k in range(1, L + 1)], lk, r, gen)
    elif kind == 'nobody':
        S = fc.Rig(0.001, 10000.0, 0, np.array([900.0, 0, 0]), np.array([1.0, 0, 0]), h, [(np.zeros(3), m * h / 2 ** k) for k in range(1, L + 1)], lk, r, gen, phi=2, dbox=1)
    elif kind == 'far':
        S = fc.Rig(3, 10000.0, 0, np.array([-4.3, 0.2, 0.1]), np.array([1.0, 0, 0]), h, [(np.array([4.0, 0, 0]), m * h / 2 ** k) for k in range(1, L + 1)], lk, r, gen, phi=3, dbox=1)
    elif kind == 'hold':
        S = fc.Rig(3, 10000.0, 0, np.array([0.3, 0.2, 0.1]), np.array([1.0, 0, 0]), h, [(np.zeros(3), m * h / 2 ** k) for k in range(1, L + 1)], lk, r, gen, phi=3, dbox=1)
    if log:
        say(log, kind, 'L', L, 'm', m, 'r', r, 'gen', gen, lkm, 'ndof', S.ndof, 'leaves', S.nleaf, 'n', S.n, 'rig %.0f s' % (time.time() - t))
    return S
if __name__ == '__main__':
    case = sys.argv[1]
    f = 'out/%s.log' % case
    a = sys.argv[2:]
    if case == 'n12':
        for r in [float(a[2])] if len(a) > 2 else (0.0, 100.0):
            S = rig('nobody', int(a[0]), 4.0, r, int(a[1]), log=f)
            br = load(S)
            S.setup('cell+star')
            say(f, '  N1/N2 no body L', a[0], 'gen', a[1], 'r', r, kap(S, br))
    if case == 'n3':
        S = rig('body', 1, 2.0, 0.0, log=f)
        br = load(S)
        S.setup('cell+star')
        say(f, '  N3 body FORM pose 3 m 2 r 0:', kap(S, br))
    if case == 'n0':
        S = rig('body', 1, 4.0, 100.0, log=f)
        br = load(S)
        S.setup('cell+star')
        say(f, '  N0 body FORM pose 3 m 4 r 100:', kap(S, br))
    if case == 'n4':
        r = float(a[0]) if a else 100.0
        S = rig('far', 1, 2.0, r, log=f)
        br = load(S)
        S.setup('cell+star')
        say(f, '  N4 sphere only, region in plain fluid, r', r, ':', kap(S, br))
    if case == 'n5':
        r = float(a[1]) if len(a) > 1 else 100.0
        S = rig('hold', 1, 6.0, r, log=f)
        br = load(S)
        t = time.time()
        S.setup('cell+star')
        say(f, '  N5 sphere only, region holds the sphere, r', r, ':', kap(S, br), 'setup+cg %.0f s' % (time.time() - t))
        e = mode(S, br, int(a[0]), f)
        np.save('out/n5_mode.npy', e)
        anatomy(S, e, f)
    if case == 'n5i':
        S = rig('hold', 1, 6.0, 100.0, log=f)
        br = load(S)
        near = lambda X, c, m: abs(np.linalg.norm(X - S.C[0]) - 3) < 2 * S.h0
        for nm, pr in (('I near the sphere', near), ('II the others', lambda X, c, m: not near(X, c, m))):
            ex = twostars(S, 1, pr)
            S.setup('cell+star', extra={1: ex})
            say(f, '  N5 two-level stars only at set', nm, 'n', len(ex), 'largest', max((len(q) for q in ex)), ':', kap(S, br))
    if case == 'p3':
        r = float(a[2]) if len(a) > 2 else 100.0
        S = rig('body', 1, float(a[0]), r, log=f)
        br = load(S)
        S.setup('cell+star')
        say(f, '  pose 3 m', a[0], 'r', r, kap(S, br))
        e = mode(S, br, int(a[1]), f)
        anatomy(S, e, f)
        if float(a[0]) <= 2:
            angles(S, f)
    if case == 'da':
        import dev
        kind, L, m, r, ratio = (a[0], int(a[1]), float(a[2]), float(a[3]), int(a[4]))
        pose = int(a[5]) if len(a) > 5 else 3
        closed = int(a[6]) if len(a) > 6 else 0
        S = rig(kind, L, m, r, pose=pose, log=f)
        br = load(S)
        md = {'body': 0, 'nobody': 2, 'hold': 3, 'far': 3}[kind]
        t = time.time()
        Gn = dev.Gen(S, 'cell+star', md, ratio, closed=closed)
        try:
            x, it, k, hist = cg(S.H, Gn.cycle, br, maxit=40)
            res = 'CG %d kappa %.2f last %.1e' % (it, k, hist[-1])
        except Exception as e:
            res = 'CG failed ' + type(e).__name__
        say(f, '  device (a)', kind, 'pose', pose, 'L', L, 'm', m, 'r', r, 'ratio', ratio, 'closed', closed, '| psi columns a level', Gn.added, 'exactly zero', Gn.nzero, 'patches', S.npatch, 'pivot %.1e' % S.pmin[0], '|', res, '| %.0f s' % (time.time() - t))
    if case == 'psi':
        import dev
        S = rig('body', 1, 2.0, float(a[0]), log=f)
        n0 = S.n0act
        G, inv, added = dev.build_G(S, 0, int(a[1]) if len(a) > 1 else 1)
        lev, pos, sd = nodes(S)
        h1 = S.h0 / 2
        D1 = S.Dh[:, n0:].tocsr()
        rs = np.flatnonzero(np.diff(D1.indptr) > 0)
        A1 = D1[rs].toarray()
        A1 /= np.linalg.norm(A1, axis=0)
        Q, R = np.linalg.qr(A1)
        Gp = G[:, S.nu:].tocsc()
        par = np.array([Gp.indices[Gp.indptr[j]:Gp.indptr[j + 1]].min() for j in range(Gp.shape[1])])
        Dp = (S.Dh @ Gp).toarray()
        D0 = S.Dh[:, par].toarray()
        best = 1 - ((Q.T @ D0[rs]) ** 2).sum(0) / (D0 ** 2).sum(0)
        fit = (Dp ** 2).sum(0) / (D0 ** 2).sum(0)
        own = ((Q.T @ Dp[rs]) ** 2).sum(0) / (Dp ** 2).sum(0)
        sdp = sd[par]
        for nm, q in (('solid deeper than h1', sdp < -h1), ('solid within h1', (sdp >= -h1) & (sdp < 0)), ('fluid', sdp >= 0)):
            if q.sum():
                say(f, '   old nodes %-22s n %4d | 1 - cos^2 of the level-0 function to level 1 (best fit): median %.1e least %.1e | |psi|^2 / |level-0 function|^2 (the stencil): median %.1e least %.1e | stencil / best: median %.1f max %.1e | cos^2 of psi to level 1: median %.4f max %.6f' % (nm, q.sum(), np.median(best[q]), best[q].min(), np.median(fit[q]), fit[q].min(), np.median(fit[q] / best[q]), (fit[q] / best[q]).max(), np.median(own[q]), own[q].max()))
    if case == 'ow':
        import dev
        kind, m, r, closed = (a[0], float(a[1]), float(a[2]), int(a[3]))
        pose = int(a[4]) if len(a) > 4 else 3
        L = int(a[5]) if len(a) > 5 else 1
        S = rig(kind, L, m, r, gen=1, lkm='one', pose=pose, log=f)
        br = load(S)
        md = {'body': 0, 'nobody': 2, 'hold': 3, 'far': 3}[kind]
        t = time.time()
        if closed:
            Gn = dev.Gen(S, 'cell+star', md, 0, closed=2, guard=1e-24, extra_fn=dev.face_patches if closed == 3 else None)
            cyc = Gn.cycle
            info = 'psi on the surface %s left out %d%s' % (Gn.added, Gn.nzero, ', face patches' if closed == 3 else '')
        else:
            S.setup('cell+star')
            cyc = S.cycle
            info = ''
        try:
            x, it, k, hist = cg(S.H, cyc, br, maxit=40)
            res = 'CG %d kappa %.2f last %.1e' % (it, k, hist[-1])
        except Exception as e:
            res = 'CG failed ' + type(e).__name__
        say(f, '  one weight, all nodes', kind, 'pose', pose, 'L', L, 'm', m, 'r', r, 'closed', closed, info, 'patches', S.npatch, 'pivot %.1e' % S.pmin[0], '|', res, '| %.0f s' % (time.time() - t))
        if len(a) > 6:
            e = mode(S, br, int(a[6]), f, cyc)
            anatomy(S, e, f)
    if case == 'cellp':
        S = rig('body', 1, float(a[0]), float(a[1]), log=f)
        br = load(S)
        o = S.o[1] // 2 - S.o[0]
        m = S.n[1] // 2
        O5 = fc.O5
        ex = []
        for c in np.argwhere(np.ones((m,) * 3, bool)):
            A_ = np.ravel_multi_index(tuple((2 * (c + o)[d] + 1 + O3[:, d] + 1 for d in range(3))), S.sh[0])
            q = [(3 * A_[:, None] + np.arange(3)).ravel() + S.sz[0]]
            fn = 4 * c + O5
            fn = fn[((fn > 0) & (fn < 2 * S.n[1])).all(1)]
            fn = fn[(fn % 2).any(1)]
            if len(fn):
                F_ = np.ravel_multi_index(tuple((fn[:, d] + 1 for d in range(3))), S.sh[1])
                q.append((3 * F_[:, None] + np.arange(3)).ravel() + S.sz[1])
            q = S.inv[np.concatenate(q)]
            q = q[q >= 0]
            if len(q):
                ex.append(q.astype(np.int64))
        t = time.time()
        S.setup('cell+star', extra={1: ex})
        say(f, '  device (b), pose 3, m', a[0], 'r', a[1], ': cell patches', len(ex), 'largest', max((len(q) for q in ex)), '|', kap(S, br), '| %.0f s' % (time.time() - t))
    if case == 'rows':
        import dev
        L = int(a[0])
        pose = int(a[1]) if len(a) > 1 else 3
        S = rig('body', L, 2.0, 100.0, gen=1, lkm='one', pose=pose, log=f)
        O, Dd = poses.poses()
        off, d = (O[pose], Dd[pose])
        mid = off + 6.95 * d
        S2 = fc.Rig(3, 7, 3.9, off, d, 2.0, [(mid, 2.0 * 2 / 2 ** k) for k in range(1, L + 1)], [2.0] * (L + 1), 100.0, 1, bnd=1)
        S.metric()
        Gn = dev.Gen2(S, S2)
        del S2
        n = [0]

        def inner(b):
            x, it, kap, hist = cg(S.H, Gn.cycle, b, tol=1e-10, maxit=80)
            n[0] += it
            return x
        t = time.time()
        x, it, hist, tr = S.saddle(inner, S.rhs(), 120)
        say(f, '  rows: one weight, pose', pose, 'levels', L, ': MINRES steps with velocity solves to 1e-10:', it, 'true residual %.1e' % tr, 'inner cycles', n[0], 'drag error %.2f %%' % (100 * (S.drag(x[0]) / 5085.10639068166 - 1)), '%.0f s' % (time.time() - t))
        t = time.time()
        x, it, hist, tr = S.saddle(Gn.cycle, S.rhs(), 300)
        say(f, '        one cycle a step:', it, 'true residual %.1e' % tr, '%.0f s' % (time.time() - t))
