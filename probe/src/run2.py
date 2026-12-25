"""python run2.py MODE SEED0 SEED1 OUT [n]: the loop with and without the correction put back in the rows, 2-D model.
MODE 'rand': mixed poses; 'sweep': one weak join inside a merge, its size swept."""
import json, sys
import numpy as np
import m2d
from m2d import Solver

LD = np.longdouble


def reference(sv, F, g):
    """direct answer: range-space solve in doubles, refined with residuals in extended precision."""
    K, B = sv.K0, sv.B
    Ki = np.linalg.inv(K)
    S = B @ Ki @ B.T
    Sp = np.linalg.pinv(S, rcond=1e-13, hermitian=True)
    Kl, Bl = K.astype(LD), B.astype(LD)
    U, p = np.zeros(len(K), LD), np.zeros(len(B), LD)
    for _ in range(4):
        r1 = (F - Kl @ U - Bl.T @ p).astype(float)
        r2 = sv.pj((g - Bl @ U).astype(float))
        dp = Sp @ (B @ (Ki @ r1) - r2)
        U = U + Ki @ (r1 - B.T @ dp)
        p = p + dp
    r1, r2 = (F - Kl @ U - Bl.T @ p).astype(float), sv.pj((g - Bl @ U).astype(float))
    return U.astype(float), p.astype(float), float(np.linalg.norm(r2) / np.linalg.norm(g)), Ki, Sp


def loop(m, F, g, Ud, cyc, U0, limit=60, stop=1e-10, after=None):
    K, B = m.K[0], m.B
    dt = K.dtype
    F, g = F.astype(dt), g.astype(dt)
    U = U0.astype(dt)
    fn = float(np.sqrt((F**2).sum() + (g**2).sum()))
    eU = float(np.sqrt(Ud @ (K @ Ud)))
    q = Kq = None
    H = []
    for k in range(limit + 1):
        rr = F - K @ U
        p = m.pj(m.treeT(rr))
        rr = rr - B.T @ p
        gq = m.pj(g - B @ U)
        e = U - Ud
        H.append(dict(whole=float(np.sqrt((rr**2).sum() + (gq**2).sum())) / fn, rows=float(np.linalg.norm(gq) / np.linalg.norm(g)),
                      energy=float(np.sqrt(abs(e @ (K @ e)))) / eU))
        if H[-1]['whole'] < stop or k == limit or not np.isfinite(H[-1]['whole']):
            break
        z = cyc(rr)
        Kz = K @ z
        H[-1]['roc'] = float(np.linalg.norm(m.pj(B @ z)) / np.sqrt(abs(z @ Kz)))
        if q is not None:
            for _ in range(2):
                a = Kq @ z
                z, Kz = z - a * q, Kz - a * Kq
        s = np.sqrt(z @ Kz)
        if not s > 0:
            break
        q, Kq = z / s, Kz / s
        U = U + q * (q @ rr)
        if after:
            U = after(U)
    return H


def count(H, key='whole', tol=1e-8):
    return next((k for k, h in enumerate(H) if h[key] < tol), None)


def spectrum(m, sv, cyc):
    """the preconditioner as a matrix on projected residuals: asymmetry, and the ends of its spectrum against K on the kernel."""
    n = len(sv.K0)
    I = np.eye(n)
    M = np.zeros((n, n))
    for j in range(n):
        r = I[:, j]
        r = r - m.B.T @ m.pj(m.treeT(r))
        M[:, j] = cyc(r)
    asym = float(np.linalg.norm(M - M.T) / np.linalg.norm(M))
    M = (M + M.T) / 2
    N = np.linalg.svd(sv.B)[2]
    N = N[(np.linalg.svd(sv.B, compute_uv=False) > 1e-12).sum():].T
    Kn = N.T @ sv.K0 @ N
    L = np.linalg.cholesky(Kn)
    W = L.T @ (np.linalg.lstsq(N, M, rcond=None)[0] @ N) @ L
    W = (W + W.T) / 2
    w = np.linalg.eigvalsh(W)
    out_of_kernel = float(np.linalg.norm(sv.B @ M) / np.linalg.norm(M))
    return dict(asym=asym, least=float(w[0]), top=float(w[-1]), rows_of_map=out_of_kernel)


def case(n, wet, seed, spec=False, bits=(40, 30), light=False):
    sv = Solver(n, wet)
    rng = np.random.default_rng(seed)
    K, B = sv.K0, sv.B
    F = K @ rng.standard_normal(len(K))
    g = B @ rng.standard_normal(len(K))
    Ud, pd, refrows, Ki, Sp = reference(sv, F, g)
    out = dict(stat=sv.stat, n=len(K), rows=len(B), sets=len(sv.sets), ref_rows=refrows, arms={})
    m = sv.maps()
    Tg = lambda r: Ki @ (B.T @ (Sp @ r))
    fix = lambda mm: (lambda r: (lambda z: z - mm.tree(mm.pj(mm.B @ z)))(mm.cycle(r)))
    fixg = lambda r: (lambda z: z - Tg(m.pj(B @ z)))(m.cycle(r))
    U0 = m.start(g)
    Ug = Tg(g)
    e0 = lambda U: float(np.sqrt((U - Ud) @ (K @ (U - Ud)) / (Ud @ (K @ Ud))))
    out['start_energy'], out['start_energy_least'] = e0(U0), e0(Ug)
    z = m.cycle(F - K @ U0 - B.T @ m.pj(m.treeT(F - K @ U0)))
    d = m.pj(B @ z)
    out['lift0'] = float(np.sqrt(abs((lambda t: t @ (K @ t))(m.tree(d)) / (z @ (K @ z)))))
    out['tree_left'] = float(np.linalg.norm(m.pj(B @ m.tree(g)) - g) / np.linalg.norm(g))
    arms = dict(base=(m, m.cycle, U0), fix=(m, fix(m), U0), turned=(m, lambda r: (lambda z: z + m.tree(m.pj(B @ z)))(m.cycle(r)), U0))
    if not light:
        arms.update(fix_least=(m, fixg, U0), base_from_least=(m, m.cycle, Ug), fix_from_least=(m, fix(m), Ug))
        ml = sv.maps(LD)
        arms.update(base_ext=(ml, ml.cycle, U0), fix_ext=(ml, fix(ml), U0))
        for b in bits:
            mb = sv.maps(bits=b)
            arms.update({'base_b%d' % b: (mb, mb.cycle, mb.start(g)), 'fix_b%d' % b: (mb, fix(mb), mb.start(g))})
    for k, (mm, cy, U) in arms.items():
        H = loop(mm, F, g, Ud, cy, U)
        if k in ('base_ext', 'fix_ext'):
            Hd = out['arms'][k[:-4]]['H']
            out['arms'][k] = dict(steps=count(H), run=len(H) - 1, rows=H[-1]['rows'], energy=H[-1]['energy'], whole=H[-1]['whole'], rows0=H[0]['rows'],
                                  same_as_double=max(abs(a['whole'] - b['whole']) / b['whole'] for a, b in zip(H[:6], Hd[:6])))
        else:
            out['arms'][k] = dict(steps=count(H), steps_energy=count(H, 'energy'), run=len(H) - 1, rows=H[-1]['rows'], energy=H[-1]['energy'], whole=H[-1]['whole'],
                                  rows0=H[0]['rows'], rows1=H[min(1, len(H) - 1)]['rows'], roc0=H[0].get('roc', 0), H=H if k in ('base', 'fix') else None)
    if spec:
        out['spec_base'], out['spec_fix'] = spectrum(m, sv, m.cycle), spectrum(m, sv, fix(m))
    return out


def openness(n, rng, p_open=0.6, p_part=0.25):
    wet = {}
    for i in range(n):
        for j in range(n):
            for o, ok in (('v', i < n - 1), ('h', j < n - 1)):
                if ok:
                    u = rng.random()
                    if u < p_open:
                        wet[o, i, j] = (0.0, 1.0)
                    elif u < p_open + p_part:
                        a = rng.uniform(0, 0.7)
                        wet[o, i, j] = (a, min(1.0, a + rng.uniform(0.2, 1)))
                    else:
                        wet[o, i, j] = (0.0, 0.0)
    return wet


def sliver(rng, l):
    k = rng.integers(3)
    return (0.0, l) if k == 0 else (1 - l, 1.0) if k == 1 else ((lambda a: (a, a + l))(rng.uniform(0.1, 0.8)))


def faces_of(n, i, j):
    f = []
    if i > 0: f.append(('v', i - 1, j))
    if i < n - 1: f.append(('v', i, j))
    if j > 0: f.append(('h', i, j - 1))
    if j < n - 1: f.append(('h', i, j))
    return f


def random_pose(n, seed):
    rng = np.random.default_rng(seed)
    wet = openness(n, rng)
    feats = []
    for _ in range(rng.integers(0, 4)):
        kind = ['sliver', 'weakjoin', 'strip', 'throat'][rng.integers(4)]
        l = float(10**rng.uniform(-6, -1))
        if kind == 'sliver':
            fs = list(wet)
            wet[fs[rng.integers(len(fs))]] = sliver(rng, l)
        elif kind == 'weakjoin':
            # a cell joined to its own merge only by a short wet part, open to the neighbour merges
            lev = int(rng.integers(0, 2))
            sz = 2**lev
            I, J = (int(rng.integers(0, n // (2 * sz))) for _ in range(2))
            a, b = int(rng.integers(2)), int(rng.integers(2))
            cells = [(2 * sz * I + sz * a + x, 2 * sz * J + sz * b + y) for x in range(sz) for y in range(sz)]
            inb = lambda c: c[0] // (2 * sz) == I and c[1] // (2 * sz) == J
            first = True
            for (i, j) in cells:
                for f in faces_of(n, i, j):
                    o, fi, fj = f
                    other = (fi + 1, fj) if (o == 'v' and (fi, fj) == (i, j)) else (fi, fj + 1) if (o == 'h' and (fi, fj) == (i, j)) else (fi, fj)
                    if other in cells:
                        wet[f] = (0.0, 1.0)
                    elif inb(other):
                        wet[f] = sliver(rng, l) if first else (0.0, 0.0)
                        first = False
                    else:
                        wet[f] = (0.0, 1.0)
        elif kind == 'strip':
            j, i0, ln = int(rng.integers(0, n - 1)), int(rng.integers(0, n - 2)), int(rng.integers(2, n))
            for i in range(i0, min(n, i0 + ln)):
                wet['h', i, j] = (0.0, 0.0)
            wet['h', i0, j] = sliver(rng, l)
        else:
            sz = int(rng.integers(1, 4))
            i0, j0 = int(rng.integers(0, n - sz)), int(rng.integers(0, n - sz))
            box = {(i0 + x, j0 + y) for x in range(sz) for y in range(sz)}
            first = True
            for (i, j) in sorted(box):
                for f in faces_of(n, i, j):
                    o, fi, fj = f
                    other = (fi + 1, fj) if (o == 'v' and (fi, fj) == (i, j)) else (fi, fj + 1) if (o == 'h' and (fi, fj) == (i, j)) else (fi, fj)
                    if other in box:
                        wet[f] = (0.0, 1.0)
                    else:
                        wet[f] = sliver(rng, l) if first else (0.0, 0.0)
                        first = False
        feats.append((kind, l))
    for i in range(n):
        for j in range(n):
            fs = faces_of(n, i, j)
            if not any(wet[f][1] > wet[f][0] for f in fs):
                wet[fs[rng.integers(len(fs))]] = (0.0, 1.0)
    return wet, feats


def sweep_pose(n, l, where):
    """all faces open; one cell joined to its own merge only through a wet part of length l at a corner ('in') or,
    as the control, the same short part on a face BETWEEN two merges with the cell open inside its merge ('out')."""
    wet = {(o, i, j): (0.0, 1.0) for i in range(n) for j in range(n) for o, ok in (('v', i < n - 1), ('h', j < n - 1)) if ok}
    i, j = 2, 2
    if where == 'in':
        wet['v', i, j] = (0.0, l)
        wet['h', i, j] = (0.0, 0.0)
    elif where == 'out':
        wet['v', i - 1, j] = (0.0, l)
        wet['h', i, j - 1] = (0.0, 0.0)
    return wet


if __name__ == '__main__':
    mode, a, b, outf = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    n = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    res = {}
    if mode == 'rand':
        for seed in range(a, b):
            wet, feats = random_pose(n, seed)
            try:
                r = case(n, wet, seed, spec=(seed % 4 == 0))
            except Exception as ex:
                r = dict(error=repr(ex))
            r['feats'] = feats
            res[str(seed)] = r
            print(seed, feats, {k: (v.get('steps'), '%.0e' % v['rows']) for k, v in r.get('arms', {}).items()}, r.get('stat'), flush=True)
    else:
        for where in ('in', 'out', 'none'):
            for e in np.arange(-1, -6.01, -0.5) if where != 'none' else [0]:
                l = float(10**e)
                r = case(n, sweep_pose(n, l, where), a, spec=True)
                r['l'], r['where'] = l, where
                res['%s_%.1f' % (where, e)] = r
                print(where, '%.0e' % l, {k: (v.get('steps'), '%.0e' % v['rows']) for k, v in r['arms'].items()}, r['stat'], 'lift0 %.1e' % r['lift0'],
                      {k: '%.1e' % v for k, v in r['spec_fix'].items()}, flush=True)
    with open(outf, 'w') as f:
        json.dump(res, f)
